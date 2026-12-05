"""Three-joint MuJoCo arm attached to a passive Cartesian brake carriage.

Finger and carriage-center sites are joined by a stiff point connection. The
carriage has mass 0.050 kg, slides without rotating, and has a separate native
viscous brake on each free axis (N s/m). Probe and free models differ only
in the available y translation. Both use the original shoulder/elbow/wrist
motors and link inertias, dry conditions, and ten physics steps per command.
"""
import argparse
import copy
from functools import lru_cache
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from dm_control.suite import reacher
from mujoco import rollout

LINK = .12
DT = .002
SUBSTEPS = 10
CARRIAGE_MASS = .050


def tip(q):
    """Cartesian fingertip coordinates from three joint angles in radians."""
    theta = np.cumsum(np.asarray(q)[..., :3], axis=-1)
    return LINK * np.stack((np.cos(theta).sum(-1), np.sin(theta).sum(-1)), axis=-1)


def jacobian(q):
    """Fingertip Jacobian, meters per radian, rows x and y."""
    theta = np.cumsum(np.asarray(q, dtype=float))
    return LINK * np.stack((-np.sin(theta)[::-1].cumsum()[::-1],
                            np.cos(theta)[::-1].cumsum()[::-1]))


@lru_cache(maxsize=2)
def template(guided):
    xml, assets = reacher.get_model_and_assets()
    root = ET.fromstring(xml)
    # Same physical third segment as experiments/spatial_shear/physics.py.
    arm = root.find(".//body[@name='arm']")
    hand = arm.find("body[@name='hand']")
    arm.remove(hand)
    middle = ET.SubElement(arm, "body", name="middle", pos=".12 0 0")
    ET.SubElement(middle, "geom", name="middle", type="capsule",
                  fromto="0 0 0 .12 0 0", size=".01", material="self")
    ET.SubElement(middle, "joint", name="elbow", limited="true", range="-160 160")
    middle.append(hand)
    root.find("actuator").insert(1, ET.Element("motor", name="elbow", joint="elbow"))
    root.find("option").set("timestep", str(DT))
    finger = hand.find("body[@name='finger']")
    ET.SubElement(finger, "site", name="grip", size=".001")
    sled = ET.SubElement(root.find("worldbody"), "body", name="carriage", pos="0 0 .01")
    for name,axis in (("x","1 0 0"),("y","0 1 0"))[:1 if guided else 2]:
        ET.SubElement(sled, "joint", name="brake_"+name, type="slide", axis=axis, damping="0")
    ET.SubElement(sled, "geom", type="box", size=".012 .012 .005", mass=str(CARRIAGE_MASS))
    ET.SubElement(sled, "site", name="handle", size=".001")
    ET.SubElement(ET.SubElement(root, "equality"), "connect", name="grip_connection",
                  site1="grip", site2="handle", solref=".004 1", solimp=".99 .99 .001")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"), assets)
    n = 4 if guided else 5
    assert model.nv == model.nq == n and model.nu == 3 and model.na == 0
    assert model.opt.wind.tolist() == [0,0,0] and model.opt.density == model.opt.viscosity == 0
    return model


class BrakeArm:
    def __init__(self, q):
        self.q = np.asarray(q, dtype=float).copy()
        if self.q.shape != (3,) or not np.isfinite(self.q).all():
            raise ValueError("Three finite initial joint angles are required")
        self.xy = tip(self.q)
        self.guided = copy.copy(template(True))
        self.free = copy.copy(template(False))
        self.guided.body("carriage").pos[1] = self.xy[1]
        self.guide_data = mujoco.MjData(self.guided)
        self.free_data = mujoco.MjData(self.free)
        self.actuator_gear = self.free.actuator_gear[:,0].copy()
        self.max_attachment_error_m = 0.

    tip = staticmethod(tip)
    jacobian = staticmethod(jacobian)

    @staticmethod
    def release_tip(release):
        return tip(np.asarray(release)[1:4])

    def _run(self, guided, initial, commands):
        model, data = (self.guided, self.guide_data) if guided else (self.free,self.free_data)
        commands = np.asarray(commands, dtype=float)
        if commands.ndim != 3 or commands.shape[-1] != 3 or not np.isfinite(commands).all():
            raise ValueError("Expected finite motor commands [branches,time,3]")
        if np.abs(commands).max() > 1.0000001:
            raise ValueError("Motor commands exceed arm limits")
        controls = np.repeat(commands, SUBSTEPS, axis=1)
        raw, _ = rollout.rollout(model, data, initial_state=initial, control=controls)
        times = initial[0] + DT * np.arange(1,raw.shape[1]+1)
        if not np.isfinite(raw).all() or np.max(np.abs(raw[:,:,0]-times)) > 1e-10:
            raise FloatingPointError("Incomplete native physics rollout")
        # Monitor physical agreement between the gripper and load at every substep.
        finger = tip(raw[:,:,1:4])
        dy = finger[:,:,1] - (self.xy[1] if guided else raw[:,:,5])
        error = np.hypot(finger[:,:,0]-raw[:,:,4],dy).max()
        self.max_attachment_error_m = max(self.max_attachment_error_m, float(error))
        return raw[:,SUBSTEPS-1::SUBSTEPS]

    def probe(self, bx, commands):
        """Return the eight observed joint transitions and free-model release state."""
        if not np.isfinite(bx) or bx <= 0:
            raise ValueError("Positive lateral damping required")
        self.guided.dof_damping[3] = bx
        initial = np.r_[0.,self.q,self.xy[0],np.zeros(4)]
        raw = self._run(True, initial, np.asarray(commands)[None])[0]
        trace = np.vstack([np.r_[self.q,np.zeros(3)],np.c_[raw[:,1:4],raw[:,5:8]]])
        end = raw[-1]
        # Before release the carriage's world y is fixed and its y velocity is zero.
        release = np.r_[end[:5], self.xy[1], end[5:], 0.]
        return trace, release

    def reach(self,bx,by,release,commands):
        """Return final gripper positions [branches,2] for common open-loop actions."""
        if not np.isfinite([bx,by]).all() or min(bx,by)<=0:
            raise ValueError("Positive lateral and forward damping required")
        self.free.dof_damping[3:5] = (bx,by)
        raw = self._run(False, np.asarray(release), commands)
        return tip(raw[:,-1,1:4])


def development_checks():
    # Project has two modules named physics; load the reference unambiguously.
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location("spatial_shear_physics",
        Path(__file__).resolve().parents[1]/"spatial_shear"/"physics.py")
    previous = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = previous
    spec.loader.exec_module(previous)
    q = np.array([1.38, -.91, -.72])
    bench = BrakeArm(q)
    reference = previous.Arm(3)
    np.testing.assert_array_equal(bench.free.body_mass[:5], reference.model.body_mass[:5])
    np.testing.assert_array_equal(bench.free.body_inertia[:5], reference.model.body_inertia[:5])
    np.testing.assert_allclose(bench.actuator_gear, reference.model.actuator_gear[:,0])
    controls = np.repeat([[.16,-.09,-.06]],8,axis=0)
    trace, release = bench.probe(3.,controls)
    np.testing.assert_array_equal(trace[-1],np.r_[release[1:4],release[6:9]])
    assert release.shape == (11,) and release[5] == bench.xy[1] and release[10] == 0
    assert bench.guided.nv==4 and bench.guided.joint("brake_x").id==3
    options = np.random.default_rng(717).uniform(-.5,.5,(4,8,3))
    endpoints = bench.reach(3.,6.,release,options)
    model, data = bench.free, mujoco.MjData(bench.free)
    data.time = release[0]
    data.qpos[:] = release[1:6]
    data.qvel[:] = release[6:]
    mujoco.mj_forward(model,data)
    site = model.site("grip").id
    jpos = np.zeros((3,5))
    jrot = np.zeros_like(jpos)
    mujoco.mj_jacSite(model,data,jpos,jrot,site)
    np.testing.assert_allclose(jacobian(release[1:4]),jpos[:2,:3],atol=2e-12)
    for action in np.repeat(options[0],SUBSTEPS,axis=0):
        data.ctrl[:] = action
        mujoco.mj_step(model,data)
    mujoco.mj_forward(model,data)
    replay_error=float(np.linalg.norm(data.site_xpos[site,:2]-endpoints[0]))
    assert replay_error < 1e-10
    # Damping forces on positive or negative slide velocities always absorb energy.
    for speeds in ([.12,-.08],[-.12,.08]):
        data.qvel[3:]=speeds
        mujoco.mj_forward(model,data)
        np.testing.assert_allclose(data.qfrc_passive[3:],-np.array([3.,6.])*speeds,atol=1e-12)
        assert data.qfrc_passive[3:]@speeds<0
    check_trace, check_release=bench.probe(3.,controls)
    np.testing.assert_array_equal(check_trace,trace)
    np.testing.assert_array_equal(check_release,release)
    return dict(native_replay_endpoint_error_m=replay_error,
                max_attachment_error_m=bench.max_attachment_error_m, unactuated_carriage_kg=CARRIAGE_MASS,
                probe_steps=8,command_seconds=DT*SUBSTEPS, release_state_preserved=True,
                arm_mass_inertia_match=True, energy_dissipation_verified=True,
                probe_independent_of_forward_brake=True)


if __name__ == "__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--check",action="store_true",required=True)
    args.parse_args()
    print(json.dumps(development_checks(),indent=2))
