"""Fresh MuJoCo cases for eight consecutive decisions toward a fixed 10 cm goal."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = Path(os.environ.get("BRAKE_EXPERIMENTS", ROOT.parent))
sys.path.insert(0, str(EXPERIMENTS / "brake_transfer_screen"))
from physics import BrakeArm, LINK, tip
from screen import initial_pose, pulses

DEV_SEED, TEST_SEED = 27615103, 27615119
LOW, HIGH = .55, 2.45
FAMILIES = ("together", "opposite", "independent")
REPEATS = (101, 202, 303, 404, 505)
PUSHES, STEPS, CANDIDATES = 8, 8, 128
GOAL_M = .10


def pool_at(q, goal, angles, amps, gear):
    """Candidate constant motor commands and forces [batch, candidate, channel].

    Angles denote clockwise offsets from the current tip-to-goal direction.
    At zero distance we take the bearing as world +y. No brake value is used.
    """
    q = np.asarray(q, dtype=float)
    if q.ndim != 2 or q.shape[1] != 3:
        raise ValueError("q must be a batch of three joint angles")
    delta = np.asarray(goal) - tip(q)
    bearing = np.arctan2(delta[:, 0], delta[:, 1])
    absolute = bearing[:, None] + np.asarray(angles)
    direction = np.stack((np.sin(absolute), np.cos(absolute)), axis=-1)
    theta = np.cumsum(q, axis=1)
    slopes = LINK * np.stack((-np.sin(theta), np.cos(theta)), axis=1)
    jac = np.cumsum(slopes[..., ::-1], axis=-1)[..., ::-1]
    normed = (direction @ jac) / np.asarray(gear)
    magnitude = np.asarray(amps) / np.maximum(np.abs(normed).max(axis=2), 1e-15)
    return normed * magnitude[..., None], direction * magnitude[..., None]


def innovations(rng):
    count = CANDIDATES - 1
    angle = (rng.permutation(count) + rng.random(count)) / count
    amp = (rng.permutation(count) + rng.random(count)) / count
    return np.r_[0., np.deg2rad(-60 + 120*angle)], np.r_[0., amp]


def start(seed, rep, b):
    rng = np.random.default_rng([seed, rep, b])
    arm = BrakeArm(initial_pose(rng, bool(b % 2)))
    inside, outside = rng.uniform(LOW, 1.5), rng.uniform(.2, LOW)
    xs = np.array([outside, inside, 3-outside, 3-inside])
    angles, amps = zip(*(innovations(rng) for _ in range(PUSHES)))
    probe, _ = pulses(arm.q, np.array([np.pi/2]), np.array([.70]), arm.actuator_gear)
    return arm, probe[0], xs, np.stack(angles), np.stack(amps)


def first_pool(arm, x, probe, angles, amps):
    trace, release = arm.probe(x, probe)
    goal = tip(release[1:4]) + [0, GOAL_M]
    assert np.linalg.norm(goal) < 3*LINK
    pool, forces = pulses(release[1:4], angles[0], amps[0], arm.actuator_gear)
    motors, batched_force = pool_at(release[None, 1:4], goal, angles[0], amps[0], arm.actuator_gear)
    np.testing.assert_allclose(motors[0], pool[:, 0], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(batched_force[0], forces, rtol=1e-12, atol=1e-14)
    np.testing.assert_array_equal(trace[-1], release[[1, 2, 3, 6, 7, 8]])
    return trace, release, goal, pool, forces


def test_data(rep):
    fields = {key: [] for key in (
        "lower", "probe", "initial", "pool", "truth", "goal", "forces", "X", "Y",
        "block", "x_id", "y_id", "family", "region", "release", "case_id")}
    all_angles, all_amps = [], []
    for b in range(24):
        arm, probe, xs, angles, amps = start(TEST_SEED, rep, b)
        all_angles.append(angles)
        all_amps.append(amps)
        for j, x in enumerate(xs):
            trace, release, goal, pool, forces = first_pool(arm, x, probe, angles, amps)
            truth = [arm.reach(x, y, release, pool) for y in xs]
            region = "inside" if LOW <= x <= HIGH else "outside"
            for family, indices in zip(FAMILIES, ([j], [(j+2)%4], range(4))):
                for k in indices:
                    row = (trace, probe, trace[-1], pool, truth[k], goal, forces, x, xs[k],
                           b, j, k, family, region, release, 16*b + 4*j + k)
                    for name, value in zip(fields, row):
                        fields[name].append(value)
    data = {key: np.asarray(values) for key, values in fields.items()}
    data.update(pool_angles=np.stack(all_angles), pool_amps=np.stack(all_amps))
    assert data["truth"].shape == (576, CANDIDATES, 2)
    for f, count in zip(FAMILIES, (96, 96, 384)):
        idx = data["family"] == f
        assert idx.sum() == count and sum(data["region"][idx]=="inside") == count//2
    np.testing.assert_array_equal(data["case_id"][data["family"]=="independent"], np.arange(384))
    path = ROOT / "runs" / f"r{rep}" / "test.npz"
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    os.replace(tmp, path)
    return rep


def reference_block(b):
    arm, probe, xs, angles, amps = start(DEV_SEED, 0, b)
    rows = []
    for j, x in enumerate(xs):
        _, release, goal, first, _ = first_pool(arm, x, probe, angles, amps)
        for family, k in zip(FAMILIES[:2], (j, (j+2)%4)):
            y = xs[k]
            arm.free.dof_damping[3:5] = (x, y)
            state = release.copy()
            distances, choices, selected_commands, selected_states = [], [], [], []
            for step in range(PUSHES):
                if step == 0:
                    pool = first
                else:
                    motor, _ = pool_at(state[None, 1:4], goal, angles[step], amps[step], arm.actuator_gear)
                    pool = np.repeat(motor[0, :, None, :], STEPS, axis=1)
                raw = arm._run(False, state, pool)
                ends = tip(raw[:, -1, 1:4])
                choice = int(np.argmin(np.linalg.norm(ends - goal, axis=-1)))
                distances.extend((1000*np.linalg.norm(tip(raw[choice, :, 1:4])-goal, axis=-1)).tolist())
                choices.append(choice)
                selected_states.append(raw[choice].copy())
                selected_commands.append(pool[choice].copy())
                state = raw[choice, -1].copy()
            # Re-run the full chosen trajectory from the original, unaltered release.
            replay = arm._run(False, release, np.concatenate(selected_commands)[None])[0]
            continuous = np.concatenate(selected_states)
            # At restarts MuJoCo may initialize acceleration warm-start differently.
            deviation = float(1000*np.linalg.norm(tip(replay[:,1:4])-tip(continuous[:,1:4]), axis=1).max())
            if deviation > .1 or abs(state[0]-release[0]-PUSHES*STEPS*.02) > 1e-8:
                raise ValueError(f"Invalid progression at block {b}: {deviation} mm")
            rows.append(dict(block=b, family=family, x_id=j, y_id=k, X=float(x), Y=float(y),
                             region="inside" if LOW<=x<=HIGH else "outside",
                             brake="light" if y<1.5 else "heavy", choices=choices,
                             distance_mm=distances, replay_max_mm=deviation))
    return rows


def reference_summary(rows):
    d = np.array([r["distance_mm"] for r in rows])
    return dict(cases=len(rows), any_hit=int((d.min(1) <= 10).sum()),
                any_hit_pct=float(100*(d.min(1) <= 10).mean()),
                boundary_hit_pct=float(100*(d[:, STEPS-1::STEPS].min(1)<=10).mean()),
                final_hit_pct=float(100*(d[:, -1]<=10).mean()), mean_final_mm=float(d[:, -1].mean()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("feasibility", "test"))
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    gate = ROOT / "feasibility.json"
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        if args.stage == "feasibility":
            rows = [r for group in ex.map(reference_block, range(12)) for r in group]
            halves = {f:{h:reference_summary([r for r in rows if (r["family"],r["brake"])==(f,h)])
                         for h in ("light","heavy")} for f in FAMILIES[:2]}
            result = dict(seed=DEV_SEED, starts=12, goal_m=GOAL_M, pushes=PUSHES, steps_per_push=STEPS,
                          pass_gate=all(g["final_hit_pct"]>0 for v in halves.values() for g in v.values()),
                          overall=reference_summary(rows), families_by_forward_brake=halves,
                          ranges={g:reference_summary([r for r in rows if r["region"]==g])
                                  for g in ("inside", "outside")},
                          max_continuous_replay_error_mm=max(r["replay_max_mm"] for r in rows),
                          cases=rows)
            gate.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
            print("Feasibility", result["pass_gate"], result["overall"], flush=True)
        else:
            if not json.loads(gate.read_text(encoding="utf-8"))["pass_gate"]:
                raise RuntimeError("Development gate failed")
            for rep in ex.map(test_data, REPEATS):
                print("Fresh panel", rep, flush=True)


if __name__ == "__main__":
    main()
