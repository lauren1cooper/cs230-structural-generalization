"""Four joint-axis graph dynamics, optional action-effect memory, and GrBAL updates."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.spatial_shear.models import Scale, linear, private_weights, tensor

WINDOW = 8
FIRST_RATE = 0.01
LATER_RATE = 0.001
MEMORY_RATE = 0.25
JOINTS = 4


class JointGraph(nn.Module):
    """A directed serial chain of four rotation axes with two shared message rounds."""

    def __init__(self):
        super().__init__()
        width = 21
        self.encode = nn.Linear(7, width)
        self.message = nn.Linear(3 * width, width)
        self.decode = nn.Linear(width, 2)
        self.register_buffer("identity", torch.eye(JOINTS))

    def forward(self, x, params=None):
        ew, eb, mw, mb, dw, db = self.parameters() if params is None else params
        features = x.reshape(*x.shape[:-1], 3, JOINTS).transpose(-2, -1)
        joint_ids = self.identity.expand(*features.shape[:-2], JOINTS, JOINTS)
        hidden = linear(torch.cat((features, joint_ids), dim=-1), ew, eb).relu()
        for _ in range(2):
            parent = F.pad(hidden[..., :-1, :], (0, 0, 1, 0))
            child = F.pad(hidden[..., 1:, :], (0, 0, 0, 1))
            hidden = hidden + linear(torch.cat((hidden, parent, child), -1), mw, mb).relu()
        result = linear(hidden, dw, db)
        return result.transpose(-2, -1).reshape(*x.shape[:-1], 2 * JOINTS)


class ActionMap(nn.Module):
    """Map observed velocity/torque–response correlations to subsequent dynamics."""

    features = (2 * JOINTS + 1) * JOINTS
    latent = 8

    def __init__(self, reference):
        super().__init__()
        self.register_buffer("reference", tensor(reference))
        self.encode = nn.Linear(self.features, self.latent, bias=False)
        self.readout = nn.Linear(3 * JOINTS, self.latent * 2 * JOINTS)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    @staticmethod
    def fit_reference(x, y):
        # Training-only mean action response. Regress normalized velocity changes
        # on joint state and torque; a fresh world's departures define its memory.
        inputs = x.detach().numpy().reshape(-1, 3 * JOINTS).astype(np.float64)
        targets = y[..., JOINTS:].detach().numpy().reshape(-1, JOINTS)
        design = np.column_stack((inputs, np.ones(len(inputs))))
        ridge = np.eye(design.shape[1]) * 1e-5
        ridge[-1, -1] = 0
        return np.linalg.solve(design.T @ design / len(design) + ridge,
                               design.T @ targets / len(design)).astype(np.float32)

    def observation(self, x, y):
        one = torch.ones_like(x[..., :1])
        design = torch.cat((x, one), dim=-1)
        residual = (y[..., JOINTS:] - design @ self.reference).tanh()
        # Velocity and torque can change sign during reaching. Keep their signed
        # correlation with the observed departure as well as its mean.
        factors = torch.cat((x[..., JOINTS:].tanh(), one), dim=-1)
        return (factors.unsqueeze(-1) * residual.unsqueeze(-2)).mean(-3).flatten(-2)

    def forward(self, x, memory):
        latent = self.encode(memory)
        while latent.ndim < x.ndim:
            latent = latent.unsqueeze(-2)
        weights = self.readout(x).reshape(*x.shape[:-1], self.latent, 2 * JOINTS)
        return (weights * latent.unsqueeze(-1)).sum(-2)


class Predictor:
    def __init__(self, graph, scale, action_map=None):
        self.graph = graph
        self.scale = scale
        self.action_map = action_map

    def predict(self, x, weights, memory):
        result = self.graph(x, weights)
        if self.action_map is not None and memory is not None:
            result = result + self.action_map(x, memory)
        return result

    def after_observation(self, weights, x, y, memory, rate, *, meta=False):
        # The gradient only sees the memory available before this command.
        loss = (self.predict(x, weights, memory) - y).square().mean((1, 2)).sum()
        grads = torch.autograd.grad(loss, weights, create_graph=meta)
        return tuple(p - rate * g for p, g in zip(weights, grads))

    def initial(self, n):
        weights = tuple(p.detach() for p in private_weights(self.graph, n))
        mem = None if self.action_map is None else torch.zeros(n, ActionMap.features)
        return Context(self, weights, mem, 0)


class Context:
    """Each row represents one world. Updates return a new immutable context."""

    def __init__(self, predictor, weights, memory, count):
        self.predictor = predictor
        self.weights = weights
        self.memory = memory
        self.count = count

    def select(self, indices):
        rows = torch.as_tensor(indices, dtype=torch.long)
        memory = None if self.memory is None else self.memory.index_select(0, rows)
        return Context(self.predictor, tuple(v.index_select(0, rows) for v in self.weights),
                       memory, self.count)

    def update(self, states, actions):
        pred = self.predictor
        n = self.weights[0].shape[0]
        with torch.inference_mode(False), torch.enable_grad():
            states = tensor(states)
            actions = tensor(actions)
            if states.shape != (n, WINDOW + 1, 2 * JOINTS) or actions.shape != (n, WINDOW, JOINTS):
                raise ValueError("Expected eight completed state transitions and eight executed torques per world.")
            x = pred.scale.inputs(states[:, :-1], actions)
            y = pred.scale.targets(states)
            weights = tuple(p.detach().requires_grad_(True) for p in self.weights)
            rate = FIRST_RATE if self.count == 0 else LATER_RATE
            updated = pred.after_observation(weights, x, y, self.memory, rate)
            memory = self.memory
            if pred.action_map is not None:
                observed = pred.action_map.observation(x, y)
                memory = observed if self.count == 0 else memory.lerp(observed, MEMORY_RATE)
        return Context(pred, tuple(p.detach() for p in updated), memory, self.count + 1)

    @torch.no_grad()
    def rollout(self, states, actions):
        # The simulator, true loads and goals are absent from this forecast.
        s = tensor(states)
        a = tensor(actions)
        if a.ndim != 4 or s.shape != (a.shape[0], 2 * JOINTS) or a.shape[-1] != JOINTS:
            raise ValueError("Expected states [world,8] and commands [world,candidate,time,4].")
        if len(s) != self.weights[0].shape[0] or not a.shape[2]:
            raise ValueError("Forecast and adaptation batches must agree, with positive horizon.")
        s = s.unsqueeze(1).expand(-1, a.shape[1], -1)
        trajectory = []
        for step in range(a.shape[2]):
            x = self.predictor.scale.inputs(s, a[:, :, step])
            delta = self.predictor.predict(x, self.weights, self.memory)
            s = s + self.predictor.scale.increment(delta)
            trajectory.append(s)
        result = torch.stack(trajectory, dim=2).numpy()
        if not np.isfinite(result).all():
            raise FloatingPointError("Nonfinite forecast")
        return result


def load_predictor(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    graph = JointGraph()
    graph.load_state_dict(saved["graph"])
    action_map = None
    if saved["map"] is not None:
        action_map = ActionMap(saved["map"]["reference"])
        action_map.load_state_dict(saved["map"])
    return Predictor(graph.eval(), Scale(saved["scale"]),
                     action_map.eval() if action_map is not None else None)

