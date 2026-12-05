"""Paired observations, fresh-world construction and blinded reach scoring.

A predictor receives reset states, proposed commands and public probe observations.
Only the scoring functions handle true loads and unchosen landing positions.
"""
from functools import lru_cache
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY))
import whole_sequence as original
from command_transition import create_panel, PANEL_SEEDS, physics, rollout_sequence, worlds
from sequence_reach import common_library

FRESH_SOURCE = 28026301
FRESH_PANEL = 28026302
PRACTICE_STREAM = 27125314  # Original equal-practice protocol; seed distinguishes repeats.
N_PRACTICE = 10
RADIUS_MM = 10.0


def _read(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as tmp:
        np.savez_compressed(tmp, **data)
        temp_path = Path(tmp.name)
    os.replace(temp_path, path)


def _make_practice(panel, seed):
    """Generate disjoint public 480 ms practice sequences and observe them at reset."""
    bank = panel["bank"]
    rest = panel["rest"]
    commands = np.empty((len(rest), N_PRACTICE, 3, 4))
    for block in np.unique(panel["block"]):
        rows = np.flatnonzero(panel["block"] == block)
        first = rows[0]
        for attempt in range(N_PRACTICE):
            rng = np.random.default_rng([PRACTICE_STREAM, seed, int(block), attempt])
            library = common_library(rest[first], panel["goal"][first], rng.integers(2**30, size=3), 3)[3]
            selected = library[rng.integers(len(library))]
            if np.any(np.all(selected == bank[rows], axis=(-2, -1))):
                raise ValueError("Practice overlaps a scored command sequence.")
            if np.any(np.all(selected == commands[first, :attempt], axis=(-2, -1))):
                raise ValueError("Practice repeats an earlier sequence.")
            commands[rows, attempt] = selected
    np.testing.assert_array_equal(commands[::2], commands[1::2])
    states = rollout_sequence(rest[:, None], commands, panel["x"][:, None], panel["y"][:, None], full=True)
    return dict(commands=commands, states=states, endpoint=physics.hand(states[:, :, -1]))


@lru_cache(maxsize=1)
def _historic_worlds():
    """Separate fresh cases from the prior 3D direct-learner source and test archive."""
    strengths, poses = set(), set()
    for phase in ("development", "confirmation"):
        for folder in sorted((original.ROOT / phase).glob("r*")):
            for name, strength_key in (("source.npz", "levels"), ("panel.npz", "x")):
                with np.load(folder / name, allow_pickle=False) as rows:
                    strengths.update(np.unique(rows[strength_key]))
                    poses.update(map(tuple, rows["rest"][:, :4]))
    return strengths, poses


def _check_inputs(source, panel, fresh):
    expected_correlation = {"positive": 0.75, "negative": -0.75, "mixed": 0.0}
    for history, rho in expected_correlation.items():
        x, y = source["x"], source[history + "_ys"]
        np.testing.assert_array_equal(np.sort(x), np.sort(y))
        assert np.unique(np.stack((x, y), axis=1), axis=0).shape[0] == 256
        np.testing.assert_allclose(np.corrcoef(x, y)[0, 1], rho, rtol=0, atol=1e-12)
    for key in ("trace", "probe", "rest", "goal", "bank"):
        np.testing.assert_array_equal(panel[key][::2], panel[key][1::2])
    np.testing.assert_array_equal(panel["family"], np.tile([0, 1], 16))
    np.testing.assert_array_equal(panel["y"], np.where(panel["family"] == 0, panel["x"], -panel["x"]))
    assert not np.intersect1d(source["levels"], panel["x"]).size
    assert not set(map(tuple, source["rest"][:, :4])).intersection(map(tuple, panel["rest"][:, :4]))
    if fresh:
        strengths, poses = _historic_worlds()
        assert not strengths.intersection(source["levels"]) and not strengths.intersection(panel["x"])
        assert not poses.intersection(map(tuple, source["rest"][:, :4]))
        assert not poses.intersection(map(tuple, panel["rest"][:, :4]))


def load_case(phase, seed, folder):
    """Return source, evaluator panel and common practice; folder is one phase/repeat directory."""
    folder = Path(folder)
    if phase == "development":
        if seed not in original.PHASES["development"][0]:
            raise ValueError(f"Development repeat {seed} is outside the archived split.")
        original_run = original.ROOT / phase / f"r{seed}"
        source = _read(original_run / "source.npz")
        panel = _read(original_run / "panel.npz")
    elif phase == "confirmation":
        source_path, panel_path = folder / "source.npz", folder / "panel.npz"
        if not source_path.exists():
            original.PHASES["graph_map_fresh"] = ((), FRESH_SOURCE, FRESH_PANEL)
            _save(source_path, original.generate_source("graph_map_fresh", seed))
        if not panel_path.exists():
            PANEL_SEEDS["graph_map_fresh"] = FRESH_PANEL
            _save(panel_path, create_panel("graph_map_fresh", seed))
        source, panel = _read(source_path), _read(panel_path)
    else:
        raise ValueError(f"Unknown phase {phase!r}.")
    _check_inputs(source, panel, phase == "confirmation")
    replay = rollout_sequence(panel["rest"][:, None], panel["bank"], panel["x"][:, None], panel["y"][:, None])
    np.testing.assert_allclose(replay, panel["truth"], atol=1e-12, rtol=0)
    path = folder / "practice.npz"
    if not path.exists():
        _save(path, _make_practice(panel, seed))
    practice = _read(path)
    np.testing.assert_array_equal(practice["commands"][::2], practice["commands"][1::2])
    np.testing.assert_allclose(practice["endpoint"], physics.hand(practice["states"][:, :, -1]), atol=1e-12, rtol=0)
    return source, panel, practice


def evaluate(predict, panel, practice):
    """Twelve scored stages: before cue, after cue, then after each shared practice.

    rank is one plus the number of strictly closer physical options. Hit is Boolean.
    Predictions and physical option outcomes are retained for complete reconstruction.
    """
    rest, bank, trace, probe = (panel[k] for k in ("rest", "bank", "trace", "probe"))
    before = np.asarray(predict(rest, bank, trace, probe, False), dtype=np.float64)
    frozen = np.asarray(predict(rest, bank, trace, probe, True), dtype=np.float64)
    practice_pred = np.asarray(predict(rest, practice["commands"], trace, probe, True), dtype=np.float64)
    assert before.shape == frozen.shape == panel["truth"].shape
    assert practice_pred.shape == practice["endpoint"].shape
    for arr in (before, frozen, practice_pred):
        if not np.isfinite(arr).all():
            raise ValueError("Predictor produced nonfinite endpoints.")
        np.testing.assert_allclose(arr[::2], arr[1::2], atol=1e-6, rtol=0)
    errors = practice["endpoint"] - practice_pred
    offset = errors.cumsum(axis=1) / np.arange(2, 2 + N_PRACTICE)[None, :, None]
    practice_forecast = frozen[None] + offset.transpose(1, 0, 2)[:, :, None]
    predictions = np.concatenate((before[None], frozen[None], practice_forecast), axis=0)
    goal = panel["goal"]
    choices = np.linalg.norm(predictions - goal[:, None], axis=-1).argmin(axis=-1)

    truth = panel["truth"]
    distances_mm = 1000 * np.linalg.norm(truth - goal[:, None], axis=-1)
    rows = np.arange(len(rest))
    actual = truth[rows, choices]
    miss = distances_mm[rows, choices]
    forecast_mm = 1000 * np.linalg.norm(predictions - truth, axis=-1)
    best_mm = distances_mm.min(axis=1)
    result = dict(
        before=before, frozen=frozen, practice_pred=practice_pred, offset=offset, choice=choices,
        actual=actual, miss_mm=miss, hit=miss <= RADIUS_MM,
        rank=1 + (distances_mm[None] < miss[:, :, None]).sum(axis=-1),
        regret_mm=miss - best_mm, oracle_miss_mm=best_mm, oracle_hit=best_mm <= RADIUS_MM,
        forecast_mm=forecast_mm.mean(axis=-1), fixed_mm=forecast_mm[:, :, 0],
        family=panel["family"], block=panel["block"], posture=panel["block"] % 2,
    )
    # A standard upward 160 ms forecast is meaningful only for models with joint boundary predictions.
    owner = getattr(predict, "__self__", None)
    predict_states = getattr(owner, "predict_states", None)
    if predict_states is not None:
        cmd = worlds.motor(rest, worlds.Z)
        cmd_bank = np.broadcast_to(cmd[:, None, None], (len(rest), 1, 3, 4))
        standard_truth = physics.hand(worlds.record(rest, cmd, panel["x"], panel["y"])[:, -1])
        standard_pred = []
        for after in (False, True):
            states = predict_states(rest, cmd_bank, trace, probe, after)
            standard_pred.append(physics.hand(np.asarray(states)[:, 0, 0]))
        standard_pred = np.stack(standard_pred)
        result["fixed160_pred"] = standard_pred
        result["fixed160_truth"] = standard_truth
        result["fixed160_mm"] = 1000 * np.linalg.norm(standard_pred - standard_truth, axis=-1)
    return result

