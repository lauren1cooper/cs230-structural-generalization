"""Grouped decisions drawn independently of physical load assignments.

Each source episode keeps its original public-library sequence and gains three new
draws from that same command generator. All histories use the exact same ordered
torques and resets. True source-world landings supervise candidates only after all
public commands have been specified; scored options enter evaluation separately.
"""
import json
from pathlib import Path

import numpy as np

import panels

REPEATS = {
    "development": tuple(range(285101, 285106)),
    "confirmation": tuple(range(286101, 286109)),
}
NAMESPACES = {"development": (28511001, 28511002), "confirmation": (28611001, 28611002)}
HISTORIES = ("positive", "negative", "mixed")


def source_options(rest, goals, original, namespace, seed):
    """Sample public hypothetical-load grids and beam slots, without physical world labels."""
    n = len(rest)
    if n != 1024:
        raise ValueError("The original design uses 32 batches of 32 initial postures.")
    commands = np.empty((n, 4, 3, 4), float)
    grid = np.empty((n, 4), np.int64)
    slot = np.empty_like(grid)
    draws = np.empty((32, 4, 3), np.int64)
    commands[:, 0], grid[:, 0], slot[:, 0], draws[:, 0] = original
    for option in (1, 2, 3):
        rng = np.random.default_rng([namespace, seed, option])
        grid[:, option] = rng.integers(16, size=n)
        slot[:, option] = rng.integers(2, size=n)
        draws[:, option] = rng.integers(2**30, size=(32, 3))
        for block in range(32):
            rows = slice(32*block, 32*(block+1))
            commands[rows, option] = panels.original.retained_path(
                rest[rows], goals[rows], grid[rows, option], slot[rows, option], draws[block, option]
            )
    return {"group_commands": commands, "group_grid": grid, "group_slot": slot, "group_draws": draws}


def _make_source(phase, seed):
    namespace, panel_stream = NAMESPACES[phase]
    key = "graph_decision_" + phase
    panels.original.PHASES[key] = (REPEATS[phase], namespace, panel_stream)
    source = panels.original.generate_source(key, seed)
    original = tuple(source[k] for k in ("commands", "grid", "slot", "draws"))
    source.update(source_options(source["rest"], source["goal"], original, namespace, seed))
    for history in HISTORIES:
        # Recompute all four landings using true source-world physics. No history
        # contributes design information to the other histories' candidate banks.
        source[history + "_landings"] = panels.rollout_sequence(
            source["rest"][:, None], source["group_commands"],
            source["x"][:, None], source[history + "_ys"][:, None]
        )
    source["source_namespace"] = np.int64(namespace)
    source["repeat"] = np.int64(seed)
    return source


def _check_groups(source, phase, seed):
    n = 1024
    assert int(source["source_namespace"]) == NAMESPACES[phase][0] and int(source["repeat"]) == seed
    bank = source["group_commands"]
    assert bank.shape == (n, 4, 3, 4)
    for grouped, original in (("group_grid", "grid"), ("group_slot", "slot"),
                              ("group_draws", "draws"), ("group_commands", "commands")):
        np.testing.assert_array_equal(source[grouped][:, 0], source[original])
    for hist in HISTORIES:
        landings = source[hist + "_landings"]
        assert landings.shape == (n, 4, 3) and np.isfinite(landings).all()
        np.testing.assert_allclose(landings[:, 0], panels.physics.hand(source[hist + "_states"][:, -1]),
                                   rtol=0, atol=1e-12)
    # Literal full library rebuilds validate the optimized retained-path construction.
    for episode in (0, 511, 1023):
        for option in range(4):
            draws = source["group_draws"][episode // 32, option]
            library = panels.common_library(source["rest"][episode], source["goal"][episode], draws, 3)[3]
            idx = 2 * source["group_grid"][episode, option] + source["group_slot"][episode, option]
            np.testing.assert_allclose(bank[episode, option], library[idx], rtol=0, atol=1e-12)


def _check_existing_panels(folder, source, panel):
    """Reject any exact reused strength/pose from already written study repeats.

    Atomic publishing of input archives makes concurrent reads safe. A final audit
    can rerun this comparison once all repeats have been generated.
    """
    current_strengths = set(source["levels"]) | set(panel["x"])
    current_poses = set(map(tuple, source["rest"][:, :4])) | set(map(tuple, panel["rest"][:, :4]))
    # Original coverage is also checked by panels._check_inputs(..., fresh=True).
    for root in {folder.parent.parent, panels.HERE / "runs"}:
        for phase in ("development", "confirmation"):
            for other in (root / phase).glob("r*"):
                if other.resolve() == folder.resolve():
                    continue
                for filename, key in (("source.npz", "levels"), ("panel.npz", "x")):
                    path = other / filename
                    if path.is_file():
                        with np.load(path, allow_pickle=False) as data:
                            if current_strengths.intersection(data[key]):
                                raise ValueError(f"Overlapping physical strengths with {path}")
                            if current_poses.intersection(map(tuple, data["rest"][:, :4])):
                                raise ValueError(f"Overlapping reset postures with {path}")


def load_case(phase, seed, folder):
    """Create or restore this phase/repeat. The study runner authorizes confirmation."""
    if phase not in REPEATS or seed not in REPEATS[phase]:
        raise ValueError(f"Unregistered {phase!r} seed {seed}")
    if phase == "confirmation":
        report = panels.HERE / "decision_development.json"
        if not report.is_file() or json.loads(report.read_text())["promote"] is not True:
            raise ValueError("Fresh worlds are closed by the development rule.")
    folder = Path(folder)
    source_path, panel_path, practice_path = (folder / filename for filename in
                                            ("source.npz", "panel.npz", "practice.npz"))
    if not source_path.exists():
        new_source = _make_source(phase, seed)
        panels._save(source_path, new_source)
    source = panels._read(source_path)
    _check_groups(source, phase, seed)
    if not panel_path.exists():
        key = "graph_decision_" + phase
        panels.PANEL_SEEDS[key] = NAMESPACES[phase][1]
        new_panel = panels.create_panel(key, seed)
        new_panel["panel_namespace"] = np.int64(NAMESPACES[phase][1])
        new_panel["repeat"] = np.int64(seed)
        panels._save(panel_path, new_panel)
    panel = panels._read(panel_path)
    assert int(panel["panel_namespace"]) == NAMESPACES[phase][1] and int(panel["repeat"]) == seed
    panels._check_inputs(source, panel, fresh=True)
    _check_existing_panels(folder, source, panel)
    replay = panels.rollout_sequence(panel["rest"][:, None], panel["bank"], panel["x"][:, None], panel["y"][:, None])
    np.testing.assert_allclose(replay, panel["truth"], rtol=0, atol=1.e-12)
    if not practice_path.exists():
        panels._save(practice_path, panels._make_practice(panel, seed))
    practice = panels._read(practice_path)
    np.testing.assert_array_equal(practice["commands"][::2], practice["commands"][1::2])
    np.testing.assert_allclose(practice["endpoint"], panels.physics.hand(practice["states"][:, :, -1]),
                               rtol=0, atol=1.e-12)
    return source, panel, practice

