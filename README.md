# Structural generalization in physical simulations 

Code and archived result reproduction accompanying Lauren Cooper's CS230 final report (December 2026).

**Repository:** https://github.com/lauren1cooper/cs230-structural-generalization

This is a curated companion to the report. It contains the relevant simulation, model, training and evaluation sources, final estimates, and compact archived inputs for reproducing the report's quantitative figures. The original research repository and its history are separate.

## Reproduce the figures

Use Python 3.11. From this repository's root:

```sh
python -m pip install -r requirements-figures.txt
python check_package.py
python reproduce_figures.py
```

This writes PDF, PNG and SVG files to `outputs/`, without training models or running new physics experiments. Choose another destination with `python reproduce_figures.py --output path/to/figures`.

| Output | Archived evidence |
| --- | --- |
| `structure_prediction` | Original 2D and balanced reliability 3D signed-family predictions; five training repeats per body |
| `map_error` | 2D matching-history adaptation curves and controlled GNN/correction pairing mechanism |
| `attention_success_with_models` | Unfamiliar-family affine, pooled set, robust GP and attention comparisons; attention training curricula |
| `curriculum_success` | Alternate curriculum-only view of the same estimates |
| `sign_relationships` | Alternating and independent sign-group complexity comparisons |

The first two use the report's revised typography and learned-correction notation **δ**. Arial is used when available; other systems fall back to DejaVu Sans. Numeric inputs do not change with the font.

## What the experiments measure

The **original GNN** predicts normalized joint-state increments. Its learned correction δ is a state- and command-dependent readout of a supplied, calibrated residual from rightward displacement. Supervised training averages normalized prediction losses for paired records; GrBAL differentiates through an update on the first record and scores the second. The original 2D and 3D studies are distinct physical setups. Forecast error, adaptation and reaching success are distinct outcomes.

The **unfamiliar-family attention model** is a separate controller. It uses a shared fixed probe encoder and fitted dynamics model, observations from earlier worlds governed by the same new function G, and one rightward context observation in the scored world. It selects a precommitted three-command, 480 ms reach from 32 candidates; success is within 10 mm. It does not directly correct the original GNN. The primary target mixture is 75% rule-following and 25% independently assigned loads; an independent assignment can coincide with the rule.

The main unfamiliar-family comparisons use **12 fitted cohorts**; the curriculum comparisons use **8**. With 16 past worlds, attention's intact-history success is 49.0%, versus 29.9% with physically shuffled history. Robust GP achieves 48.7% with intact history. These estimates do **not** establish that attention is statistically superior to robust GP. See the protocols and archived paired estimates for the precise contrasts and uncertainty.

## Layout

| Folder/file | Contents |
| --- | --- |
| `experiments/action_map_transfer` | Original planar data generation, GNN + δ training, evaluation and aggregation |
| `experiments/reach3d_reliability`, `reach3d_transfer`, `reach3d_structure` | Balanced 3D evaluation, dynamics learner and spatial mechanics |
| `experiments/structural_generalization/.../training_correspondence` | Controlled graph/correction pairing experiment |
| `experiments/structural_generalization/.../novel_families` | Unfamiliar-family sampler, affine/set/attention maps, GP comparisons, curricula and sign-complexity code |
| `experiments/structural_generalization/.../physics` | Shared learned mechanical decoder and probe encoder |
| Other experiment folders | Minimal imported arm, command-generator and model dependencies retained under their historical names |
| `results` | Final estimates, repeat-level values, CSV summaries and lossless subsets of archived figure-input arrays |
| `figures` | Portable report plot code |
| `provenance` | Original source revisions, per-file hashes, array selections, environment and validation record |
| `docs/training.md` | Training entry points and reproduction limits |

Historical code uses short module names such as `physics`, `worlds` and `run`. Run each study as its own script/process, as in the documented commands, to avoid module-name collisions.

## Checks and limits

For scientific-code import checks, install the full dependencies:

```sh
python -m pip install -r requirements.txt
python check_package.py --imports
```

The package was checked using the original CPU Python environment: file hashes and repeat means, isolated imports of all included study entry points, and all five figure exports passed. Plot-time assertions check the 2D summary values and the 3D signed estimates. The reproduced `structure_prediction` and `map_error` PNGs were pixel-identical to the revised manuscript exports on the original machine. See `provenance/validation.json` for the exact scope.

**Full raw simulation archives, training trajectories and fitted checkpoints are not included.** The arrays in `results/` are explicitly documented figure-input subsets, not complete experiment datasets. Figure reconstruction is supported; full historical retraining or independent replication has not been validated for this curated repository. Recreating training runs requires new computation. Archived final-evaluation locks remain records of their original source bytes and must not be presented as validating modified copies or new runs. Omitted failed development studies and unrelated historical branches remain in the research archive.

The repository is private. Course staff need an explicit collaborator invitation before they can open it; no course-staff access has been added by this package.
