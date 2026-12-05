# Scientific source entry points

These commands describe the supplied original implementations. They can require substantial CPU time and storage and were **not executed during packaging**. Run from the repository root in a fresh clone. `results/` is separate from generated experiment output, so training will not mistake the compact figure arrays for full datasets.

Install `requirements.txt` first. The original environment is recorded in `provenance/original_environment.json`; it used Python 3.11 and CPU PyTorch. Package availability on a different platform has not been independently tested.

## Original 2D study

The archived physics-only screen selected inertia. The following generates the five registered repeats, trains all four learner variants for both source families, evaluates, and aggregates:

```sh
python experiments/action_map_transfer/study_data.py data --workers 1
python experiments/action_map_transfer/learner.py --workers 1
python experiments/action_map_transfer/evaluate_map.py --workers 1
python experiments/action_map_transfer/summarize_map.py
```

For one training condition after data generation:

```sh
python experiments/action_map_transfer/learner.py --workers 1 --rep 101 --family direct --arch map --method supervised
```

`map` is the historical code name for the learned correction δ. It does not mean the attention model. The implementation uses 2,400 optimizer steps and eight episodes per minibatch, with all settings defined in `learner.py`. See its `PROTOCOL.md` for the source, validation and test design.

## Balanced 3D study

The 3D reliability training code reuses the **balanced planar assignments**, not the original exact-signed planar training sets. Generate those prerequisites first:

```sh
python experiments/interception_transfer/reliability.py data --workers 1
python experiments/reach3d_reliability/train.py data --workers 1
python experiments/reach3d_reliability/train.py fit --workers 1
python experiments/reach3d_reliability/train.py audit --workers 1
python experiments/reach3d_reliability/evaluate.py
```

The figure reconstruction only needs the supplied archived prediction arrays and estimates; it does not need these training steps.

## Unfamiliar-family controller

The directory is long because the original relative import structure has been retained. This runs one **development** cohort using the original seed, sampler, representation training and map fitting:

```sh
python experiments/structural_generalization/graph_map_exploration/extended_study/novel_families/run.py development --seed 351101 --workers 1
```

The main sources are `data.py` (simulated observations), `representation.py` (shared encoder/dynamics), `episodes.py` (hidden families and observation histories), `maps.py` (ordinary and neural maps), and `run.py` (action selection and scoring). `gp_maps.py`, `diversity.py`, `moment_complexity.py` and `uncertain_bits.py` contain the comparisons used for GP, training curricula and sign complexity. Their CLI help or callable `run` functions expose the original phase/seed settings. Some supplementary entry points wait for main-cohort files and should not be launched before those files exist.

The copied `FINAL.md`, `final_registry.json` and mechanism `lock.json` are **historical scientific records**. They document the decisions and file hashes used for the original evaluations. They are not a new authorization or a guarantee that a new final run will pass old digest checks. No new final evaluation was performed while preparing this repository.

## Controlled GNN/correction pairing

`experiments/structural_generalization/mechanism/family_transfer/training_correspondence/` contains `fit.py`, `exact_fit.py`, `score.py`, `analyze.py` and the protocol. They implement controlled source pairing, graph/readout crossings, physical scoring and crossed training-source/target-panel uncertainty. The full raw panels and original weights needed to replay the historical confirmation are omitted; its final estimates are in `results/mechanism/estimates_confirmation.json`.

## Scope of successful validation

Packaging validated imports and reconstruction from archived results, not a new training run, statistical replication, or full archive restoration. Do not describe the small figure-input subsets as full raw data. No original research files, methods, fitted weights, or numerical outcomes were changed.
