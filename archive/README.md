# Historical experiments and reference material

The submission export excludes this directory. The original course brief is in `brief/`. The custom Alika task is documented in the [current report](../docs/models/MODEL_REPORT.md).

- [LionSim development history](docs/lionsim/README.md) preserves the earlier specifications, calibration results, benchmark reports and notes. References to old worktrees, tags and output locations describe those runs.
- `dataset_plan.json`, `export_columns.json`, `tools/dataset.py` and `tests/test_dataset_pipeline.py` belong to the earlier CSV export. `tools/benchmark_sqlite.py` was the v6.0 memory experiment.
- `SimpleCNN/checkpoints/verification.pt` is a small verification run. The selected model is in the active SimpleCNN directory.
- On the original workstation, `local/previous-runs.zip` preserves prior generated outputs, notebook snapshots and scratch files. It is local and ignored by Git.

This folder preserves the earlier models, notebooks, checkpoints, and [comparison report](docs/models/MODEL_REPORT.md). Some experiments replayed LionSim to reconstruct GPS. Use the root [model report](../docs/models/MODEL_REPORT.md) for the final three submission models.

- `CNNonly`, `Guram_baseline`, `CatBoost_GRU` and `GRU_CatBoost_Ensemble` contain the earlier standalone and ensemble experiments.
- `Shallow_baseline` and `Guram_improved` contain the old GPS-based checkpoints and their original training and evaluation pipelines. The graph pretraining weights are at [autoencoder_pretrained.pt](Guram_improved/checkpoints/autoencoder_pretrained.pt).
- `Trajectory_Autoencoder` contains the separate image-only geometry and autoencoder experiment. The bundled pretrained weights are in [checkpoints](Trajectory_Autoencoder/checkpoints).

The legacy modules import through the `archive` namespace. Run their commands from the repository root so they can find `data_2` and the simulator. Historical notebooks and analysis may also reference local experimental outputs under `outputs/`.
