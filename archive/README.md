# Historical forecasting experiments

This folder preserves the earlier models, notebooks, checkpoints, and [comparison report](docs/models/MODEL_REPORT.md). Some experiments replayed LionSim to reconstruct GPS. Use the root [model report](../docs/models/MODEL_REPORT.md) for the final three submission models.

- `CNNonly`, `Guram_baseline`, `CatBoost_GRU` and `GRU_CatBoost_Ensemble` contain the earlier standalone and ensemble experiments.
- `Shallow_baseline` and `Guram_improved` contain the old GPS-based checkpoints and their original training and evaluation pipelines. The graph pretraining weights are at [autoencoder_pretrained.pt](Guram_improved/checkpoints/autoencoder_pretrained.pt).
- `Trajectory_Autoencoder` contains the separate image-only geometry and autoencoder experiment. The bundled pretrained weights are in [checkpoints](Trajectory_Autoencoder/checkpoints).

The legacy modules import through the `archive` namespace. Run their commands from the repository root so they can find `data_2` and the simulator. Historical notebooks and analysis may also reference local experimental outputs under `outputs/`.
