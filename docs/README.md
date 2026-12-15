# Alika project files

[AI2210 written report](ALIKA_PROJECT_REPORT.pdf) · [Model report](models/MODEL_REPORT.md) · [Data preparation](lionsim/README.md) · [Archived work](../archive/README.md)

## What belongs in the submission

| Files | Role |
| --- | --- |
| `SimpleCNN/`, `GRU_model/`, `Shallow_baseline/` | Model code, three training notebooks, tests, requirements and one selected checkpoint per model |
| `data_2/split_plan.json` and the three `lion_*.db` files | Release description and model inputs |
| `tools/forecast_data.py`, `tools/compare_forecasts.py`, `tools/verify_release.py` | Read-only access to the release, independent scoring and data integrity checks |
| `docs/ALIKA_PROJECT_REPORT.pdf`, `docs/models/` | Course report, Mermaid sources, accuracy plots, checkpoint scores and study results |
| `tools/report_studies.py` | Reproduces the validation ablations and held-out event-generation analysis |
| Root README, requirements, pytest configuration and fixtures | Setup and standalone checks |

The [export tool](../tools/package_submission.py) includes these files by name. It verifies all database rows and the selected checkpoint hashes before creating the ZIP. Additional checkpoints, personal files, working directories and the simulator stay outside the package.

## What stays in the source repository

- `lionsim/`, `default_config.json` and `tools/rebuild_data.py` reconstruct the public release independently of training. Preserve the release metadata beside locally built databases for resumable builds and simulator verification.
- `tests/` includes the simulator regression suite. Its two v6.0 JSON fixtures are historical inputs recovered from commit `b038ab1`. The current model data uses v6.1.
- `archive/` preserves previous experiments, earlier release tooling, development notes and the original course brief. The Alika comparison uses the custom task described in the model report.
- `outputs/`, local retraining checkpoints and `dist/` hold generated files. Keep any local training state needed to resume a run. Recreate the offline ZIP from the selected weights and verified data.

Run `python -m pytest -q` for the active tests. For historical tests, install the archived models’ dependencies and run `python -m pytest -q archive`.
