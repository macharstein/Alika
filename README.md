# Alika · Next-zone forecasting

Alika predicts the lion’s next confirmed zone three hours ahead. Each forecast uses only the public logs and report history visible at its issue time. The [model report](docs/models/MODEL_REPORT.md) covers the task, pipeline diagrams, baselines, held-out results and error analysis.

| Model | Notebook | Bundled checkpoint |
| --- | --- | --- |
| CatBoost | [Shallow baseline](Shallow_baseline/CatBoost_Model.ipynb) | [42 clock and log features](Shallow_baseline/checkpoints/catboost_raw.cbm) |
| SimpleCNN | [Route CNN and log MLP](SimpleCNN/SimpleCNN_Model.ipynb) | [12 epochs](SimpleCNN/checkpoints/cnn.pt) |
| GRU | [Recurrent report model](GRU_model/GRU_Model.ipynb) | [Best validation epoch, 20](GRU_model/checkpoints/gru.pt) |

## Run the comparison

Use Python 3.12 and run these commands from the directory containing this README. The offline submission includes the three SQLite databases. For a Git checkout with only the split plan, follow the data setup below first.

```sh
python -m pip install -r GRU_model/requirements.txt -r Shallow_baseline/requirements.txt
python -m tools.verify_release
python -m pytest -q SimpleCNN GRU_model Shallow_baseline
python -m tools.compare_forecasts --evaluate catboost --evaluate simplecnn --evaluate gru --collect
```

Scoring uses the bundled checkpoints. It writes one CSV per model and split under `outputs/final_model_comparison/` and refreshes the comparison table, figures and [metrics](docs/models/forecast_metrics.json). Use `--device cpu` for CPU inference. Log loss can vary slightly across devices.

## Reproduce the written report studies

The [AI2210 report](docs/ALIKA_PROJECT_REPORT.pdf) includes validation ablations and a separate public-event generation study. Use the same environment and verified databases as the comparison. The following commands fit the validation variants, score the two GRU input changes, train the reduced event GRU and collect [study results](docs/models/report_studies.json).

```sh
python -m tools.report_studies catboost
python -m tools.report_studies gru
python -m tools.report_studies events
python -m tools.report_studies collect
```

The model comparison uses 5,000 bootstrap samples of whole days for its 95% accuracy intervals. The event generator selects its epoch and sampling temperature on validation. Both studies record their seeds and retain the three bundled forecast checkpoints.

## Run a notebook

Launch `jupyter lab` from the project root and choose the kernel with the installed dependencies. Set `RUN_FULL_TRAIN = False` before running to evaluate the bundled model. CatBoost and GRU default to full training and validation. Their held-out test cells use `RUN_TEST`. SimpleCNN defaults to its bundled model, with a four-day training check and full validation and test evaluation.

For a new fit, set `RUN_FULL_TRAIN = True`. Each notebook writes a separate retrained checkpoint. The neural notebooks resume compatible local training runs. The GRU resets its hidden state at the beginning of each day.

## Data setup for a source checkout

The [split plan](data_2/split_plan.json) describes the training, validation and test sets. The SQLite files are too large for ordinary Git hosting. Copy the three split directories from the offline submission into `data_2/`, or reconstruct them in the source checkout. The latter uses LionSim only during dataset preparation. The forecasting code runs separately.

```sh
python -m pip install -r requirements.txt
python -m tools.rebuild_data --workers 4
python -m tools.verify_release
```

The reconstruction was verified on macOS with Python 3.12.2, NumPy 1.26.4, pandas 2.2.2, Matplotlib 3.11.2 and Pillow 12.3.0. Use the supplied databases for the exact published PNGs if renderer versions differ. The scoring environment used PyTorch 2.14.1 and CatBoost 1.2.8.

## Repository layout

The three model directories, shared forecast tools, public SQLite files and model report form the offline submission. The source repository also contains the simulator, its tests, a documentation index in `docs/README.md`, and earlier work in `archive/`. Run `python -m tools.package_submission` from that checkout to rebuild `dist/Alika-submission.zip`.
