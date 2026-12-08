# Predict Alika’s next zone

Open [`data.ipynb`](data.ipynb) for the full walkthrough. The notebook uses the cumulative PNGs and public updates from [Guram’s baseline](../Guram_baseline/data.ipynb), plus the observed GPS fix at each report. Each day has seven forecasts. The forecast returns eight zone log-probabilities in Guram’s class order. The target is the last zone confirmed by an `ENTER_*` event at or before the next checkpoint. It defaults to `Den` when there has been no entry.

## Selected model and architecture

The improved model is the **GPS GNN–GRU with the two-stage head**. The notebook’s evaluation mode loads the [selected checkpoint](../outputs/guram_improved/waterhole_gps/head_comparison/two_stage.pt) through [the selection manifest](../outputs/guram_improved/waterhole_gps/selection.json).

1. A three-layer message-passing GNN encodes each sampled trajectory graph into a 96-value vector. It is pretrained by reconstructing ordered route coordinates. Observed GPS anchors the graph readout, and the graph encoder can reuse node embeddings across cumulative reports.
2. A two-layer GRU reads the report tokens and public event tokens in timestamp order. Its inputs stop at the current report.
3. The change head uses the GRU state plus Waterhole distance, approach, and log timing features. A second head scores the other seven zones conditional on a change. The two heads produce one normalized distribution over all eight zones.

```mermaid
flowchart TD
    reportPng["Cumulative report PNG"] --> trajectory["Trace and sample the trajectory graph"]
    gpsFix["Observed GPS fix at report time"] --> routeEncoder["GPS-anchored GNN readout"]
    trajectory --> routeEncoder
    trajectory -.-> autoencoder["Pretrain GNN with ordered route reconstruction"]
    autoencoder -.-> routeEncoder
    routeEncoder --> sequence["Causal report and event sequence"]
    gpsFix --> sequence
    eventHistory["Public logs through the report timestamp"] --> sequence
    eventHistory --> currentZone["Last confirmed zone"]
    sequence --> temporal["Two-layer GRU"]
    temporal --> changeHead["Probability of a change"]
    gpsFix --> context["Waterhole distance, approach, and log ages"]
    eventHistory --> context
    context --> changeHead
    trajectory --> fallback["Connected endpoint from Den or previous position"]
    fallback -.->|"GPS absent"| routeEncoder
    temporal --> destinationHead["Destination given a change"]
    currentZone --> destinationHead
    currentZone --> joint["Eight zone log-probabilities"]
    changeHead --> joint
    destinationHead --> joint
    futureHistory["Last confirmed zone by the next checkpoint"] --> loss["Training loss"]
    joint --> loss
```

### Why the inputs and loss changed

**Use the observed fix for location.** The audit found that the image-only endpoint summary was over 100 m from the observed GPS position in 49.8% of 896 sampled reports. In a validation control with the same tree classifier and log features, replacing the image estimate with the observed fix raised accuracy from 65.81% to 67.12%. The neural model now projects the GPS coordinates into the report token and uses the fix to select the nearest graph node for its endpoint readout. The trajectory graph still supplies path geometry and inferred visit order.

The SQLite release contains PNGs and logs. The first run regenerates GPS with the v6.1 simulator, split seeds, and configuration, and checks every replayed public event and checkpoint timestamp against SQLite. It stores only the seven observed report fixes per day in an ignored cache. At inference, supply the optional `gps_x_km` and `gps_y_km` fields on each visible report. When GPS is missing, the model keeps the GPS fields unavailable and tracks a graph endpoint from the previous position. LionSim initializes each day at the configured Den center, then adds GPS observation noise. The first fallback starts at Den. Later fallbacks follow a unique newly visible terminal connected to the previous position. On ambiguous updates the fallback uses a recent anchor, or uses the image marker candidates when the anchor is older and the image has changed. Intersections and exact retraces can obscure the endpoint even with a known start.

**Learn zone change and destination separately.** The first head assigns the current zone probability `1 − P(change)`. Every other zone receives `P(change) × P(zone | change)`. The conditional destination excludes the current zone, so all eight probabilities sum to one. The joint negative log-likelihood applies binary stay-or-change loss to every example and adds destination cross-entropy on changed examples. A change here means the two confirmed-zone labels differ at the report boundaries.

The change head also receives distance to the Waterhole center, signed progress toward it across the last two available report fixes, and elapsed time since the last visible drink and zone entry. Availability flags distinguish missing values from zero distance, zero movement, or a just-observed event. After a gap, approach spans the interval between the two available fixes. Training masks GPS on 10% of days and 15% of reports on the other days. This exercises the graph fallback and keeps masked fixes out of the Waterhole features. The two-stage loss stays the same.

Earlier fixed-budget tree controls gave the following results on all 7,665 validation forecasts.

| Inputs and output head | Accuracy | Log loss |
| --- | ---: | ---: |
| Logs and flat head | 65.57% | 0.8352 |
| Logs and two-stage head | 65.99% | 0.8213 |
| Logs, observed GPS and flat head | 67.12% | 0.7953 |
| Logs, observed GPS and two-stage head | 67.10% | 0.7901 |

Observed GPS improved top-1 accuracy in this control. In a separate validation check, the Den and previous-position fallback reduced endpoint errors over 500 m from 43.2% to 37.6% with sporadic missing fixes and from 45.6% to 38.5% with whole-day outages. These are endpoint measurements. [Fallback validation results](../outputs/guram_improved/waterhole_gps/fallback_validation.json)

In the matched neural comparison, both heads used the same GPS inputs, Waterhole features, pretrained GNN, and missing-GPS augmentation. The two-stage head reached **58.44% accuracy on zone changes**, compared with **55.92%** for the flat head. It also had lower validation log loss (**0.8119** versus **0.8456**). Waterhole recall favored the flat head (**41.00%** versus **35.99%**). The two-stage head was selected for its better zone-change accuracy and log loss. [Matched head comparison](../outputs/guram_improved/waterhole_gps/head_comparison/validation_comparison.csv)

## Validation accuracy against Guram

Both models forecast the confirmed zone at the next checkpoint. Each interval contains 1,095 predictions from the same validation split.

![Grouped bar chart of Guram and improved top-1 validation accuracy for the seven forecast intervals](forecast_accuracy_comparison.png)

| Forecast issued | Target checkpoint | Guram baseline | Improved two-stage GRU | Gain (percentage points) |
| --- | --- | ---: | ---: | ---: |
| 08:00 | 11:00 | 63.93% | 63.38% | -0.55 |
| 11:00 | 14:00 | 87.58% | 91.87% | +4.29 |
| 14:00 | 17:00 | 65.30% | 66.39% | +1.10 |
| 17:00 | 20:00 | 42.01% | 48.95% | +6.94 |
| 20:00 | 23:00 | 58.54% | 62.19% | +3.65 |
| 23:00 | 02:00 | 61.37% | 69.95% | +8.58 |
| 02:00 | 05:00 | 57.53% | 64.93% | +7.40 |
| **Overall** | | **62.32%** | **66.81%** | **+4.49** |

The improved model led in six of seven intervals. The largest gain was at 23:00, and 17:00 remained the hardest forecast. These are validation scores for the selected checkpoint. The earlier held-out benchmark in `outputs/guram_improved/gps_zone_change/` used a different checkpoint. [Guram validation results](../data_2/reconstruction.json) · [Improved validation results](../outputs/guram_improved/waterhole_gps/head_comparison/two_stage_validation_by_checkpoint.csv)

## Set up the environment

From the repository root, use Python 3.10 or later and run these commands.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r Guram_improved/requirements.txt
jupyter lab Guram_improved/data.ipynb
```

Choose the Python kernel for that environment. The notebook opens in `preview` mode. Run all cells to inspect the report and event tables, see a sampled route, and check the target at each checkpoint. Set `RUN_MODE` to `'smoke'` and run all cells for a short training, checkpoint reload, and prediction check on CPU. The notebook generates the fixture data with the repository’s PNG renderer. Smoke runs write to `outputs/guram_improved/waterhole_gps/smoke/`.

You can execute the smoke notebook from a terminal as well. This writes an executed copy with cell outputs.

```sh
ALIKA_RUN_MODE=smoke jupyter nbconvert --to notebook --execute \
  Guram_improved/data.ipynb --output smoke-executed.ipynb \
  --output-dir outputs/guram_improved/waterhole_gps/smoke
```

Run the focused checks from the repository root.

```sh
python -m pytest -q Guram_improved/test_pipeline.py
```

## Run full training

1. Copy the original **`data_2` v6.1** release files into the following paths. Include each matching `.meta.json` sidecar, such as `data_2/train/lion_train.meta.json`. The [release plan](../data_2/split_plan.json) records the seeds, dates, and image size.

   ```text
   data_2/train/lion_train.db
   data_2/val/lion_val.db
   data_2/test/lion_test.db
   ```

2. In the notebook’s settings cell, set `RUN_MODE = 'full'` and leave `DEVICE = 'auto'` to use CUDA, Apple MPS, or CPU as available. If memory is limited, lower `batch_size` before the first run. It counts entire days. Run all cells. The notebook prepares the GPS fixes, pretrains the autoencoder, and trains the Transformer, GRU, and two control models. Validation results and the winning predictor are written to `outputs/guram_improved/waterhole_gps/`.
3. To resume, set `RESUME = True` and rerun in `full` mode with the same data and training settings. The pipeline saves the model, optimizer, random number state, and next batch position after each completed batch. Use a new `OUTPUT` directory for a fresh experiment.
4. Set `RUN_MODE = 'evaluate'` and run all cells to evaluate the checkpoint in `selection.json` against Guram’s saved checkpoint. The manifest already points to the selected two-stage GRU. Look in `outputs/guram_improved/waterhole_gps/test/` for paired predictions, checkpoint-level accuracy and loss, the day-bootstrap confidence interval, and graph update timings. A win requires the lower confidence bound on the overall accuracy gain to be above zero.

## How the code is organized

| File | What it does |
| --- | --- |
| `data.ipynb` | Walks through the inputs, graph preview, training, evaluation, and single-checkpoint prediction. |
| `data.py` | Reads SQLite in read-only mode, validates split identity, builds causal examples, and caches parsed graphs. |
| `gps.py` | Replays observed report fixes and checks their alignment with the archived public records. |
| `trajectory.py` | Detects the endpoint marker, thins the white path, samples graph nodes, and searches for plausible traversal orders. |
| `model.py` | Defines the sparse encoder, ordered decoder, causal Transformer, GRU, and incremental inference cache. |
| `training.py` | Trains, resumes, evaluates, and predicts using the same functions called by the notebook. |
| `workflow.py`, `benchmark.py` | Generate CPU smoke fixtures, run the experiments, and compare paired predictions with Guram. |

A cumulative PNG records where the path has appeared. An overlap can hide the direction and number of passes. The parser keeps the graph geometry, flags uncertain ordering, and uses confidently ordered paths or agreed fragments for reconstruction. The graph vector uses both geometry and supported visit order. The classifier can still learn from uncertain frames.

Reuse a `DayPredictor` as new reports arrive to keep the graph embeddings from earlier checkpoints. Each new PNG still needs to be decoded and inspected. The reported cache savings measure message-passing work on the sampled nodes.
