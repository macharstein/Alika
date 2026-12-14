# Alika next-zone forecasting model comparison

**The fixed CatBoost–GRU blend had the highest test accuracy at 66.61%.** CatBoost led the standalone models at 66.40%. The learned ensemble had the lowest test log loss at 0.7950. The tabular GRU had the lowest validation log loss, and the two-stage GRU led the standalone models on confirmed-zone changes.

## Task and evaluation

Each model predicts a probability distribution over the same eight zones. The target is the zone from the last public `ENTER_*` event by the next report, with Den as the default until an entry is logged. A forecast uses the observations through its issue time. Eight reports per simulated day yield seven three-hour forecasts. The 02:00 and 05:00 reports fall on the following calendar day.

The `data_2` v6.1 release has 1,825 training days, 1,095 validation days and 730 test days. Frozen checkpoints were scored on all 7,665 validation forecasts and all 5,110 test forecasts. The scoring script matched every target to an independent SQLite query. Top-1 accuracy counts the forecasts where the most probable zone is correct. Log loss averages the negative natural log of the probability assigned to the correct zone, so lower is better. These comparisons measure the shipped pipelines, which use different features and training budgets. [Split plan](../../../data_2/split_plan.json) · [Evaluation script](../../tools/compare_forecasts.py)

## Model pipelines

The SQLite release stores timestamped public events and cumulative route PNGs. For CatBoost and both GRUs, the evaluation replays LionSim with the release seeds and configuration to recover the noisy report-time GPS fixes. It checks the replayed timestamps and public events against SQLite, then joins each fix to its report. Training derives the target separately from the public log at the next report. [GPS replay and split checks](../../tools/forecast_data.py)

### CatBoost

CatBoost is a shallow tree ensemble. It reads report timestamps, public logs, and the current GPS fix. Each forecast is one tabular row with 44 features, including seven categorical columns. The tabular reader skips the PNG blobs.

| Input | Feature columns |
| --- | --- |
| Report clock | The hour of the forecast. |
| Latest observations | The last confirmed zone, latest logged weather and event, minutes since the last event and zone entry, and the total zone entries so far that day. |
| Recent zone entries | The zone and minutes elapsed for each of the last four entries. |
| Activity counts | Counts of `WOKE_UP`, `GROOM`, `FELL_ASLEEP`, `DRINK`, `CHASE_START`, `CATCH`, `FAIL`, `EAT_START`, and `EAT_END` in the previous 60, 180, and 1,440 minutes. |
| Current GPS fix | Two coordinates normalized by the 10 km map size, with the vertical coordinate flipped to match image coordinates. |

Missing event details use an empty category and a 1,440-minute age for any missing event time. The confirmed zone defaults to Den until a zone entry is logged. A missing GPS fix leaves both coordinate features as `NaN`. CatBoost handles the categorical columns directly. The saved model has 350 depth-5 trees, fitted with a learning rate of 0.05 and multiclass log loss. Its output gives eight zone probabilities directly. [CatBoost notebook](../../Shallow_baseline/CatBoost_Model.ipynb) · [Feature and training code](../../Shallow_baseline/helpers.py)

```mermaid
flowchart TD
    DB["SQLite report times and public logs"] --> Visible["Select the report and logs through its timestamp"]
    Visible --> History["Build clock, recent entries, event ages, and activity counts"]
    GPS["Report-time observed GPS fix"] --> XY["Normalize the two coordinates"]
    History --> Row["One row with 44 features"]
    XY --> Row
    Row --> Trees["350 boosted trees of depth 5"]
    Trees --> Output["Eight zone probabilities<br/>Predict the most probable zone"]
```

### Tabular GRU

The tabular GRU uses the same feature builder and 44 source features as CatBoost. It standardizes numerical values and one-hot encodes categories using training rows. Missing GPS coordinates receive zeros after scaling and a separate availability flag. One 64-unit GRU reads the seven reports in order, resets its state for each day, and passes each report's hidden state to a linear head for eight zone logits. Training uses multiclass cross-entropy, and the checkpoint is selected by validation log loss. [Tabular GRU notebook](../../CatBoost_GRU/Tabular_GRU_Model.ipynb) · [Encoding and model code](../../CatBoost_GRU/helpers.py)

```mermaid
flowchart TD
    DB["SQLite report times and public logs"] --> Row["CatBoost feature builder<br/>44 features per report"]
    GPS["Report-time observed GPS fixes"] --> Row
    Row --> Encode["Standardize numeric fields, one-hot encode categories,<br/>and flag GPS availability"]
    Encode --> Sequence["Group the rows by day in report order"]
    Sequence --> GRU["64-unit GRU<br/>Use the hidden state at each report"]
    GRU --> Output["Linear classifier and softmax<br/>Eight zone probabilities per report"]
```

To train a fresh tabular GRU, open the notebook and set `RUN_FULL_TRAIN`, `RUN_FULL_VALIDATION`, and `RUN_TEST` to `True` in the first code cell. The notebook saves the checkpoint from that run as `CatBoost_GRU/checkpoints/tabular_gru_trained.pt`.

```sh
python -m pip install -r archive/CatBoost_GRU/requirements.txt
jupyter lab archive/CatBoost_GRU/Tabular_GRU_Model.ipynb
```

### Dual LSTM

This deep baseline uses one LSTM for the visible report sequence and one for the visible public events. For each PNG, it extracts pure-white pixels in image row order, scales their coordinates, and zero-pads to 1,500 coordinate pairs. Each 3,000-value report vector is one input step for the route LSTM. The log LSTM reads one-hot event, zone, and weather fields in chronological order. Each branch supplies a 64-value final state. The log state is all zeros when the prefix has no events. Training uses cross-entropy over eight zone logits. [Guram baseline notebook](../../Guram_baseline/data.ipynb) · [Preprocessing and model code](../../Guram_baseline/helpers.py)

```mermaid
flowchart TD
    DB["SQLite reports and public logs"] --> PNG["Visible cumulative route PNGs"]
    DB --> Logs["Visible public events"]
    PNG --> Pixels["Extract, normalize, and pad white pixel coordinates"]
    Logs --> OneHot["One-hot encode event, zone, and weather"]
    Pixels --> Route["Route LSTM<br/>64-value final state"]
    OneHot --> Events["Log LSTM<br/>64-value final state"]
    Route --> Head["Concatenate states and apply a linear classifier"]
    Events --> Head
    Head --> Output["Softmax over eight zones<br/>Predict the most probable zone"]
```

### CNN–MLP

This deep model thresholds each visible PNG at 200 on all RGB channels, then max-pools the binary mask to 128 × 128 so thin route strokes can survive downsampling. It stacks the visible masks in report order and zero-pads to eight image channels. Two 3 × 3 convolution blocks with 8 and 16 output channels produce a 64-value route embedding after pooling and projection.

Each log event has 35 one-hot categorical features, its normalized event time, and a presence flag. The ordered history is zero-padded to a 64 × 37 array and flattened into a multilayer perceptron (MLP) with 128 hidden units and a 64-value output. The classifier joins both embeddings with the eight-value report mask and normalized report clock, then uses a 128-unit hidden layer to produce eight logits. Training uses cross-entropy. [SimpleCNN notebook](../../../SimpleCNN/SimpleCNN_Model.ipynb) · [Preprocessing and model code](../../../SimpleCNN/helpers.py)

```mermaid
flowchart TD
    DB["SQLite reports and public logs"] --> PNG["Visible cumulative route PNGs"]
    DB --> Logs["Visible public events"]
    DB --> Clock["Report presence mask and normalized clock"]
    PNG --> Stack["Threshold and max-pool to 128 × 128<br/>Stack in time order and pad to eight channels"]
    Logs --> Padded["One-hot fields, event time, and presence<br/>Pad to 64 × 37 and flatten"]
    Stack --> CNN["Two convolution and pooling blocks<br/>64-value route embedding"]
    Padded --> MLP["Log MLP<br/>64-value log embedding"]
    CNN --> Head["Concatenate inputs and apply classifier MLP"]
    MLP --> Head
    Clock --> Head
    Head --> Output["Softmax over eight zones<br/>Predict the most probable zone"]
```

### Improved two-stage GRU

The deep GRU pipeline skeletonizes the near-white route strokes and samples graph nodes along the chains, about every 6 pixels at the release resolution. It tracks new segments between cumulative reports. At crossings or retraces, it ranks candidate walks by how much new trail they explain and favors smoother turns. For graph pretraining, the autoencoder learns to reconstruct ordered point coordinates at known positions along confidently ordered routes or fragments, using mean squared coordinate error.

For forecasting, the three-layer message-passing GNN pools the graph into a 96-value route vector. The nearest node to the observed GPS fix anchors the readout. With missing GPS, the model starts from the previous anchor or the Den and looks for a uniquely supported endpoint using new graph segments and marker evidence. Sequential inference can reuse unchanged node embeddings. Each report token combines the route vector, GPS fields, timing features, last confirmed zone, and weather. The model interleaves report tokens with timestamped public-event tokens and passes them through a two-layer GRU with 96 hidden units per layer.

The change head also gets the distance to the Waterhole, progress toward it since the previous available GPS fix, time since the last logged drink or zone entry, and availability flags. The destination head uses the GRU state and excludes the current zone. The model assigns the current zone the stay probability and gives each other zone the change probability multiplied by its conditional destination probability. The supervised loss is the negative log-probability of the correct zone. It includes a stay-or-change term for every example and an additional destination term for examples where the zone changes. Training masks some GPS fixes to exercise the fallback. [GRU notebook](../../Guram_improved/GRU_Model.ipynb) · [Trajectory, GPS, and training details](GURAM_IMPROVED_RESULTS.md)

```mermaid
flowchart TD
    DB["SQLite reports and public logs"] --> PNG["Visible cumulative route PNGs"]
    DB --> Logs["Visible events and report context"]
    PNG --> Graph["Trace, sample, and order the trajectory graph"]
    Graph -.-> Pretrain["Pretraining only<br/>Reconstruct ordered coordinates"]
    Pretrain -.-> Encoder["Three-layer GNN and endpoint readout<br/>96-value route vector"]
    Graph --> Encoder
    GPS["Visible report-time GPS fixes"] --> Anchor["GPS anchor or connected endpoint fallback"]
    Graph --> Anchor
    Anchor --> Encoder
    Encoder --> Tokens["Combine report vectors and interleave public-event tokens"]
    Logs --> Tokens
    GPS --> Tokens
    Tokens --> GRU["Two-layer GRU<br/>Use the state at each report"]
    GRU --> Destination["Destination head<br/>Mask the last confirmed zone"]
    GRU --> Change["Change head<br/>Probability of a different confirmed zone"]
    GPS --> Context["Waterhole distance and approach<br/>Drink and entry ages with availability flags"]
    Logs --> Context
    Context --> Change
    Destination --> Output["Combine stay and destination probabilities<br/>Predict the most probable of eight zones"]
    Change --> Output
```

### Image-only trajectory autoencoder

The image-only encoder builds its graph from a single current PNG. It uses the white stroke, visible endpoint marker candidates, and the static map. A separate tracker sees earlier cumulative PNGs from the same day to generate training targets for visit order and the direction of the final stroke. Those targets have separate masks so an ambiguous crossing can still contribute zone overlap and roughness supervision. [Image geometry and targets](../../Trajectory_Autoencoder/geometry.py)

The 96-value graph embedding decodes an ordered curve and zone labels along the curve. A local fit at the teacher's endpoint supplies a unit heading vector. Two smoothing scales on the dense image stroke give a lateral roughness measure in pixels, with short segments and junction neighborhoods masked. The encoder reports zone overlap, ordered visits, endpoint heading, and both a roughness summary and a profile along the inferred route when order is available. The roughness outputs describe geometry visible in the rendered photos. [Model and scoring code](../../Trajectory_Autoencoder/helpers.py)

The experiment compares the multi-task encoder with a coordinate-only encoder using the same single-image graph inputs and day splits. A linear classifier reads each frozen embedding to predict the next confirmed zone. The exported logs supply the target for that classifier. The autoencoder's training inputs and geometry labels come from the images and static map.

The pilot used 240 training days and 80 days each for validation and test, sampled by day from the original splits. Both encoders trained for 12 epochs, with checkpoints selected on validation loss. Each test prediction came from a single current PNG.

| Frozen image embedding | Validation accuracy | Test accuracy | Test log loss |
| --- | ---: | ---: | ---: |
| Coordinate reconstruction only | 36.25% | 36.25% | 1.6675 |
| Coordinate reconstruction with geometry targets | 43.04% | 40.18% | 1.5285 |

The multi-task embedding got 22 more forecasts right on the same 560 test reports. This pilot measures the combined effect of the geometry targets. [Pilot metrics](../../outputs/trajectory_autoencoder/image_only/metrics.json)

| Multi-task geometry metric | Held-out result |
| --- | ---: |
| Zone overlap F1 | 0.930 |
| Exact visit order on reports with a supported label and an emitted estimate | 0 of 4 |
| Mean heading error on reports with a supported label and an emitted estimate | 60.5° across 102 reports |
| Mean absolute roughness error for the image-level summaries | 0.090 px |
| Mean absolute roughness error along labeled route segments | 0.302 px |

The order and heading cutoffs were selected on validation by how well their scores identified reports with teacher labels. On test, the teacher supplied 16 complete order labels and 133 heading labels. The encoder emitted 20 orders and 396 headings, so many estimates had no image-derived reference for scoring. The coordinate-only encoder also reconstructed labeled curves more accurately (74.7 px RMSE versus 91.1 px). These results support the overlap features and the combined embedding for forecasting on this pilot. They leave visit order and heading as weak estimates.

```sh
python -m pip install -r archive/Guram_improved/requirements.txt
python -m archive.Trajectory_Autoencoder.helpers --device cpu --workers 4 --threads 3 \
  --train-days 240 --eval-days 80 --epochs 12 --output outputs/trajectory_autoencoder/image_only
```

Omit the day limits for the full release. The command saves both encoders, their linear probes, and the evaluation metrics to its output directory.

For feature extraction, pass the bytes of a single report PNG to the saved multi-task encoder.

```python
from pathlib import Path
from archive.Trajectory_Autoencoder.helpers import describe_image, load_autoencoder

model = load_autoencoder("outputs/trajectory_autoencoder/image_only/multitask.pt")
features = describe_image(model, Path("report.png").read_bytes())
```

### CatBoost and two-stage GRU ensemble

The ensemble loads the frozen CatBoost and two-stage GRU checkpoints and matches their eight-zone forecasts by simulated day and timestamp. The 26 head inputs include both eight-zone log-probability vectors, the one-hot current zone, and each model's change log-odds. The current zone comes from the public logs through the issue time. [Ensemble notebook](../../GRU_CatBoost_Ensemble/Ensemble_Model.ipynb) · [Data alignment and heads](../../GRU_CatBoost_Ensemble/helpers.py)

The flat head applies a linear layer and softmax over all eight zones. The structured head uses one linear layer to produce a change logit and eight destination logits. It assigns the stay probability to the current zone, masks that zone in the destination softmax, and allocates the change probability across the other seven zones.

```mermaid
flowchart TD
    SQLite["Visible report PNGs, public logs, and GPS"] --> GRU["Frozen two-stage GRU<br/>Eight zone probabilities"]
    SQLite --> Cat["Frozen CatBoost<br/>Eight zone probabilities"]
    SQLite --> Current["Current confirmed zone from public logs"]
    GRU --> Features["Pair forecasts by day and timestamp<br/>Log probabilities, current zone, and change log-odds"]
    Cat --> Features
    Current --> Features
    Features --> Flat["Flat linear head<br/>Softmax over all zones"]
    Features --> Structured["Structured linear head<br/>Stay or change and conditional destination"]
    Flat --> Output["Selected head outputs eight zone probabilities"]
    Structured --> Output
```

## Standalone model results

| Model | Validation accuracy | Validation log loss | Test accuracy | Test log loss |
| --- | ---: | ---: | ---: | ---: |
| Dual LSTM, current checkpoint | 61.25% | 0.9784 | 61.06% | 0.9984 |
| CNN–MLP | 63.95% | 0.9574 | 64.23% | 0.9617 |
| CatBoost | **67.12%** | 0.7953 | **66.40%** | 0.8140 |
| Tabular GRU | 66.71% | **0.7813** | 65.24% | **0.8016** |
| Improved two-stage GRU | 66.81% | 0.8119 | 65.38% | 0.8207 |
| Dual LSTM, original chart checkpoint | 62.32% | 0.9615 | 61.74% | 0.9830 |

The chart uses the original Dual LSTM checkpoint. The tables include both that checkpoint and the current one. The two current checkpoint files, `baseline.pt` and `baseline_saved.pt`, contain identical weights.

### Interpreting accuracy against simple baselines

Accuracy around 60% suggests useful predictive skill relative to simple strategies. The exploratory [zone percentages](../../Guram_baseline/zone_percentages.csv) provide context: averaging the seven forecast target checkpoints from 11:00 through 05:00 gives the following reference values. The 08:00 checkpoint is excluded because it is an input time, not a forecast target.

| Strategy | Reference accuracy | Basis |
| --- | ---: | --- |
| Uniform random choice among eight zones | 12.50% expected | Eight model classes |
| Always predict Plain, the most frequent zone overall | 23.10% | Seven target checkpoints in the CSV |
| Predict the most frequent zone separately for each target checkpoint | 39.74% | Seven target checkpoints in the CSV |
| Predict the current confirmed zone at the next checkpoint | 43.09% | 2,202 stays out of 5,110 current test forecasts |

The CSV values describe the original `data/train` distribution, whereas this report evaluates `data_2`. The CSV also labels checkpoints with no prior zone entry as `Unknown`; model evaluation defaults those cases to Den. Combining `Unknown` with Den leaves the two majority-strategy values above unchanged. These distribution summaries are descriptive references, not measured held-out baseline scores for `data_2`. A matched comparison would select the overall and per-checkpoint majority zones on `data_2/train` and score those fixed choices on the same test forecasts as the models.

On the current test set, 60% accuracy would exceed the current-zone strategy by 16.91 percentage points. It also exceeds the CSV's time-of-day reference by about 20.26 percentage points, although that comparison spans different datasets. This supports describing accuracy around 60% as promising relative to simple baselines; whether it is sufficient for practical use depends on the application and the consequences of incorrect predictions.

### Forecasts where the zone changes or stays the same

The two slices compare the confirmed zones at the issue and target reports. Accuracy in either slice still requires predicting the correct destination. There were 4,372 changes and 3,293 stays on validation, and 2,908 changes and 2,202 stays on test.

| Model | Validation changes | Validation stays | Test changes | Test stays |
| --- | ---: | ---: | ---: | ---: |
| Dual LSTM, current checkpoint | 49.52% | 76.83% | 48.59% | 77.52% |
| CNN–MLP | 53.93% | 77.25% | 53.65% | 78.20% |
| CatBoost | 56.52% | **81.20%** | 53.82% | **83.02%** |
| Tabular GRU | 57.43% | 79.02% | 53.99% | 80.11% |
| Improved two-stage GRU | **58.44%** | 77.92% | **55.88%** | 77.93% |

### Why CatBoost scores higher than the two-stage GRU

On the same 5,110 test forecasts, CatBoost got **112 more stays** right, and the GRU got **60 more changes** right. CatBoost predicted the current zone on 48.02% of all test forecasts, compared with 43.78% for the GRU. The net 52 additional correct forecasts account for CatBoost’s **1.02 percentage-point** lead. [Saved metrics](forecast_metrics.json) · [CatBoost test predictions](../../outputs/model_comparison/catboost_test.csv) · [GRU test predictions](../../outputs/model_comparison/gru_test.csv)

CatBoost gets the current location, confirmed zone, event timing, and counts of recent activity as explicit features. A tree can combine these signals directly, for example by splitting on location and then time since the last zone entry. The GRU also receives GPS and event information and learns a representation from the event sequence and the graph inferred from the cumulative trajectory images. Its graph pretraining optimizes coordinate reconstruction, and crossings or retraced paths can leave different visit orders consistent with the same image. [GRU architecture and graph fallback](GURAM_IMPROVED_RESULTS.md)

The earlier fixed-budget CatBoost control improved from **65.57%** validation accuracy with time and log features to **67.12%** when the observed GPS fix was added. Both GPS coordinates also rank highest in the saved CatBoost model’s feature importance. The shipped models differ in feature representation, training, and how they handle missing GPS, so the overall score gap cannot isolate the effect of replacing recurrence with boosted trees. [CatBoost input control](../../outputs/guram_improved/audit/gps_zone_change_trial.json)

### What the tabular GRU experiment showed

On the same test forecasts, the tabular GRU got **59 fewer zones right** than CatBoost, a **1.15 percentage-point** accuracy gap. It had lower test log loss, with **0.8016** versus **0.8140** for CatBoost and **0.8207** for the two-stage GRU. The tabular run used seed 7 and selected epoch 40 by validation log loss before evaluating the held-out test. This comparison shares the source features and splits with CatBoost and uses a different model and training procedure. [Saved validation and test metrics](forecast_metrics.json)

## Accuracy by forecast interval

Each interval contains 1,095 validation forecasts. The heatmap shows the empirical probability of each confirmed zone **at the target report**. For example, the 20:00 column shows the outcomes of the 17:00 → 20:00 forecasts. Each column sums to 100% before rounding. A dash means the zone had zero targets in that interval.

| Model accuracy with baseline lines | Confirmed-zone distribution |
| --- | --- |
| [![Validation accuracy by forecast interval with time-only majority and persistence lines](forecast_accuracy_comparison.png)](forecast_accuracy_comparison.png) | [![Probability of each confirmed zone at the seven target reports on validation](forecast_zone_distribution.png)](forecast_zone_distribution.png) |

The **time-only majority** baseline predicts the most common target zone for that interval on the **training** split. The **persistence** baseline predicts the last confirmed zone at the issue report. Both lines use the same validation forecasts as the model bars. [Saved baseline scores and validation zone counts](forecast_metrics.json)

| Baseline | Validation accuracy | Test accuracy |
| --- | ---: | ---: |
| Time-only majority | 39.90% | 41.06% |
| Persistence | 42.96% | 43.09% |

At 17:00 → 20:00, CatBoost led the time-only baseline by just 0.73 percentage points on validation (49.04% vs. 48.31%). On test, the time-only baseline led CatBoost in that interval (48.63% vs. 48.08%).

The model tables also show the tabular GRU and both Dual LSTM checkpoints.

| Forecast interval | Dual LSTM, original chart | Dual LSTM, current | CNN–MLP | CatBoost | Tabular GRU | Two-stage GRU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 08:00 → 11:00 | 63.93% | 62.83% | 63.93% | **64.20%** | 63.84% | 63.38% |
| 11:00 → 14:00 | 87.58% | 87.21% | 87.12% | 91.96% | **92.60%** | 91.87% |
| 14:00 → 17:00 | 65.30% | 64.29% | 66.67% | **66.85%** | 66.03% | 66.39% |
| 17:00 → 20:00 | 42.01% | 36.71% | 46.39% | **49.04%** | 48.49% | 48.95% |
| 20:00 → 23:00 | 58.54% | 56.80% | 61.28% | **62.47%** | 59.91% | 62.19% |
| 23:00 → 02:00 | 61.37% | 63.65% | 66.03% | 70.05% | **70.68%** | 69.95% |
| 02:00 → 05:00 | 57.53% | 57.26% | 56.26% | 65.30% | **65.39%** | 64.93% |

Each test interval contains 730 forecasts.

| Forecast interval | Dual LSTM, original chart | Dual LSTM, current | CNN–MLP | CatBoost | Tabular GRU | Two-stage GRU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 08:00 → 11:00 | 61.78% | 59.73% | 61.78% | 60.41% | 57.26% | 59.45% |
| 11:00 → 14:00 | 90.55% | 90.00% | 90.27% | 93.42% | 93.70% | 92.47% |
| 14:00 → 17:00 | 63.29% | 62.47% | 64.11% | 65.62% | 63.70% | 65.62% |
| 17:00 → 20:00 | 42.33% | 38.49% | 48.22% | 48.08% | 46.99% | 49.32% |
| 20:00 → 23:00 | 57.81% | 59.32% | 62.05% | 61.78% | 60.96% | 58.63% |
| 23:00 → 02:00 | 58.22% | 60.55% | 66.58% | 67.67% | 69.45% | 68.77% |
| 02:00 → 05:00 | 58.22% | 56.85% | 56.58% | 67.81% | 64.66% | 63.42% |

For all five models, 11:00 → 14:00 was the easiest interval and 17:00 → 20:00 was the hardest, on both splits.

## Ensemble results

Both base checkpoints stayed frozen while the heads were fitted. Five folds grouped the 1,095 validation days using seed 7. Each head was compared at four L2 strengths using predictions from folds it had held out. The highest accuracy selected the head and penalty, with log loss as the first tie-break. The selected head was refitted on all validation days before test scoring. [Ensemble metrics and checkpoint hashes](ensemble_metrics.json)

| Head | L2 | Out-of-fold accuracy | Log loss | Changes | Stays |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flat | 0.01 | 67.05% | 0.7857 | 57.18% | 80.14% |
| Structured, selected | 0.01 | **67.32%** | **0.7853** | 57.14% | **80.84%** |

The test set contains 5,110 forecasts, including 2,908 changes and 2,202 stays. The probability average gives the two checkpoints equal weight. The fixed specialist blend uses CatBoost's stay probability and spreads the remaining probability using the GRU's destination distribution given a change.

| Method | Test accuracy | Test log loss | Changes | Stays |
| --- | ---: | ---: | ---: | ---: |
| CatBoost | 66.40% | 0.8140 | 53.82% | **83.02%** |
| Two-stage GRU | 65.38% | 0.8207 | 55.88% | 77.93% |
| Probability average | 66.56% | 0.8048 | **55.95%** | 80.56% |
| Fixed specialist blend | **66.61%** | 0.8093 | 54.50% | 82.61% |
| Learned structured head | 66.26% | **0.7950** | 54.47% | 81.83% |

The fixed blend got 11 more forecasts right than CatBoost. The learned head got 19 more changes right and 26 fewer stays right than CatBoost, a net loss of seven correct forecasts. Its gain was in the probabilities assigned to the correct zones, as measured by log loss.

### Ensemble accuracy by test interval

Each interval contains 730 forecasts.

| Forecast interval | CatBoost | Two-stage GRU | Probability average | Fixed specialist blend | Learned structured head |
| --- | ---: | ---: | ---: | ---: | ---: |
| 08:00 → 11:00 | 60.41% | 59.45% | 60.27% | 60.41% | 58.49% |
| 11:00 → 14:00 | 93.42% | 92.47% | 93.29% | 93.29% | 93.01% |
| 14:00 → 17:00 | 65.62% | 65.62% | 66.03% | 65.89% | 67.12% |
| 17:00 → 20:00 | 48.08% | 49.32% | 50.41% | 49.32% | 49.45% |
| 20:00 → 23:00 | 61.78% | 58.63% | 60.41% | 61.23% | 60.41% |
| 23:00 → 02:00 | 67.67% | 68.77% | 68.63% | 68.36% | 68.63% |
| 02:00 → 05:00 | 67.81% | 63.42% | 66.85% | 67.81% | 66.71% |

Set `RUN_TEST = True` in the ensemble notebook to evaluate the bundled checkpoint. Set `RUN_FULL_TRAIN = True` as well to repeat the head selection and save a separate fitted checkpoint. [Ensemble notebook](../../GRU_CatBoost_Ensemble/Ensemble_Model.ipynb)

```sh
python -m pip install -r archive/GRU_CatBoost_Ensemble/requirements.txt
jupyter lab archive/GRU_CatBoost_Ensemble/Ensemble_Model.ipynb
```

## Earlier GRU experiments

In an earlier validation benchmark, a masked Transformer scored 65.81% accuracy with 0.8219 log loss. The GPS-anchored GRU from that run scored 66.71% with 0.8081 log loss. The logs-only and no-pretraining GRU controls scored 65.96% and 65.88%, respectively. [Earlier validation benchmark](../../outputs/guram_improved/gps_zone_change/validation_comparison.csv)

The later matched head experiment used the same pretrained graph encoder and GPS inputs for both heads. Moving from the flat head to the two-stage head improved validation change accuracy from 55.92% to 58.44% and reduced log loss from 0.8456 to 0.8119. Waterhole recall fell from 41.00% to 35.99%. [GRU architecture and experiment details](GURAM_IMPROVED_RESULTS.md)

## Reproduce the charts and scores

The original script, `outputs/guram_improved/render_selected_comparison.py`, read the Dual LSTM validation scores from `data_2/reconstruction.json` and the selected GRU scores from `outputs/guram_improved/waterhole_gps/head_comparison/two_stage_validation_by_checkpoint.csv`. The maintained script renders both charts from saved metrics. [Machine-readable scores and checkpoint hashes](forecast_metrics.json)

```sh
python -m archive.tools.compare_forecasts
```

To recompute the distribution and baseline scores from the `data_2` train, validation, and test databases, run `python -m archive.tools.compare_forecasts --refresh-baselines`.

To recompute the model scores as well, use the model dependencies and the original `data_2` databases with their `.meta.json` sidecars. Restore the earlier Guram checkpoint into the local evaluation directory and run the following commands.

```sh
python -m pip install -r archive/Guram_baseline/requirements.txt -r SimpleCNN/requirements.txt \
  -r archive/CatBoost_GRU/requirements.txt -r archive/Guram_improved/requirements.txt
mkdir -p outputs/model_comparison
git show 7b3b8c6dd84722d354144caadf3410d172b71540:Guram_baseline/checkpoints/baseline.pt \
  > outputs/model_comparison/guram_original.pt
python -m archive.tools.compare_forecasts --evaluate guram --evaluate simplecnn \
  --evaluate catboost --evaluate tabular_gru --evaluate gru --evaluate guram_original --collect
```
