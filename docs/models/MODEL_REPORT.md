# Alika next-zone forecasting model comparison

**CatBoost led the three models on the held-out test set**, with 65.81% accuracy and 0.8475 log loss. It made 78 more correct forecasts than the GRU. Of those extra correct forecasts, 71 came from cases where the confirmed zone stayed the same.

[![Validation and test accuracy for six approaches and log loss for the three trained models](forecast_comparison.png)](forecast_comparison.png)

## Task and evaluation

Every three hours, each model predicts the probability of each of eight zones at the next report. The target is the zone in the latest public `ENTER_*` event through that report. Until the first entry, the confirmed zone defaults to Den. This definition measures the last confirmed zone, which can differ from the lion’s physical position.

Each day yields seven forecasts, from 08:00 → 11:00 through 02:00 → 05:00 the following morning. The `data_2` release has 1,825 training days, 1,095 validation days and 730 test days. That gives 12,775 training examples, 7,665 validation forecasts and 5,110 test forecasts. [Split plan](../../data_2/split_plan.json)

Multiclass log loss is the primary metric. It averages the negative natural log of the probability assigned to the correct zone. A confident mistake costs more than an uncertain one. Top-1 accuracy counts how often the most probable zone matches the target. An independent SQLite query checks each forecast’s day, issue time, current zone, target time and target zone. [Scoring code](../../tools/compare_forecasts.py)

## Model pipelines

All three models read the released SQLite reports and public logs. Each input ends at the issue time. Dates and record IDs establish order. The two neural models also use the visible cumulative route PNGs. All three pipelines run independently of LionSim.

### CatBoost · Shallow_baseline

CatBoost builds one row per report from the clock and public logs. It processes seven categorical columns directly. The remaining 35 features are numeric.

| Feature group | Count | Contents |
| --- | ---: | --- |
| Report clock | 1 | Hour of the forecast |
| Latest observations | 6 | Confirmed zone, weather, event type, minutes since the latest event and zone entry, and total entries so far |
| Recent entries | 8 | Zone and elapsed minutes for each of the last four entries |
| Activity counts | 27 | Counts of nine event types over the previous 60, 180 and 1,440 minutes within the day |

The activity counts cover waking, grooming, falling asleep, drinking, starting a chase, catching prey, failing a chase, starting to eat and finishing eating. Missing history uses an empty category and an age of 1,440 minutes. The fitted model uses 350 depth-5 trees, learning rate 0.05 and seed 7. [Notebook](../../Shallow_baseline/CatBoost_Model.ipynb) · [Feature code](../../Shallow_baseline/helpers.py)

```mermaid
flowchart TD
    DB["SQLite report times and public logs"] --> Visible["Select events through the issue time"]
    Visible --> Recent["Latest weather and event<br/>Event age and activity counts"]
    Visible --> Entries["Confirmed zone and entry history<br/>Last four zones and ages"]
    DB --> Hour["Report hour"]
    Hour --> Row["42 features per forecast"]
    Recent --> Row
    Entries --> Row
    Row --> Trees["CatBoost<br/>350 trees of depth 5"]
    Trees --> Output["Eight zone probabilities"]
```

[Mermaid source](catboost.mmd)

### SimpleCNN · CNN–MLP

Each visible PNG becomes a binary mask of pixels whose red, green and blue values all reach 200. Max pooling preserves thin route strokes at 128 × 128. Two 3 × 3 convolution blocks with 8 and 16 output channels encode the ordered stack of images.

Each public event contributes 35 one-hot values for zone, event and weather, plus normalized time and a presence flag. A log MLP with 128 hidden units encodes the flattened event history. The classifier joins 64 route values, 64 log values, eight report-presence flags and the normalized report clock. It predicts each forecast independently from its cumulative history. [Notebook](../../SimpleCNN/SimpleCNN_Model.ipynb) · [Model code](../../SimpleCNN/helpers.py)

```mermaid
flowchart TD
    DB["SQLite reports and public logs"] --> PNG["Visible cumulative route PNGs"]
    DB --> Logs["Visible public events"]
    DB --> Clock["Report presence mask and normalized clock"]
    PNG --> Stack["Threshold and max-pool to 128 × 128<br/>Stack in time order and pad to eight channels"]
    Logs --> Padded["One-hot fields, event time, and presence<br/>Pad to 64 × 37 and flatten"]
    Stack --> CNN["Two convolution and pooling blocks<br/>64-value route embedding"]
    Padded --> MLP["Log MLP<br/>64-value log embedding"]
    CNN --> Joined["Concatenate 137 values per report"]
    MLP --> Joined
    Clock --> Joined
    Joined --> Head["Classifier MLP<br/>128 hidden units"]
    Head --> Output["Softmax over eight zones"]
```

[Mermaid source](simplecnn.mmd)

### GRU_model · recurrent forecasting

The GRU reuses SimpleCNN’s preprocessing and both encoder architectures. It learns the encoder weights jointly with the recurrent layer. At each step, the GRU combines the current 137 values with its previous hidden state. For example, the 14:00 forecast can use the representations formed at 08:00 and 11:00 alongside the cumulative observations available at 14:00.

A linear layer converts each hidden state into eight scores. Training uses cross-entropy over all seven forecasts. The selected checkpoint came from epoch 20, which had the lowest validation log loss. Training stopped after five more epochs without improvement. [Notebook](../../GRU_model/GRU_Model.ipynb) · [Model code](../../GRU_model/helpers.py)

```mermaid
flowchart TD
    DB["SQLite reports and public logs"] --> PNG["Visible cumulative route PNGs"]
    DB --> Logs["Visible public events"]
    DB --> Clock["Report presence mask and normalized clock"]
    PNG --> Stack["Threshold and max-pool to 128 × 128<br/>Stack in time order and pad to eight channels"]
    Logs --> Padded["One-hot fields, event time, and presence<br/>Pad to 64 × 37 and flatten"]
    Stack --> CNN["Two convolution and pooling blocks<br/>64-value route embedding"]
    Padded --> MLP["Log MLP<br/>64-value log embedding"]
    CNN --> Joined["Concatenate 137 values per report"]
    MLP --> Joined
    Clock --> Joined
    Joined --> Steps["Order the visible report vectors within the day"]
    Steps --> GRU["One forward GRU layer<br/>64 hidden units"]
    Reset["Zero state at the start of each day"] --> GRU
    GRU --> Head["Linear classifier at each step"]
    Head --> Output["Softmax over eight zones"]
```

[Mermaid source](gru.mmd)

## Standalone model results

<!-- comparison:start -->
| Model | Validation log loss | Validation accuracy | Test log loss | Test accuracy |
| --- | ---: | ---: | ---: | ---: |
| SimpleCNN | 0.9574 | 63.95% | 0.9617 | 64.23% |
| Shallow_baseline | 0.8352 | 65.57% | 0.8475 | 65.81% |
| GRU_model | 0.8593 | 64.25% | 0.8760 | 64.29% |

### Reference strategies

| Rule | Validation accuracy | Test accuracy |
| --- | ---: | ---: |
| Overall majority | 23.37% | 23.11% |
| Majority by interval | 39.90% | 41.06% |
| Persistence | 42.96% | 43.09% |
<!-- comparison:end -->

Both majority rules use the 12,775 **training targets** to choose their answers. Those choices stay fixed throughout validation and testing.

- **Overall majority** always predicts Plain, the most frequent training target with 2,951 occurrences.
- **Majority by interval** chooses the most frequent training target separately for each three-hour interval. For example, it predicts Shade at 11:00 and Hunting ground at 20:00.
- **Persistence** repeats the confirmed zone at the issue time. It provides a reference for how often the zone stays the same.

The rules make a single choice, so the comparison uses accuracy for them. Time-specific choices gained 17.95 percentage points over always picking Plain on test. CatBoost gained a further 24.76 points over the interval rule.

### Forecasts where the zone changes or stays the same

| Model | Same zone · 2,202 test forecasts | Changed zone · 2,908 test forecasts |
| --- | ---: | ---: |
| CatBoost | 1,798 correct (81.65%) | 1,565 correct (53.82%) |
| GRU | 1,727 correct (78.43%) | 1,558 correct (53.58%) |
| SimpleCNN | 1,722 correct (78.20%) | 1,560 correct (53.65%) |

The GRU and SimpleCNN differed by only three correct predictions on test. Their probability estimates differed more. The GRU reduced average log loss from 0.9617 to 0.8760, an 8.9% reduction. The models used different training schedules, so this comparison alone cannot isolate the effect of recurrence.

## Accuracy by forecast interval

Each validation interval has 1,095 forecasts and each test interval has 730. The bars show the three trained models. The lines show the three reference rules. Bold values mark the highest accuracy in each row.

### Validation

[![Validation accuracy by forecast interval](forecast_accuracy_val.png)](forecast_accuracy_val.png)

| Forecast interval | Most frequent training zone | Overall majority | By interval | Persistence | CatBoost | GRU | SimpleCNN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 08:00 → 11:00 | Shade | 40.73% | 39.00% | 18.26% | 63.29% | **64.02%** | 63.93% |
| 11:00 → 14:00 | Shade | 18.72% | 53.24% | 66.48% | **87.31%** | 86.85% | 87.12% |
| 14:00 → 17:00 | Shade | 12.15% | 37.81% | 65.30% | **67.03%** | 65.57% | 66.67% |
| 17:00 → 20:00 | Hunting ground | 17.63% | **48.31%** | 22.28% | 47.76% | 47.40% | 46.39% |
| 20:00 → 23:00 | Plain | 38.26% | 38.26% | 31.87% | **61.64%** | 59.00% | 61.28% |
| 23:00 → 02:00 | Feeding spot | 14.70% | 31.42% | 39.27% | **68.68%** | 66.94% | 66.03% |
| 02:00 → 05:00 | Feeding spot | 21.37% | 31.23% | 57.26% | **63.29%** | 60.00% | 56.26% |

### Held-out test

[![Test accuracy by forecast interval](forecast_accuracy_test.png)](forecast_accuracy_test.png)

| Forecast interval | Most frequent training zone | Overall majority | By interval | Persistence | CatBoost | GRU | SimpleCNN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 08:00 → 11:00 | Shade | 35.62% | 41.23% | 17.81% | **61.92%** | 58.08% | 61.78% |
| 11:00 → 14:00 | Shade | 16.71% | 55.34% | 69.86% | 89.86% | 89.73% | **90.27%** |
| 14:00 → 17:00 | Shade | 10.68% | 40.27% | 64.66% | **65.75%** | 64.79% | 64.11% |
| 17:00 → 20:00 | Hunting ground | 19.73% | 48.63% | 18.90% | 48.49% | **50.14%** | 48.22% |
| 20:00 → 23:00 | Plain | 41.23% | 41.23% | 33.56% | **62.74%** | 61.78% | 62.05% |
| 23:00 → 02:00 | Feeding spot | 14.79% | 30.41% | 38.49% | 66.30% | **66.85%** | 66.58% |
| 02:00 → 05:00 | Feeding spot | 23.01% | 30.27% | 58.36% | **65.62%** | 58.63% | 56.58% |

The largest gap between CatBoost and the GRU came at 02:00 → 05:00. CatBoost made 479 correct forecasts and the GRU made 428. That 51-forecast difference accounts for about two thirds of CatBoost’s overall lead. At 17:00 → 20:00, the GRU led with 50.14% accuracy, while the interval rule reached 48.63%.

### Distribution of confirmed zones

[![Percentage of validation targets in each zone by target report time](forecast_zone_distribution.png)](forecast_zone_distribution.png)

Each column groups validation targets by the time being predicted. For example, the 20:00 column shows outcomes for forecasts issued at 17:00. Hunting ground accounts for 48.3% of these targets, explaining why a fixed answer is competitive in that interval. A dash marks zero observations. Each column sums to 100% before rounding.

[Scores, training choices and zone counts](forecast_metrics.json)

## Reproduce the comparison

These commands verify the released rows, evaluate the bundled checkpoints on both splits, check the targets against an independent SQLite query, and refresh the summary table and figures. The comparison tool isolates CatBoost and PyTorch in separate processes. All three notebooks save retrained weights separately.

```sh
python -m pip install -r Shallow_baseline/requirements.txt -r GRU_model/requirements.txt
python -m tools.compare_forecasts --evaluate catboost --evaluate simplecnn --evaluate gru --collect
```

[Project setup](../../README.md)
