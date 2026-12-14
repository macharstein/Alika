# Alika next-zone forecasting

## Task

At each report, predict the confirmed zone at the next report, three hours later. The confirmed zone is the most recent zone entered according to the public logs. It defaults to Den until the first entry. The seven forecasts in each day start at 08:00 and end at 02:00 the following morning. The 05:00 report closes the day.

The `data_2` SQLite release contains 1,825 training days, 1,095 validation days and 730 test days. The three models use report times, public logs and, where applicable, the cumulative route PNGs available when the forecast is issued. Calendar dates and row IDs provide ordering and bookkeeping. The next report and later logs supply training labels. [Release split plan](../../data_2/split_plan.json)

## Models

| Model | Inputs and architecture |
| --- | --- |
| [SimpleCNN](../../SimpleCNN/SimpleCNN_Model.ipynb) | Threshold and max-pool the visible PNGs to 128 × 128. Stack them in report order and pad to eight channels, then encode with two convolution and pooling blocks. One-hot encode and pad the visible events to 64 × 37, then flatten them for the log MLP. A feedforward head reads the two 64-value embeddings, the report-presence mask and the normalized report clock. |
| [Shallow_baseline](../../Shallow_baseline/CatBoost_Model.ipynb) | CatBoost reads 42 tabular features from report times and public logs. They cover the hour, latest weather and event, recent zone entries and their ages, and activity counts over 60, 180 and 1,440 minutes. |
| [GRU_model](../../GRU_model/GRU_Model.ipynb) | The same preprocessing, route CNN and log MLP as SimpleCNN produce a 137-value vector per report when combined with the mask and clock. A single layer of 64 GRU units reads the vectors in report order. Each hidden state feeds a linear classifier for the following report. State resets at the beginning of each simulated day. |

## Validation and test results

Multiclass log loss is the primary metric. Top-1 accuracy measures how often the most probable zone matches the target. Each full evaluation contains 7,665 validation forecasts or 5,110 test forecasts. SimpleCNN scores are from the existing evaluation of the bundled checkpoint.

<!-- comparison:start -->
| Model | Validation log loss | Validation accuracy | Test log loss | Test accuracy |
| --- | ---: | ---: | ---: | ---: |
| SimpleCNN | 0.9574 | 63.95% | 0.9617 | 64.23% |
| Shallow_baseline | Pending | Pending | Pending | Pending |
| GRU_model | Pending | Pending | Pending | Pending |
<!-- comparison:end -->

[Validation metrics by forecast interval](forecast_comparison.png) · [Machine-readable results](forecast_metrics.json)

## Reproduce the comparison

Run the Shallow and GRU notebooks from top to bottom to train their checkpoints and evaluate the validation split. Their test cells can be enabled after the model settings are fixed. The comparison command evaluates the three resulting checkpoints on both splits, checks all targets against a separate SQLite query, and refreshes the report table and figure.

```sh
python -m pip install -r Shallow_baseline/requirements.txt -r GRU_model/requirements.txt
python -m tools.compare_forecasts --evaluate simplecnn --evaluate catboost --evaluate gru --collect
```

[Historical experiments](../../archive/README.md)
