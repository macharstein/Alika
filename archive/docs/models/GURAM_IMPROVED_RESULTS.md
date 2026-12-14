# Predict Alika’s next zone

Open [`GRU_Model.ipynb`](../../Guram_improved/GRU_Model.ipynb) for the full walkthrough. The notebook uses the cumulative PNGs and public updates from [Guram’s baseline](../../Guram_baseline/data.ipynb), plus the observed GPS fix at each report. Each day has seven forecasts. The forecast returns eight zone log-probabilities in Guram’s class order. The target is the last zone confirmed by an `ENTER_*` event at or before the next checkpoint. It defaults to `Den` when there has been no entry.

## Selected model and architecture

The improved model is the **GPS GNN–GRU with the two-stage head**. The notebook’s evaluation mode loads [the bundled checkpoint](../../Guram_improved/checkpoints/gru.pt).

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

Observed GPS improved top-1 accuracy in this control. In a separate validation check, the Den and previous-position fallback reduced endpoint errors over 500 m from 43.2% to 37.6% with sporadic missing fixes and from 45.6% to 38.5% with whole-day outages. These are endpoint measurements. [Fallback validation results](../../outputs/guram_improved/waterhole_gps/fallback_validation.json)

In the matched neural comparison, both heads used the same GPS inputs, Waterhole features, pretrained GNN, and missing-GPS augmentation. The two-stage head reached **58.44% accuracy on zone changes**, compared with **55.92%** for the flat head. It also had lower validation log loss (**0.8119** versus **0.8456**). Waterhole recall favored the flat head (**41.00%** versus **35.99%**). The two-stage head was selected for its better zone-change accuracy and log loss. [Matched head comparison](../../outputs/guram_improved/waterhole_gps/head_comparison/validation_comparison.csv)

## Comparison with the other models

The master report contains the validation and held-out test scores for the selected GRU checkpoint, alongside the Dual LSTM, CNN–MLP, and CatBoost. [Master model report](MODEL_REPORT.md)

## Run the standalone notebook

Install the model requirements from the repository root, then open the GRU notebook. The first code cell contains all run settings.

```sh
python -m pip install -r archive/Guram_improved/requirements.txt
jupyter lab archive/Guram_improved/GRU_Model.ipynb
```

The notebook uses the original `data_2` train, validation, and test databases with their `.meta.json` sidecars. It loads the bundled selection by default and offers a small CPU verification. Enable `RUN_FULL_TRAIN` to fit a fresh model, `RESUME` to continue an existing fit, and `RUN_TEST` for held-out evaluation. New runs save separate training checkpoints beside the bundled model.

New GRU runs monitor validation log loss. Once the encoder is unfrozen, training stops after five consecutive epochs without a loss decrease of at least 0.001 from the last qualifying loss, or at the epoch limit. Smaller gains can accumulate toward the threshold. The checkpoint still keeps the weights with the lowest observed validation loss, using accuracy to break a tie. Set `MIN_DELTA` and `PATIENCE` in the first notebook cell to adjust the rule.

The GRU implementation lives in [one helper file](../../Guram_improved/helpers.py). The shared [forecast reader](../../tools/forecast_data.py) validates split metadata, reconstructs GPS fixes, and applies the same timestamp and target rules for the GRU and CatBoost.

```sh
python -m pytest -q archive/Guram_improved/test_legacy_gps_gru_pipeline.py
```
