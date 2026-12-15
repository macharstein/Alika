# Alika · Where will the lion be in three hours?

**Deep Learning Project**  
*Guram Matcharashvili, Nino Matcharashvili, Dachi Tchotashvili*

[GitHub repository](https://github.com/macharstein/Alika) · [Model report](docs/models/MODEL_REPORT.md) · [Results](#how-the-models-compared) · [Conclusions](#conclusions)

---

> **17:00 · First day of the test set**  
> At 16:04, the lion woke up in Shade. At 16:47, it entered Waterhole and drank. The weather is clear. The next report arrives at 20:00.  
> **Which zone would you pick?**

You could stick with Waterhole. You could also bet that, by evening, the lion will have reached Hunting ground. Both guesses have something going for them. We wanted to find out how often the day's history could help us choose between them.

Our goal was to predict the lion's **next confirmed zone** three hours ahead and give a probability for each of eight possible answers. We started with guesses anyone could make, trained a model on the event log, then gave two neural networks the route itself. The biggest surprise was how much the difficulty changed over the course of a single day.

## A day in the life of a simulated lion

The idea came from GPS wildlife tracking. A collar can trace where an animal has been, but the next stretch of its route is still a question. We built that uncertainty into **LionSim 6.1.0** with familiar parts of a lion's day, including resting in the heat, visiting water, hunting and feeding.

We generated **3,650 independent days** for one synthetic lion. Every day began at 05:00 with new weather and hidden conditions, such as prey availability or the presence of a rival. These influenced the lion's choices. Random variation in timing, destinations and movement meant that two days with similar mornings could end very differently.

Midday rest shows how we balanced routine and chance. An earlier version always sent the lion to Shade. In one diagnostic run, that made the 14:00 answer identical on all 200 days. We changed the simulator to choose a rest site according to the weather. On a hot day, Shade had an 80% chance of being chosen. In rain, that fell to 10% and Den became the favourite. The lion still had to travel there. These were [simulation settings](archive/docs/lionsim/MIDDAY_REST.md) we chose for the experiment. All the observations in this study are synthetic.

### What could a model see?

The simulator recorded a noisy GPS position every minute. Every three hours it drew the route so far as a 1,000 × 1,000 PNG. The public event log recorded times, events, zones and weather. The models read the released SQLite databases independently of the simulator. They had no access to the lion's intended destination or hidden conditions.

| 08:00 | 11:00 | 14:00 | 17:00 | 20:00 | 23:00 | 02:00 | 05:00 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Kopje | Plain | Shade | Waterhole | **?** | — | — | — |

*The first test day as seen at 17:00. We have four reports in hand. The question mark is the next forecast.*

A zone becomes confirmed when the log records an `ENTER_*` event. We use Den until the first entry. The eight possible labels are **Den, Shade, Kopje, Waterhole, Hunting ground, Feeding spot, Plain** and **Road**. If the lion leaves Waterhole and is still travelling at 20:00, Waterhole remains the answer until another entry appears. This distinction matters whenever we talk about staying or moving.

Eight reports gave us seven forecasts per day. The first used the history through 08:00 to predict 11:00. The last used the history through 02:00 to predict 05:00 the following morning. We kept whole days together in each split, so a morning in training could never reveal part of an evening in the test set.

| Split | Days | Route images | Forecasts | Purpose |
| --- | ---: | ---: | ---: | --- |
| Training | 1,825 | 14,600 | 12,775 | Learn patterns and choose the most frequent zones |
| Validation | 1,095 | 8,760 | 7,665 | Compare models and select the GRU checkpoint |
| Held-out test | 730 | 5,840 | 5,110 | Measure performance on unseen days |
| **Total** | **3,650** | **29,200** | **25,550** | |

[Data generation](docs/lionsim/README.md) · [Split plan and seeds](data_2/split_plan.json)

## How far can a guess take us?

**Pick a zone at random.** If we draw one of eight names from a hat before every report, we expect to be right 1 time in 8, or **12.50%**. That holds even if the lion visits some zones much more often than others.

**Always pick the most popular zone.** Plain appeared 2,951 times among the 12,775 training targets, more often than any other zone. Always answering Plain nearly doubled our chances. It also meant giving the same answer at lunchtime and in the middle of the night.

**Let the clock decide.** We counted the most common training answer separately for each interval. The rule picked Shade for the first three forecasts, Hunting ground for 20:00, Plain for 23:00 and Feeding spot for both overnight reports. We froze both popularity rules before validation and testing.

**Repeat the last confirmed zone.** This rule, called *persistence*, was the first one to use anything about the particular day we were forecasting. If the last entry was Waterhole, it picked Waterhole.

| Strategy | Validation accuracy | Test accuracy | Correct on test |
| --- | ---: | ---: | ---: |
| Uniform random guess | 12.50% expected | 12.50% expected | — |
| Always Plain | 23.37% | 23.11% | 1,181 |
| Most frequent zone by interval | 39.90% | 41.06% | 2,098 |
| Repeat the confirmed zone | **42.96%** | **43.09%** | **2,202** |

Knowing the time bought us **917 more correct forecasts** than always choosing Plain, a gain of 17.95 percentage points. Persistence added another 104 correct answers overall. At 17:00, though, persistence was right only 18.90% of the time. The clock's choice of Hunting ground was right 48.63% of the time.

Our opening question now had two competing answers. Could a model learn **when to trust the clock and when to trust the latest observation**?

## Three ways to read the same day

### How we scored a forecast

The rules above make a single choice, so we compared them by **accuracy**. For a trained model, we counted its most probable zone as its choice. We also wanted to know how much probability it gave the answer that turned out to be right.

Our primary score was **multiclass log loss**, the average of `−ln(p)` over all forecasts, where `p` is the probability assigned to the correct zone. Lower is better. This is the cross-entropy objective used to train all three models.

| Probability given to the correct zone | Loss for that forecast |
| ---: | ---: |
| 90% | 0.105 |
| 50% | 0.693 |
| 10% | 2.303 |

Two models can both choose the wrong zone. The one that left a reasonable chance for the actual outcome pays a smaller penalty. That distinction became important when we compared the neural networks.

### 1 · Can the event log tell us enough?

**CatBoost** was our first learned model. Imagine two reports that both say Waterhole. In one, the lion arrived thirteen minutes ago. In the other, the last entry was three hours ago. Persistence treats them identically. We gave CatBoost enough information to distinguish them.

We turned each report into a row of **42 features**. Dates and record IDs kept events in order, including events with identical timestamps. We excluded those identifiers from the inputs and cut the log off at the forecast time.

| Feature group | Count | What the model saw |
| --- | ---: | --- |
| Clock | 1 | Hour of the report |
| Latest observations | 6 | Confirmed zone, weather, latest event, minutes since that event and since the last entry, total entries so far |
| Recent entries | 8 | Zone and age in minutes for each of the four most recent entries |
| Activity | 27 | Counts of nine event types over the last 60, 180 and 1,440 minutes, limited to the current day |

We counted waking, grooming, falling asleep, drinking, starting a chase, catching prey, failing a chase, starting to eat and finishing a meal. Missing history received an empty category and an age of 1,440 minutes. CatBoost handled seven categorical features directly. The other 35 were numeric.

CatBoost built a sequence of small decision trees. Each new tree adjusted the previous ensemble's scores to reduce multiclass log loss. A tree could combine the hour, a recent sleep event and the current zone in a single decision. We used **350 trees of depth 5**, a learning rate of **0.05** and seed **7**.

With the clock and logs alone, CatBoost reached **65.57% validation accuracy** and **0.8352 validation log loss**. The route images were still sitting unused in the database.

#### CatBoost architecture

![42 clock and log features feed 350 decision trees](docs/models/catboost_architecture.png)

[Diagram source](docs/models/catboost.mmd) · [CatBoost notebook](Shallow_baseline/CatBoost_Model.ipynb) · [Feature construction](Shallow_baseline/helpers.py)

### 2 · What if we could see the route?

A log can tell us when the lion entered a zone. The path can show a turn, a detour or a stretch of travel before the next entry appears. **SimpleCNN** used a convolutional neural network to look for shapes in the route and a second network to read the events. The same small filters scanned every part of the image, so a bend in the path could register wherever it occurred.

| Step | Route images | Event history |
| --- | --- | --- |
| **Prepare** | Keep pixels with red, green and blue values all at least 200. Max-pool to 128 × 128 so thin white paths survive. | Encode zone, event and weather with 35 one-hot values. Add minutes since 05:00 divided by 1,440 and a flag for a real event. |
| **Arrange** | Stack visible cumulative images in time order. Fill unused slots with zeros up to eight channels. | Pad to 64 rows of 37 values and flatten the history. |
| **Learn** | Apply two 3 × 3 convolution and pooling blocks with 8 and 16 output channels. | Pass the history through a multilayer perceptron with 128 hidden units. |
| **Output** | 64 route features | 64 event features |

We joined the two sets of features with eight flags marking available reports and one normalized clock value. This gave the classifier **137 inputs**. A hidden layer with 128 units produced the features for eight final scores, which softmax converted into zone probabilities.

Each forecast used the full history available at that moment. The network started fresh for the next forecast. We trained both branches together with cross-entropy, using Adam at a learning rate of **0.001**, batches of **16 forecasts** and **12 epochs**.

SimpleCNN reached **63.95% validation accuracy** and **0.9574 log loss**. The extra input had yet to produce a better overall forecast. We wondered whether the network was missing something about how the route had developed between reports.

#### SimpleCNN architecture

![Route and event features join report timing in a feedforward classifier](docs/models/simplecnn_architecture.png)

[Diagram source](docs/models/simplecnn.mmd) · [SimpleCNN notebook](SimpleCNN/SimpleCNN_Model.ipynb) · [Image processing and network](SimpleCNN/helpers.py)

### 3 · Would it help to remember earlier reports?

At 14:00, SimpleCNN could see the morning's entire route. A **gated recurrent unit (GRU)** could also carry forward what it had learned to remember from the 08:00 and 11:00 reports. Its gates decided how much earlier information to keep as each new report arrived.

We reused the two encoder designs and trained their weights jointly with a single forward GRU layer. Each step combined the current **137 inputs** with a **64-value hidden state**. A linear layer mapped that state to eight zone scores. We reset the state to zero at the start of every independent day.

We averaged cross-entropy across all seven forecasts, training with AdamW at **0.0003** in batches of **eight whole days**. We allowed up to 30 epochs. Validation loss was lowest at **epoch 20** and failed to improve for five more epochs, so we kept the epoch 20 weights.

Validation accuracy rose slightly to **64.25%**, while log loss fell to **0.8593**. The GRU appeared to be changing the probabilities more than the winning answer. Would that hold up on unseen days?

#### GRU architecture

![A recurrent layer processes the seven report vectors in time order](docs/models/gru_architecture.png)

[Diagram source](docs/models/gru.mmd) · [GRU notebook](GRU_model/GRU_Model.ipynb) · [Sequence model and training](GRU_model/helpers.py)

## Back at Waterhole

At 17:00 on the first test day, **all three models chose Hunting ground**. So did the clock. At 18:38 the lion drank again. When the 20:00 report arrived, the last confirmed zone was still **Waterhole**. Persistence had beaten every trained model.

We now had a second chance. With the new report in hand, what would the 23:00 answer be?

| Forecast made at 20:00 | Probability of Waterhole | Probability of Road | Top choice |
| --- | ---: | ---: | --- |
| CatBoost | 57.50% | 15.75% | Waterhole |
| SimpleCNN | 70.28% | 23.12% | Waterhole |
| GRU | 42.05% | **42.90%** | **Road** |

At **22:29**, the log recorded `ENTER_ROAD`. The GRU had put Road ahead of Waterhole by just **0.85 percentage points**. The table shows those two probabilities out of the eight each model produced.

On the strength of that evening, we might have picked the GRU. We had another 729 days to consider.

## How the models compared

**CatBoost led on both measures**, getting 3,363 of 5,110 test forecasts right and recording the lowest log loss at 0.8475. It beat persistence by 1,161 correct answers. Against the clock rule, it gained 1,265 correct answers, or 24.76 percentage points.

| Model | Validation loss ↓ | Validation accuracy ↑ | Test loss ↓ | Test accuracy ↑ | Correct on test |
| --- | ---: | ---: | ---: | ---: | ---: |
| **CatBoost** | **0.8352** | **65.57%** | **0.8475** | **65.81%** | **3,363** |
| GRU | 0.8593 | 64.25% | 0.8760 | 64.29% | 3,285 |
| SimpleCNN | 0.9574 | 63.95% | 0.9617 | 64.23% | 3,282 |

[![Validation and test accuracy for the three reference rules and three models, alongside model log loss](docs/models/forecast_comparison.png)](docs/models/forecast_comparison.png)

The GRU got just **three more forecasts right** than SimpleCNN. Yet its test log loss was **8.9% lower**. Even on unseen days, the clearest difference between the networks was how they distributed probability across the eight zones. They also used different optimizers and training schedules, so we can't tell how much of the improvement came from recurrence alone.

### Was the lion easier to predict when it stayed put?

We split the test forecasts according to whether the confirmed zone matched at the two report times. A matching pair can include a trip away and back between reports.

| Model | Same zone · 2,202 forecasts | Changed zone · 2,908 forecasts |
| --- | ---: | ---: |
| CatBoost | **1,798 correct (81.65%)** | **1,565 correct (53.82%)** |
| GRU | 1,727 correct (78.43%) | 1,558 correct (53.58%) |
| SimpleCNN | 1,722 correct (78.20%) | 1,560 correct (53.65%) |

Of CatBoost's **78** extra correct answers over the GRU, **71** came from forecasts where the confirmed zone stayed the same. When the zone changed, only seven correct answers separated the best and worst results. Predicting where the lion would go remained the hardest part of the problem.

## When was the lion predictable?

[![Test accuracy by time of day. All three models peak near 90 percent for the 14:00 report and fall to about 50 percent for 20:00.](docs/models/forecast_accuracy_test.png)](docs/models/forecast_accuracy_test.png)

*Each interval contains 730 test forecasts. Bars show the trained models and lines show the three reference rules.*

### 11:00 → 14:00 · One event made a big difference

SimpleCNN got **659 of 730** midday forecasts right. Always picking Shade would have given us only 404. To understand the difference, we went back to the public logs and checked whether the lion had already fallen asleep by 11:00.

| What the log showed by 11:00 | Test days | Same confirmed zone at 14:00 |
| --- | ---: | ---: |
| At least one `FELL_ASLEEP` event | 482 | **481 (99.79%)** |
| No `FELL_ASLEEP` event yet | 248 | **29 (11.69%)** |

The same instruction, “repeat the last zone,” was almost perfect in one group and usually wrong in the other. This gives us a concrete example of useful information in the log. The counts alone can't tell us how much weight each model gave that event.

### 17:00 → 20:00 · The evening was wide open

All eight zones appeared as 20:00 outcomes on the test set. The GRU led with **366** correct forecasts. Simply answering Hunting ground every evening got **355** right. That's an advantage of just **11 forecasts in 730 days**. On validation, the fixed rule actually beat all three models.

[![Distribution of confirmed zones by target time on the validation set](docs/models/forecast_zone_distribution.png)](docs/models/forecast_zone_distribution.png)

*Read each column as the time being predicted. At 14:00, validation outcomes were confined to three zones. At 20:00, Hunting ground accounted for 48.3% and the rest were spread across seven other zones. A dash means zero observations. Each column totals 100% before rounding.*

### 02:00 → 05:00 · Where CatBoost pulled ahead

CatBoost got **479** overnight forecasts right, against **428** for the GRU and **426** for persistence. That single interval accounted for **51 of the 78** forecasts separating CatBoost and the GRU overall. A model ranking for the whole day can hide a very different story at a particular hour.

### All seven intervals

The first column gives the forecast time and the target time. The next column gives the choice learned from training for that interval. **Bold** marks the highest accuracy in each row.

#### Held-out test · 730 forecasts per row

| Interval | Clock picks | Always Plain | By interval | Persistence | CatBoost | GRU | SimpleCNN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 08:00 → 11:00 | Shade | 35.62% | 41.23% | 17.81% | **61.92%** | 58.08% | 61.78% |
| 11:00 → 14:00 | Shade | 16.71% | 55.34% | 69.86% | 89.86% | 89.73% | **90.27%** |
| 14:00 → 17:00 | Shade | 10.68% | 40.27% | 64.66% | **65.75%** | 64.79% | 64.11% |
| 17:00 → 20:00 | Hunting ground | 19.73% | 48.63% | 18.90% | 48.49% | **50.14%** | 48.22% |
| 20:00 → 23:00 | Plain | 41.23% | 41.23% | 33.56% | **62.74%** | 61.78% | 62.05% |
| 23:00 → 02:00 | Feeding spot | 14.79% | 30.41% | 38.49% | 66.30% | **66.85%** | 66.58% |
| 02:00 → 05:00 | Feeding spot | 23.01% | 30.27% | 58.36% | **65.62%** | 58.63% | 56.58% |

#### Validation · 1,095 forecasts per row

[![Validation accuracy by forecast interval for the three models and reference rules](docs/models/forecast_accuracy_val.png)](docs/models/forecast_accuracy_val.png)

| Interval | Clock picks | Always Plain | By interval | Persistence | CatBoost | GRU | SimpleCNN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 08:00 → 11:00 | Shade | 40.73% | 39.00% | 18.26% | 63.29% | **64.02%** | 63.93% |
| 11:00 → 14:00 | Shade | 18.72% | 53.24% | 66.48% | **87.31%** | 86.85% | 87.12% |
| 14:00 → 17:00 | Shade | 12.15% | 37.81% | 65.30% | **67.03%** | 65.57% | 66.67% |
| 17:00 → 20:00 | Hunting ground | 17.63% | **48.31%** | 22.28% | 47.76% | 47.40% | 46.39% |
| 20:00 → 23:00 | Plain | 38.26% | 38.26% | 31.87% | **61.64%** | 59.00% | 61.28% |
| 23:00 → 02:00 | Feeding spot | 14.70% | 31.42% | 39.27% | **68.68%** | 66.94% | 66.03% |
| 02:00 → 05:00 | Feeding spot | 21.37% | 31.23% | 57.26% | **63.29%** | 60.00% | 56.26% |

## Conclusions

The simulated lion followed a **semi-random routine**. We could often recognise that a rest had begun, but it was much harder to anticipate a new destination. Even our best model missed **1,747 forecasts**, including **1,343** where the confirmed zone changed.

The patterns ranged from unmistakable at midday to barely visible in the evening. A sleep event divided the midday forecasts into two strikingly different groups. By evening, the best model gained only 1.51 percentage points over a guess based on the clock. **How much we could predict depended on when we asked.**

For this dataset, we would choose **CatBoost**. It produced the best overall probabilities and the most correct forecasts without processing images. The GRU's narrow call on Road is still worth remembering. A model can be useful at a particular moment even when another model wins over the whole day.

## Lessons learned

- **Give a simple rule a fair chance.** Comparing the evening forecast with random guessing would have made 50.14% look impressive. Comparing it with 48.63% put the gain in perspective.
- **Keep the probabilities.** Three extra correct answers made the neural models look almost identical. Log loss showed a meaningful difference in the probabilities they assigned.
- **Check what the label really measures.** A last confirmed entry can stay unchanged while the lion travels. The conclusions apply to reports from this simulator. Predicting a wild lion's physical position would require separate evidence.
- **Inspect how the data was made.** The original midday schedule would have rewarded memorising a fixed answer. Varying the rest site gave the models a reason to use the day's observations.

## What we would try next

1. **Isolate the value of the route.** Train log-only, image-only and combined networks with matched training settings. Then add the GRU under the same conditions. Compare the changes in log loss across several seeds.
2. **Separate staying from choosing a destination.** First estimate the probability that the confirmed zone will change. Then distribute that probability among the other seven zones. Track performance on changed zones alongside overall log loss.
3. **Test the small gains on fresh days.** Use validation data to choose any time-specific strategy, then evaluate it on a new simulation split. Resample whole days to put uncertainty intervals around differences as small as 11 evening forecasts.
4. **Test how far the patterns travel.** Vary weather frequencies and rest schedules in new simulations. If suitable collar data becomes available, define comparable zone entries and evaluate on animals and days held out from training.

---

## Reproducing the results

The [scoring tool](tools/compare_forecasts.py) checks each forecast's day, issue time, current zone, target time and target zone against an independent SQLite query. The [saved metrics](docs/models/forecast_metrics.json) include the training choices, zone counts, split scores and checkpoint hashes.

From the repository root, use Python 3.12 with the three `data_2` databases in place. The [setup guide](README.md#data-setup-for-a-source-checkout) covers obtaining or rebuilding them.

```sh
python -m pip install -r Shallow_baseline/requirements.txt -r GRU_model/requirements.txt
python -m tools.verify_release
python -m tools.compare_forecasts --evaluate catboost \
    --evaluate simplecnn --evaluate gru --collect
```

The comparison runs CatBoost and PyTorch in separate processes, evaluates the bundled checkpoints on validation and test days, and refreshes the figures and summary in the [model report](docs/models/MODEL_REPORT.md). The notebooks save retrained weights separately.

### Checking the two examples from the test set

For the Waterhole example, select `day_index = 1` in `data_2/test/lion_test.db`. Run each model's `predict_pipeline` with the bundled checkpoint for 17:00 and 20:00. The table uses the probabilities of Waterhole and Road from the 20:00 forecast.

For the sleep comparison, run the following from the repository root. The day starts at 05:00, so the filter excludes events from the following morning.

```python
from tools.compare_forecasts import TEST_PATH, expected_rows, read_only

forecasts = expected_rows(TEST_PATH)
midday = forecasts[forecasts.checkpoint == "11:00"]
with read_only(TEST_PATH) as db:
    asleep = {row[0] for row in db.execute("""
        SELECT DISTINCT day_index FROM logs
        WHERE event_name = 'FELL_ASLEEP'
          AND time_of_day BETWEEN '05:00:00' AND '11:00:00'
    """)}
same_zone = midday.current_zone == midday.target_zone
groups = same_zone.groupby(midday.day_id.isin(asleep))
print(groups.agg(["sum", "size", "mean"]))
```
