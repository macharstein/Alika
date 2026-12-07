# Midday rest-location update — simulator 6.1.0

The original schedule sent every day to Shade. On 200 diagnostic days (seed 6101),
the 14:00 report placed the lion in Shade 200/200 times, including all 27 rainy days.
Rain only delayed departure and shortened sleep; it did not offer another rest location.

The new schedule chooses a midday rest site once, when the trip starts. It moves
there normally and sleeps there; it never modifies a report label or teleports
the lion at 14:00. The chosen destination is internal and is not exported as a model input.

| Weather | Shade choice | Den choice | Plain choice |
|---|---:|---:|---:|
| Hot |80%|20%|0%|
| Clear |60%|25%|15%|
| Overcast |35%|25%|40%|
| Rain |10%|80%|10%|

These are declared synthetic choices, not field-estimated lion probabilities.
They are configurable at `learnability.behaviour.midday_rest_probabilities`.
They imply 52.5% Shade choices under the default weather mix, not a hard occupancy quota.
The old Shade-only midday prior was replaced by weather-weighted rest-site priors.
Sleep timing, heat effects, wake rules, fatigue/temperature thresholds, GPS noise,
report times, event vocabulary and rendering are unchanged. A trip to Den now
counts as travel toward a cooling refuge, as Den was already a cooling zone.
Overheated trips toward an exposed site can still divert to Shade.
Arrival at the selected rest site prioritizes the scheduled nap over a scouting/patrol dwell.

## Measurement

One declared candidate was measured; no parameter was tuned after inspecting its results.
Each 500-day run used 200/200/100 resume chunks, four workers and no images.
The independent second seed was not used to select parameters.
The matched first 200 seed 6101 days changed from 100% to 49.0% at 14:00.

| Condition at 14:00 | Seed 6101 (500 days) | Seed 6102 (500 days) |
|---|---:|---:|
| Overall | 52.8% (264/500) | 50.6% (253/500) |
| Hot | 75.2% (97/129) | 83.6% (102/122) |
| Clear | 59.8% (119/199) | 52.7% (108/205) |
| Overcast | 38.1% (40/105) | 32.7% (34/104) |
| Rain | 11.9% (8/67) | 13.0% (9/69) |

Combined Shade occupancy: **51.7% overall**, **12.5% on rainy days**.
The requested ~60% ceiling is interpreted overall; hot-day conditional occupancy
remains higher. This is an empirical frequency, not a guaranteed bound for every
small future sample or a weather mix different from the defaults.
Occupancy uses the existing `current_zone` at 14:00 in `targets.csv`.
A scenario test also checks the corresponding observed GPS position for a rainy Den nap.

## Other checks and limitations

All 1,000 new days pass event/movement invariant validation. Ordinary statistics
retain their original definitions and thresholds; this is not a claim that all
scientific calibration targets pass. The seed 6101 report has 40PASS/11WARN/0FAIL;
seed 6102 has 37PASS/13WARN/1FAIL. The latter averages 7.456 zone entries/day, below
the 7.5 guardrail. Events/day are 18.478 and 18.586, below the 19 reference.
Waterhole-day fractions are 0.644/0.638. The heat-versus-first-Shade-entry link
weakens when Shade is optional; both runs warn on that old metric. Evening
END_OF_DAY class balance and several existing movement/road checks also warn.
All warning/failure names, observed values, original thresholds, behaviour hours
and occupancy at every usable report time are archived in
[phase8_midday_results.json](phase8_midday_results.json).
Baseline 200 and candidate 500 aggregate statistics have different sample sizes;
only the first 200-day occupancy comparison is explicitly matched.

## Compatibility and reproduction

Package version is 6.1.0; public schema remains `lionsim-v6`. Version and config
checks prevent mixing old and new generation/resume. Existing 6.0 SQLite files
can still be read and verified with the same schema. The tag, release plans and
three existing databases are unchanged; they still have the old midday behaviour.
A new separately versioned generation plan is required before rebuilding datasets.
No training/validation/test database contents were inspected for this change.

```sh
python -m lionsim.run --stats-only --stats-days 500 --seed 6101 --workers 4 --no-images --chunk-size 200 --out outputs/phase8_after_6101
# Resume the printed run directory twice (200 then 100 remaining days):
python -m lionsim.run --resume RUN_DIRECTORY --workers 4 --chunk-size 200
# Repeat the same three-invocation pattern with seed 6102 and a separate output root.
python -m pytest -q
```

Final regression: **322 tests passed in123.52s**. The old heat-timing regression
is now isolated with a fixed Shade destination; its correlation threshold is
unchanged. Illustrative trip fixtures were updated to current-version IDs while
retaining every geometry threshold. Neither change alters simulator measurements.
