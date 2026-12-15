# Alika data release

LionSim 6.1.0 simulates independent days of movement for one synthetic lion. Daily weather influences its behavior, including the location of midday rest. The model task is to forecast the next confirmed zone in this synthetic environment. The reported scores measure performance on this simulation.

## Public observations

Each day runs from 05:00 to the next 05:00. Eight reports contain cumulative route PNGs. The logs contain event name, zone, weather and timestamps. IDs preserve the original order of simultaneous events. The final report supplies the final target time. The three forecast pipelines consume SQLite only.

| Split | Days | Images | Forecasts |
| --- | ---: | ---: | ---: |
| Training | 1,825 | 14,600 | 12,775 |
| Validation | 1,095 | 8,760 | 7,665 |
| Test | 730 | 5,840 | 5,110 |

## Reconstructing the release

The [split plan](../../data_2/split_plan.json) references a frozen commit that is absent from the distributed Git history. The [reconstruction command](../../tools/rebuild_data.py) uses the recorded source snapshot from `90e8e51`. It checks the complete LionSim source fingerprint, configuration, simulator version and split plan before invoking the existing SQLite builder. The builder writes complete days transactionally and resumes from compatible sidecars.

Run these commands from the repository root with the dependencies in the [setup guide](../../README.md).

```sh
python -m tools.rebuild_data --workers 4
python -m lionsim.verify_db --plan data_2/split_plan.json
python -m tools.verify_release
```

The simulator verifier checks the sidecars, schema, SQLite integrity, event vocabulary, dates, PNGs and test file permissions. The independent release verifier compares ordered rows including the original PNG bytes against the published fingerprints. It works with the standalone submission as well. A complete clean rebuild matched all three splits.

See the archived [simulator development notes](../../archive/docs/lionsim/README.md) and [midday behavior analysis](../../archive/docs/lionsim/MIDDAY_REST.md) for historical assumptions and limitations.
