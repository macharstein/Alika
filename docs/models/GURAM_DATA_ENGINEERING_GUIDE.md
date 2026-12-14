# Data engineering guide: SQLite to a training DataFrame

This guide turns the repository's split SQLite databases into one supervised
example per report for a concrete task: predict the next zone-entry event from
information available at report time. Run the Python examples from the
repository root.

The examples use the original `data/` release. The current comparison uses
the `data_2/` release and scores each model on the confirmed zone at the next
report. [Master model report](MODEL_REPORT.md)

## 1. Know what is in the database

The database has two tables:

- `images`: one PNG BLOB per report, with `id`, `day_index`, date/time, and
  `report_index`.
- `logs`: public event rows, with `day_index`, date/time, event name, zone, and
  weather.

The databases are already split by day into `data/train/lion_train.db`,
`data/val/lion_val.db`, and `data/test/lion_test.db`. The split plan records
their sizes and provenance in `data/split_plan.json`. There are eight images
per day, but only report indices 1–7 have a next-event target; report 8 is the closing
05:00 boundary and must not become a supervised example. The current files
therefore yield 12,775 train rows, 7,665 validation rows, and 5,110 test rows.

The image bytes are not tabular features. Keep them out of the DataFrame unless
the model is explicitly a vision model. The tables also do not contain a
precomputed feature matrix: features and the future label must be engineered
from the logs.

## 2. Inspect a database read-only

Use the SQLite schema and a few rows to confirm that the file is the expected
release before building a dataset:

```python
from contextlib import closing
from pathlib import Path
import sqlite3
import pandas as pd

db_path = Path("data/train/lion_train.db")
uri = db_path.resolve().as_uri() + "?mode=ro"

with closing(sqlite3.connect(uri, uri=True)) as con:
    tables = pd.read_sql_query(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name", con
    )
    print(tables)
    print(pd.read_sql_query("PRAGMA table_info(logs)", con))
    print(pd.read_sql_query(
        "SELECT day_index, date, time_of_day, event_name, zone, weather "
        "FROM logs ORDER BY id LIMIT 5",
        con,
    ))
```

Read-only connections prevent an analysis notebook from accidentally changing
the source database.

## 3. Load metadata and event history, not every image BLOB

Read image identifiers and timestamps separately from event rows. This keeps
Pandas memory use small and lets the same report rows be paired with image
bytes later if needed.

```python
from contextlib import closing
from pathlib import Path
import sqlite3
import pandas as pd

def load_split(db_path):
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as con:
        images = pd.read_sql_query(
            """
            SELECT id AS image_id, day_index, date, time_of_day, report_index
            FROM images
            WHERE report_index BETWEEN 1 AND 7
            ORDER BY day_index, report_index
            """,
            con,
        )
        logs = pd.read_sql_query(
            """
            SELECT id, day_index, date, time_of_day, event_name, zone, weather
            FROM logs
            ORDER BY day_index, date, time_of_day, id
            """,
            con,
        )

    for frame in (images, logs):
        frame["timestamp"] = pd.to_datetime(
            frame["date"] + " " + frame["time_of_day"], errors="raise"
        )
    return images, logs
```

The day index is local to each database. Never merge the three splits and then
randomly split rows: that can put reports from the same simulated day in both
training and evaluation sets.

## 4. Build causal features and the future target

For each report, include only events at or before its timestamp in the input.
The label is the first zone-entry event strictly after that time, in the same
simulated day; if there is no later entry, use `END_OF_DAY`. The simulator's
public zone-entry vocabulary is defined in
[events.py](../../lionsim/events.py).

```python
from lionsim.events import ZONE_TOKENS

ZONE_ENTRY_EVENTS = set(ZONE_TOKENS.values())

def make_training_frame(images, logs):
    events_by_day = {
        int(day_index): day_logs.sort_values("timestamp")
        for day_index, day_logs in logs.groupby("day_index", sort=False)
    }
    rows = []

    for report in images.itertuples(index=False):
        day_logs = events_by_day.get(int(report.day_index))
        if day_logs is None:
            raise ValueError(f"No event logs for day {report.day_index}")

        history = day_logs.loc[day_logs["timestamp"] <= report.timestamp]
        if history.empty:
            raise ValueError(
                f"No public event history at report {report.image_id}"
            )
        future_entries = day_logs.loc[
            (day_logs["timestamp"] > report.timestamp)
            & day_logs["event_name"].isin(ZONE_ENTRY_EVENTS)
        ]
        last = history.iloc[-1]
        target = (
            future_entries.iloc[0]["event_name"]
            if not future_entries.empty
            else "END_OF_DAY"
        )

        rows.append({
            "image_id": int(report.image_id),       # join key, not a feature
            "day_index": int(report.day_index),     # split/group key, not a feature
            "report_index": int(report.report_index),
            "report_hour": int(report.timestamp.hour),
            "weather": last["weather"],
            "last_event": last["event_name"],
            "last_event_zone": last["zone"],
            "drinks_so_far": int(history["event_name"].eq("DRINK").sum()),
            "chase_attempts_so_far": int(
                history["event_name"].eq("CHASE_START").sum()
            ),
            "catches_so_far": int(history["event_name"].eq("CATCH").sum()),
            "next_zone_target": target,             # label, never an input
        })

    return pd.DataFrame.from_records(rows)
```

This is a deliberately small example feature set, not the only valid modeling
design. It uses observed history and does not include future events, hidden
simulator state, or an image ID as a predictive feature. Zone-entry events are
taken from the shared vocabulary (including `ENTER_HUNT`); ordinary events
such as `DRINK` and `CHASE_START` are not target classes.

## 5. Create and validate each split independently

```python
split_paths = {
    "train": "data/train/lion_train.db",
    "validation": "data/val/lion_val.db",
    "test": "data/test/lion_test.db",
}
expected_days = {"train": 1825, "validation": 1095, "test": 730}
frames = {}

for split, db_path in split_paths.items():
    images, logs = load_split(db_path)
    frame = make_training_frame(images, logs)
    expected_rows = expected_days[split] * 7
    if len(frame) != expected_rows:
        raise ValueError(
            f"{split}: expected {expected_rows} report rows, got {len(frame)}"
        )
    if frame["next_zone_target"].isna().any():
        raise ValueError(f"{split}: missing labels")
    if not frame["report_index"].between(1, 7).all():
        raise ValueError(f"{split}: report 8 must not be used for training")
    frames[split] = frame

train_df = frames["train"]
validation_df = frames["validation"]
test_df = frames["test"]
print({name: frame.shape for name, frame in frames.items()})
print(train_df["next_zone_target"].value_counts())
```

Keep the day and image IDs for auditing and joins, but exclude them from model
inputs. For this example, model inputs could start with
`report_index`, `report_hour`, `weather`, `last_event`, `last_event_zone`,
`drinks_so_far`, `chase_attempts_so_far`, and `catches_so_far`; the target is
`next_zone_target`. Encode categorical columns using a preprocessing pipeline
fit on `train_df` only, then apply that fitted pipeline to validation and test.
Choose model metrics and class handling before opening the test results.

## 6. Save a reusable tabular dataset

CSV works with the dependencies already listed in [requirements.txt](../../requirements.txt):

```python
from pathlib import Path

output_dir = Path("Guram_baseline/processed")
output_dir.mkdir(parents=True, exist_ok=True)
for split, frame in frames.items():
    frame.to_csv(output_dir / f"{split}.csv", index=False)
```

If `pyarrow` is installed, Parquet preserves column types more efficiently:
replace `to_csv(...)` with `to_parquet(output_dir / f"{split}.parquet",
index=False)`.

## 7. If the model also needs the report image

Keep image bytes out of the feature DataFrame; use its `image_id` as a lookup
key and load each PNG only when the training example is requested. The
repository provides a read-only, lazy reader in
[db_reader.py](../../lionsim/db_reader.py):

```python
from lionsim.db_reader import get_image

png_bytes = get_image("data/train/lion_train.db", int(train_df.iloc[0]["image_id"]))
```

Decode the PNG in the vision data pipeline and pair it with that row's
`next_zone_target`. Continue to use the existing train/validation/test database
boundaries, and exclude report 8: it has no next-zone label.
