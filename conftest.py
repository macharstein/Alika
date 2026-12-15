"""Public SQLite schema used by the standalone forecast tests."""

import pytest


@pytest.fixture
def forecast_schema():
    return """
        CREATE TABLE images(id INTEGER PRIMARY KEY, day_index INTEGER, date TEXT,
                            time_of_day TEXT, report_index INTEGER, image BLOB);
        CREATE TABLE logs(id INTEGER PRIMARY KEY, day_index INTEGER, date TEXT,
                          time_of_day TEXT, event_name TEXT, zone TEXT, weather TEXT);
    """
