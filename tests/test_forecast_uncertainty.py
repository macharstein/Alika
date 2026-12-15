import pandas as pd
import pytest

from tools.compare_forecasts import BOOTSTRAP, bootstrap_accuracy


def test_bootstrap_retains_perfectly_correlated_forecasts_within_days():
    rows = pd.DataFrame({'day_id': [9] * 7 + [2] * 7, 'correct': [True] * 7 + [False] * 7})
    selection = {'overall': rows.day_id.notna(), 'all_correct': rows.correct}
    scores = bootstrap_accuracy(rows, selection)
    assert scores == bootstrap_accuracy(rows.iloc[::-1], selection)
    assert scores['overall']['accuracy'] == .5
    assert scores['overall']['accuracy_ci'] == [0, 1]
    assert scores['overall']['accuracy_bootstrap_sd'] == pytest.approx((.125)**.5, abs=.015)
    assert scores['overall']['bootstrap_samples'] == BOOTSTRAP['samples']
    assert scores['all_correct']['accuracy_ci'] == [1, 1]
    assert 0 < scores['all_correct']['bootstrap_samples'] < BOOTSTRAP['samples']
