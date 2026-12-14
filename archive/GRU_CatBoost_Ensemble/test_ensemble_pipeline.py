"""Verify score alignment, day-level fitting, checkpoint loading, and causality."""

from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import pytest
import torch

from archive.GRU_CatBoost_Ensemble import helpers
from archive.tools.forecast_data import ZONES


@pytest.fixture(scope='module')
def base():
    return helpers.load_base_models()


@pytest.fixture(scope='module', autouse=True)
def limit_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def score_frames():
    random = np.random.default_rng(7)
    rows = []
    for day in range(1, 7):
        times = pd.date_range(f'2030-01-0{day} 08:00', periods=7, freq='3h')
        for index, timestamp in enumerate(times):
            current = ZONES[(day + index) % len(ZONES)]
            target = current if index % 2 == 0 else ZONES[(day + index + 1) % len(ZONES)]
            rows.append(dict(day_id=day, checkpoint=timestamp, target_time=timestamp + pd.Timedelta(hours=3),
                             current_zone=current, target_zone=target))
    neural, trees = pd.DataFrame(rows), pd.DataFrame(rows)
    neural[helpers.GRU_SCORES] = random.dirichlet(np.ones(len(ZONES)), len(rows))
    trees[helpers.CATBOOST_SCORES] = random.dirichlet(np.ones(len(ZONES)), len(rows))
    return neural, trees


def test_score_alignment_and_day_folds(score_frames):
    neural, trees = score_frames
    rows = helpers.pair_scores(neural, trees.iloc[::-1])
    pd.testing.assert_frame_equal(rows[helpers.FIELDS], neural[helpers.FIELDS])
    np.testing.assert_allclose(rows[helpers.CATBOOST_SCORES], trees[helpers.CATBOOST_SCORES])
    folds = helpers.day_folds(rows['day_id'], folds=3)
    np.testing.assert_array_equal(np.sum(folds, axis=0), np.ones(len(rows)))
    for fold in folds:
        assert not set(rows.loc[fold, 'day_id']) & set(rows.loc[~fold, 'day_id'])
    with pytest.raises(ValueError, match='same reports'):
        helpers.pair_scores(neural, trees.iloc[1:])
    with pytest.raises(pd.errors.MergeError):
        helpers.pair_scores(neural, pd.concat([trees, trees.iloc[:1]]))
    changed = trees.copy()
    changed.loc[0, 'target_zone'] = 'Waterhole'
    with pytest.raises(ValueError, match='target_zone'):
        helpers.pair_scores(neural, changed)
    malformed = trees.copy()
    malformed.loc[0, helpers.CATBOOST_SCORES[0]] = np.nan
    with pytest.raises(ValueError, match='normalized'):
        helpers.pair_scores(neural, malformed)


def test_fit_both_heads_and_reload(score_frames, base, tmp_path):
    scores = helpers.pair_scores(*score_frames)
    head, candidates, oof = helpers.fit_pipeline(scores, folds=3, l2_values=(0.01,))
    assert set(candidates['head']) == set(helpers.HEAD_KINDS)
    assert head.kind == candidates.iloc[0]['head']
    assert all(len(rows) == len(scores) for rows in oof.values())
    assert all(np.isfinite(rows['loss']).all() for rows in oof.values())
    checkpoint = tmp_path / 'ensemble.pt'
    helpers.save_checkpoint(checkpoint, head, candidates, oof, base, folds=3)
    loaded, state = helpers.load_checkpoint(checkpoint, base)
    assert state['base_hashes'] == base.hashes
    assert state['validation'][head.kind]['overall']['forecasts'] == len(scores)

    original = helpers.evaluate_pipeline(head, scores)
    evaluation = helpers.evaluate_pipeline(loaded, scores)
    assert set(evaluation) == {'catboost', 'gru', 'average', 'specialist', 'ensemble'}
    for key in original:
        pd.testing.assert_frame_equal(original[key], evaluation[key])
    with pytest.raises(ValueError, match='checkpoint hashes'):
        helpers.load_checkpoint(checkpoint, replace(base, hashes={}))

    values, current = helpers.encode_scores(scores[helpers.GRU_SCORES], scores[helpers.CATBOOST_SCORES],
                                            scores['current_zone'])
    assert values.shape == (len(scores), 26)
    for kind in helpers.HEAD_KINDS:
        candidate = helpers.LinearEnsemble(kind)
        probabilities = candidate(values, current).exp()
        torch.testing.assert_close(probabilities.sum(dim=1), torch.ones(len(values), dtype=values.dtype))
        if kind == 'structured':
            stay = probabilities[torch.arange(len(values)), current]
            torch.testing.assert_close(stay, torch.full_like(stay, 0.5))


def test_future_updates_do_not_change_forecast(base):
    times = pd.date_range('2030-01-01 08:00', periods=3, freq='3h')
    images = []
    for width in (30, 40, 50):
        image = Image.new('RGB', (101, 101))
        ImageDraw.Draw(image).line([(20, 20), (width, 20)], fill='white')
        stream = BytesIO()
        image.save(stream, format='PNG')
        images.append(stream.getvalue())
    reports = pd.DataFrame(dict(day_id=1, time=times, report_index=[1, 2, 3], png=images,
                                gps_x_km=[3., 4., 5.], gps_y_km=8.))
    logs = pd.DataFrame(dict(id=[1, 2, 3], day_id=1, time=times,
                             logs=[dict(event_name='ENTER_DEN', zone='Den', weather='clear')] * 3))
    head = helpers.LinearEnsemble('structured')
    with torch.no_grad():
        head.linear.weight.fill_(0.1)
    before = helpers.predict_pipeline(head, base, reports, logs, times[1])
    reports.loc[2, 'png'] = b'future image may be unavailable'
    reports.loc[2, 'gps_x_km'] = 999
    logs.at[2, 'logs'] = dict(event_name='ENTER_ROAD', zone='Road', weather='rain')
    after = helpers.predict_pipeline(head, base, reports, logs, times[1])
    assert before == after
    assert sum(after[1].values()) == pytest.approx(1)
