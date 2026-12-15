"""Midday resting has weather-dependent locations, not a report-time quota."""
from collections import Counter
import copy
import json

import numpy as np
import pandas as pd
import pytest

from lionsim.config import load_config
from lionsim.events import TOKENS
from lionsim.reports import build_reports
from lionsim.simulator import _DaySimulation, simulate_day
from lionsim.validate import validate_day
from lionsim.zones import ZoneMap


def fixed_site(site, weather='rain'):
    overrides=[f'weather.probabilities.{name}={int(name==weather)}'
               for name in ('hot','clear','overcast','rain')]
    overrides.extend(f'learnability.behaviour.midday_rest_probabilities.{weather}.{zone}={int(zone==site)}'
                     for zone in ('Shade','Den','Plain'))
    return load_config(overrides=overrides)


def scheduled(config, seed=6110):
    sim=_DaySimulation(config,1,seed,'2026-01-01',np.random.SeedSequence(seed))
    sim.minute=sim.shade_departure
    sim.mode,sim.goal='resting','Plain'
    sim.bars[:]=[.5,.8,.5,.5,.5]
    sim._scheduled_interrupts()
    return sim


@pytest.mark.parametrize('zone',['Shade','Den','Plain'])
def test_choice_commits_once_and_sleeps_in_selected_zone(zone):
    sim=scheduled(fixed_site(zone))
    assert sim.goal==sim.midday_rest_goal==zone and sim.midday_trip_started
    rng_state=copy.deepcopy(sim.rng.bit_generator.state)
    sim._scheduled_interrupts()
    assert sim.goal==zone and sim.rng.bit_generator.state==rng_state
    sim.position=sim.centres[zone].copy(); sim.raw_zone=zone
    sim.arrive()
    assert sim.mode=='midday_sleep' and sim.midday_slept
    assert sim.events[-1]['token']=='FELL_ASLEEP' and sim.events[-1]['zone']==zone
    sim.minute=sim.midday_wake
    sim._transitions()
    assert any(e['token']=='WOKE_UP' and e['zone']==zone for e in sim.events)


def test_temperature_safety_preserved_and_den_is_a_cooling_refuge():
    plain=scheduled(fixed_site('Plain','clear'))
    plain.bars[2]=1
    plain._scheduled_interrupts()
    assert plain.goal==plain.midday_rest_goal=='Shade'
    assert plain.abandoned_reason_this_minute=='temperature'
    den=scheduled(fixed_site('Den','hot'))
    den.bars[2]=1
    den._scheduled_interrupts()
    assert den.goal=='Den'  # Already travelling to a configured cooling zone.


def test_weather_choice_distribution():
    counts={}
    for weather in ('hot','clear','overcast','rain'):
        sim=scheduled(load_config())
        sim.weather=weather
        sim.rng=np.random.default_rng(6120)
        counts[weather]=Counter()
        for _ in range(2000):
            sim.midday_trip_started=False; sim.midday_slept=False
            sim.mode,sim.goal='resting','Plain'
            sim._scheduled_interrupts()
            counts[weather][sim.goal]+=1
        probabilities=sim.behaviour['midday_rest_probabilities'][weather]
        for zone,p in probabilities.items():
            assert abs(counts[weather][zone]/2000-p)<.04
    assert counts['rain']['Den']>counts['rain']['Shade']
    assert counts['hot']['Shade']>counts['clear']['Shade']>counts['overcast']['Shade']>counts['rain']['Shade']


@pytest.mark.parametrize('override',[
 'learnability.behaviour.midday_rest_probabilities.rain.Shade=-0.1',
 'learnability.behaviour.midday_rest_probabilities.clear.Plain=0.5',
 'learnability.behaviour.midday_rest_probabilities.hot.Road=1',
])
def test_invalid_rest_probabilities_rejected(override):
    with pytest.raises(ValueError): load_config(overrides=[override])


def test_real_rainy_day_can_sleep_in_den_with_publicly_visible_path():
    config=fixed_site('Den')
    day=simulate_day(config,seed=6130)
    reports=build_reports(day,config)
    assert reports[2]['report_time'][11:16]=='14:00'
    assert reports[2]['current_zone']=='Den'
    fix=day.gps.iloc[540]
    assert ZoneMap(config).lookup(fix.x_km,fix.y_km)=='Den'
    assert any(e['token']=='FELL_ASLEEP' and e['zone']=='Den' for e in day.events)
    assert validate_day(day,config)['valid']
    assert all(e['token'] in TOKENS for e in day.events)
    assert all('midday_rest_goal' not in r for r in reports)


def test_midday_choice_snapshot_and_resume_are_exact():
    config=fixed_site('Den')
    sim=_DaySimulation(config,1,6140,'2026-01-01',np.random.SeedSequence(6140))
    sim.advance_to(540)
    assert sim.midday_rest_goal=='Den'
    snapshot=sim.snapshot()
    original=sim.run()
    resumed=_DaySimulation.resume(snapshot).run()
    pd.testing.assert_frame_equal(original.gps,resumed.gps)
    assert original.events==resumed.events


def test_old_version_stats_resume_is_rejected(tmp_path):
    from lionsim.run import build_parser,run
    parser=build_parser()
    directory=run(parser.parse_args(['--stats-only','--stats-days','1','--seed','6150','--out',str(tmp_path)]))
    path=directory/'run_manifest.json'
    manifest=json.loads(path.read_text());manifest['versions']['lionsim']='6.0.0'
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):run(parser.parse_args(['--resume',str(directory)]))


def test_historical_sqlite_plan_can_be_read_but_not_generated(monkeypatch):
    from lionsim import sqlite_common as common
    plan=common.read_plan('tests/fixtures/v6/split_plan.json')
    assert plan['package_version']=='6.0.0'
    monkeypatch.setattr(common,'git',lambda *args:'')
    with pytest.raises(ValueError,match='package version'):
        common.guard_source(plan)


def test_plan_specific_calibration_seeds_are_forbidden(tmp_path):
    from lionsim.sqlite_common import read_plan
    plan=read_plan('tests/fixtures/v6/split_plan.json')
    plan['forbidden_seeds'].append(6101)
    plan['splits']['train']['seed']=6101
    path=tmp_path/'plan.json'
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError,match='forbidden'):
        read_plan(path)
