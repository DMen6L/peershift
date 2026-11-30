from dataclasses import replace
import math

import pytest

from peershift.adaptive import AdaptiveSettings, AdaptiveController, controller_summary
from peershift.adaptive_v2 import AdaptiveV2Settings, AdaptiveV2Controller


def trace(settings=AdaptiveSettings(), bounds=AdaptiveV2Settings(), *, n=4, k=1, rounds=40, loss=lambda t: 1.):
    controller = AdaptiveV2Controller(settings, 0, n, k, bounds)
    rows = []
    for t in range(rounds):
        decision = controller.begin_round(t)
        row = controller.observe_round(t, 1, loss(t))
        row['selection_branch'] = 'top_k'
        rows.append(row)
    return controller, rows


def test_strong_warning_chooses_upper_bounds_exact_duration_and_freshness():
    _, rows = trace()
    assert [r['state_for_selection'] for r in rows[:12]] == ['normal']*12
    assert [r['state_for_selection'] for r in rows[12:17]] == ['exploring']*5
    assert [r['state_for_selection'] for r in rows[17:22]] == ['cooldown']*5
    assert rows[12]['episode']['trigger_margin_score'] == 1
    assert rows[12]['effective_exploration_probability'] == .75
    assert rows[17]['history_count'] == 0
    assert rows[29]['state_for_selection'] == 'exploring'
    summary = controller_summary(rows)
    episode = summary['controller_episodes'][0]
    assert episode['planned_rounds'] == episode['observed_exploration_rounds'] == 5
    assert episode['exploration_complete'] and episode['followup_complete']
    assert episode['cooldown_validation_mean'] == 1
    assert episode['outside_pool_selections'] == 0


def test_exact_threshold_and_zero_thresholds_have_safe_minimum_episode():
    cfg = replace(AdaptiveSettings(), entropy_threshold=0, min_relative_improvement=0)
    _, rows = trace(cfg)
    assert rows[12]['episode']['trigger_margin_score'] == 0
    assert rows[12]['episode']['planned_rounds'] == 2
    assert rows[12]['effective_exploration_probability'] == .25
    cfg = replace(cfg, entropy_threshold=1e-6)
    _, rows = trace(cfg)
    assert rows[12]['episode']['entropy_margin'] == pytest.approx(.0001)


def test_frozen_episode_does_not_resize_when_loss_changes_and_decision_copy_is_owned():
    c = AdaptiveV2Controller(AdaptiveSettings(), 0, 4, 1)
    for t in range(12):
        c.begin_round(t); c.observe_round(t, 1, 1.)
    d = c.begin_round(12)
    d['episode']['planned_rounds'] = 100
    c.observe_round(12, 1, .01)
    for t in range(13, 17):
        d = c.begin_round(t)
        assert d['episode']['planned_rounds'] == 5 and d['effective_exploration_probability'] == .75
        c.observe_round(t, 2, .001)
    assert c.state == 'cooldown'


def test_equal_bounds_reproduce_v1_states_and_probability():
    cfg = replace(AdaptiveSettings(), exploration_probability=.4, exploration_rounds=4)
    v1 = AdaptiveController(cfg, 0, 4, 1)
    v2 = AdaptiveV2Controller(cfg, 0, 4, 1, AdaptiveV2Settings(.4, .4, 4, 4))
    for t in range(50):
        a, b = v1.begin_round(t), v2.begin_round(t)
        assert all(a[k] == b[k] for k in a)
        a, b = v1.observe_round(t, 1, 1.), v2.observe_round(t, 1, 1.)
        assert all(a[k] == b[k] for k in a)


def test_unavailable_pool_never_starts_and_truncated_episode_is_not_completed():
    _, rows = trace(n=2)
    assert all(r['state_for_selection'] == 'normal' and r['episode'] is None for r in rows)
    _, rows = trace(rounds=14)
    entry = controller_summary(rows)['controller_episodes'][0]
    assert entry['observed_exploration_rounds'] == 2 and not entry['exploration_complete']
    assert not entry['followup_complete'] and 'exploration_end_round' not in entry


@pytest.mark.parametrize('kwargs', [dict(min_probability=0), dict(max_probability=math.nan),
    dict(min_probability=.8,max_probability=.2), dict(min_rounds=True), dict(min_rounds=0),
    dict(min_rounds=6,max_rounds=2)])
def test_invalid_bounds(kwargs):
    with pytest.raises(ValueError): AdaptiveV2Settings(**kwargs)


def test_intermediate_trigger_margin_uses_half_up_duration_rounding():
    settings=replace(AdaptiveSettings(),min_relative_improvement=0.)
    _,rows=trace(settings,rounds=20)
    episode=rows[12]['episode']
    assert episode['entropy_margin']==1.
    assert episode['progress_margin']==0.
    assert episode['trigger_margin_score']==.5
    assert episode['exploration_probability']==.5
    assert episode['planned_rounds']==4
    assert [row['state_for_selection'] for row in rows[12:16]]==['exploring']*4
    assert rows[16]['state_for_selection']=='cooldown'


@pytest.mark.parametrize('rounds,cooldown_count,status',[
    (17,0,'cooldown_truncated'),(20,3,'cooldown_truncated'),(22,5,'completed')])
def test_episode_summary_distinguishes_followup_boundaries_and_retains_endpoint(rounds,cooldown_count,status):
    _,rows=trace(rounds=rounds,loss=lambda t:1. if t<12 else .5+.01*t)
    episodes=controller_summary(rows)['controller_episodes']
    assert len(episodes)==1
    episode=episodes[0]
    assert episode['baseline_validation_mean']==1.
    assert episode['planned_rounds']==episode['observed_exploration_rounds']==5
    assert episode['exploration_end_round']==16
    assert episode['exploration_end_validation_loss']==pytest.approx(.66)
    assert episode['observed_cooldown_rounds']==cooldown_count
    assert episode['exploration_complete'] is True
    assert episode['followup_complete']==(cooldown_count==5)
    assert episode['status']==status
    if cooldown_count==5:
        assert episode['cooldown_end_round']==21
        assert episode['followup_observations']==5
        assert episode['cooldown_validation_mean']==pytest.approx(.69)
    else:
        assert 'cooldown_end_round' not in episode
        assert 'cooldown_validation_mean' not in episode
