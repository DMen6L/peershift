"""Synthetic controller tests require no neural-network or MPI dependencies."""
from dataclasses import replace
import math

import pytest

from peershift.adaptive import AdaptiveController, AdaptiveSettings


def traces(settings=AdaptiveSettings(), *, peers=None,losses=None,rounds=40,n=4,k=1):
    controller=AdaptiveController(settings,0,n,k)
    records=[]
    for t in range(rounds):
        controller.begin_round(t)
        records.append(controller.observe_round(t,peers(t) if peers else 1,losses(t) if losses else 1.))
    return controller,records


def test_default_boundaries_patience_and_freshness():
    controller,records=traces()
    states=[row['state_for_selection'] for row in records]
    assert states[:12]==['normal']*12
    assert states[12:15]==['exploring']*3
    assert states[15:20]==['cooldown']*5
    assert states[20:27]==['normal']*7
    assert states[27:30]==['exploring']*3
    assert [records[t]['warning_streak'] for t in (10,11,12)]==[1,2,3]
    assert records[12]['history_count']==10 and records[12]['loss_count']==6
    assert records[15]['history_count']==records[15]['loss_count']==0
    assert records[20]['fresh_observations']==5 and not records[20]['ready']
    assert records[14]['next_state']=='cooldown' and records[19]['next_state']=='normal'
    assert records[12]['transitions'][0]['effective_round']==12
    assert records[14]['transitions'][0]['effective_round']==15


@pytest.mark.parametrize('kind',['improving','diverse'])
def test_either_signal_alone_does_not_trigger(kind):
    _,records=traces(peers=(lambda t:1+t%3) if kind=='diverse' else None,
                     losses=(lambda t:.8**t) if kind=='improving' else None)
    assert all(row['state_for_selection']=='normal' for row in records)
    assert any(row['ready'] for row in records)


def test_window_normalization_handles_large_network_and_short_history():
    cfg=replace(AdaptiveSettings(),history_window=4,loss_window=4,warmup_rounds=4)
    _,records=traces(cfg,peers=lambda t:1+t%4,n=100)
    assert all(row['controller_entropy']==pytest.approx(1.) for row in records if row['ready'])
    assert all(row['state_for_selection']=='normal' for row in records)


@pytest.mark.parametrize('n,k',[(2,1),(4,3)])
def test_unavailable_outside_pool_suppresses_intervention(n,k):
    _,records=traces(n=n,k=k)
    assert all(row['reason']=='outside_top_k_pool_empty' for row in records)
    assert all(not row['exploration_available'] and row['warning_streak']==0 for row in records)
    assert all(row['state_for_selection']=='normal' for row in records)


@pytest.mark.parametrize('losses',[lambda t:1.+t*.1,lambda t:0.,lambda t:1.+(.001 if t%2 else -.001)])
def test_worsening_zero_loss_and_small_noise_mean_no_sufficient_improvement(losses):
    _,records=traces(losses=losses)
    assert records[12]['state_for_selection']=='exploring'
    assert records[12]['no_sufficient_improvement']


def test_patience_resets_after_validation_improvement():
    cfg=replace(AdaptiveSettings(),history_window=4,loss_window=4,warmup_rounds=4,patience=3)
    c=AdaptiveController(cfg,0,4,1)
    records=[]
    for t,loss in enumerate([1.]*5+[.1]*8):
        c.begin_round(t)
        records.append(c.observe_round(t,1,loss))
    assert records[5]['warning_streak']==2
    assert records[6]['warning_streak']==0
    assert records[6]['state_for_selection']=='normal'


@pytest.mark.parametrize('loss',[True,float('nan'),float('inf'),-float('inf')])
def test_invalid_observation_does_not_advance_or_poison_history(loss):
    c=AdaptiveController(AdaptiveSettings(),0,3,1)
    c.begin_round(0)
    with pytest.raises(ValueError,match='finite'):c.observe_round(0,1,loss)
    assert len(c.losses)==len(c.peers)==0 and c.next_round==0
    c.observe_round(0,1,1.)
    assert c.next_round==1


def test_round_order_peer_validation_and_decision_immutability():
    c=AdaptiveController(AdaptiveSettings(),0,3,1)
    with pytest.raises(ValueError):c.observe_round(0,1,1.)
    with pytest.raises(ValueError):c.begin_round(1)
    d=c.begin_round(0)
    d['state_for_selection']='bad';d['transitions'].append({'bad':True})
    with pytest.raises(ValueError):c.begin_round(0)
    with pytest.raises(ValueError):c.observe_round(0,0,1.)
    row=c.observe_round(0,1,1.)
    assert row['state_for_selection']=='normal' and row['transitions']==[]


@pytest.mark.parametrize('values',[dict(history_window=1),dict(loss_window=3),dict(warmup_rounds=-1),
 dict(patience=True),dict(exploration_rounds=0),dict(cooldown_rounds=0),dict(entropy_threshold=math.nan),
 dict(min_relative_improvement=-.1),dict(exploration_probability=0),dict(exploration_probability=math.inf)])
def test_invalid_settings(values):
    with pytest.raises(ValueError):AdaptiveSettings(**values)
