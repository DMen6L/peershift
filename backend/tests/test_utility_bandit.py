"""Action utility, observed-only learning and transport/reference invariants."""
from dataclasses import asdict
import json
import random

import pytest

torch = pytest.importorskip('torch')
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from peershift.adaptive import AdaptiveSettings
from peershift.adaptive_bandit import BanditController
from peershift.learning import make_model, snapshot
from peershift.training import TrainingConfig, run_training
from peershift.utility import UtilityProbe
from test_adaptive_learning import cfg, data, parse


@pytest.mark.parametrize('change', [dict(bandit_alpha=-1), dict(bandit_epsilon=0),
    dict(bandit_epsilon=float('nan')), dict(bandit_ridge=0), dict(utility_probe_interval=True),
    dict(utility_probe_interval=-1), dict(policy='closest', num_collaborators=2, utility_probe_interval=1)])
def test_invalid_bandit_probe_configuration(change):
    with pytest.raises(ValueError):
        cfg(**change)


def test_bandit_updates_only_chosen_arm_with_actual_reward_and_logs_probabilities():
    controller = BanditController(AdaptiveSettings(history_window=2, loss_window=4, warmup_rounds=4), 0, 3, 1)
    for t in range(4):
        row = controller.begin_round(t)
        assert row['bandit_action'] is None and row['branch_probability'] == 1
        controller.observe_round(t, 1, 1., before_loss=1.)
    row = controller.begin_round(4)
    action = row['bandit_action'];x = np.array(row['bandit_features'])
    p = row['bandit_outside_probability']
    assert p in (.05, .9500000000000001)
    assert row['branch_probability'] == (p if action else 1-p)
    assert row['selected_peer_probability'] == row['branch_probability']
    row['bandit_features'][0] = 999  # returned decisions cannot mutate pending context
    observed = controller.observe_round(4, 2 if action else 1, .5, before_loss=1.)
    assert observed['bandit_reward'] == .5 and observed['bandit_features'][0] == 1.
    np.testing.assert_allclose(controller.a[action], np.eye(6)+np.outer(x,x))
    np.testing.assert_allclose(controller.b[action], .5*x)
    np.testing.assert_array_equal(controller.b[1-action], np.zeros(6))
    assert controller.updates[action] == 1 and controller.updates[1-action] == 0


def test_probe_compares_alternative_merges_and_preserves_all_rng_and_sources():
    config = cfg(utility_probe_interval=1, adaptive_warmup_rounds=0)
    loader = DataLoader(TensorDataset(torch.zeros(4,1,28,28), torch.zeros(4,dtype=torch.long)),
                        batch_size=2, generator=torch.Generator().manual_seed(99))
    own = {k:torch.zeros_like(v) for k,v in snapshot(make_model(config.hidden_size)).items()}
    states = [{k:v.clone() for k,v in own.items()} for _ in range(3)]
    states[1]['3.bias'][0] = 6.;states[2]['3.bias'][1] = 6.
    original = [{k:v.clone() for k,v in s.items()} for s in states]
    py = random.getstate();npstate = np.random.get_state();ts = torch.get_rng_state();ls = loader.generator.get_state()
    probe = UtilityProbe(config, 0, loader)
    result = probe.measure(0, states, [0.,2.,1.])
    assert result['inside_peer'] == 1 and result['outside_peer'] == 2
    assert result['outside_benefit'] < 0 and result['extra_validation_evaluations'] == 2
    assert random.getstate() == py and torch.equal(torch.get_rng_state(), ts)
    now = np.random.get_state();assert now[0] == npstate[0] and np.array_equal(now[1],npstate[1]) and now[2:] == npstate[2:]
    assert torch.equal(loader.generator.get_state(), ls)
    assert all(torch.equal(v, states[i][k]) for i,s in enumerate(original) for k,v in s.items())


@pytest.mark.parametrize('policy', ['top_k','adaptive','adaptive_v2','adaptive_bandit'])
def test_probes_do_not_change_live_models_optimizers_batches_or_controller(tmp_path, monkeypatch, policy):
    import peershift.training as training
    captured=[];original=training.make_client
    def capture(*args):
        c=original(*args);captured.append(c);return c
    monkeypatch.setattr(training,'make_client',capture)
    rng=[]
    for name,interval in [('off',0),('on',2)]:
        run_training(cfg(policy=policy, utility_probe_interval=interval),tmp_path/name,datasets=(data(123),data(456)))
        rng.append(torch.get_rng_state())
    for name in ('selections','evaluations','aggregation') + (('controller',) if policy!='top_k' else ()):
        assert parse(tmp_path/f'off/{name}.jsonl') == parse(tmp_path/f'on/{name}.jsonl')
    assert torch.equal(*rng)
    for a,b in zip(captured[:3], captured[3:]):
        assert all(torch.equal(v,b.model.state_dict()[k]) for k,v in a.model.state_dict().items())
        assert a.optimizer.state_dict() == b.optimizer.state_dict()
        assert all(torch.equal(x,y) for x,y in zip(next(a.batches),next(b.batches)))
    assert len(parse(tmp_path/'on/utility.jsonl')) == 12
    assert json.loads((tmp_path/'on/summary.json').read_text())['utility_probe_validation_evaluations'] == 24


def test_bandit_ignores_test_data_and_full_pool_matches_top_k(tmp_path):
    for name,test in [('a',data(456)),('b',data(789))]:
        run_training(cfg(policy='adaptive_bandit'), tmp_path/name, datasets=(data(123),test))
    for name in ('selections','controller','aggregation'):
        assert parse(tmp_path/f'a/{name}.jsonl') == parse(tmp_path/f'b/{name}.jsonl')
    for policy in ('top_k','adaptive_bandit'):
        run_training(cfg(policy=policy,k=2,utility_probe_interval=2),tmp_path/policy,datasets=(data(123),data(456)))
    assert parse(tmp_path/'top_k/evaluations.jsonl') == parse(tmp_path/'adaptive_bandit/evaluations.jsonl')
    a=parse(tmp_path/'adaptive_bandit/controller.jsonl')
    assert all(v['bandit_action'] is None and v['bandit_reward'] is None for v in a)
    assert all(v['status']=='outside_pool_empty' and v['extra_validation_evaluations']==0 for v in parse(tmp_path/'adaptive_bandit/utility.jsonl'))


@pytest.mark.mpi
@pytest.mark.parametrize('partition', ['iid','label_skew'])
def test_bandit_probe_mpi_serial_and_repeat_parity(tmp_path, monkeypatch, partition):
    pytest.importorskip('mpi4py')
    from test_mpi_transport import launch
    import peershift.training as training
    config=cfg(policy='adaptive_bandit',partition=partition,labels_per_client=4,
               utility_probe_interval=2,similarity_metric='sum_tensor_l2',aggregation_rule='uniform_self_and_peers')
    captured=[];original=training.make_client
    def capture(*args):
        c=original(*args);captured.append(c);return c
    monkeypatch.setattr(training,'make_client',capture)
    run_training(config,tmp_path/'serial',datasets=(data(123),data(456)))
    path=tmp_path/'config.toml';path.write_text(''.join(f'{k}={json.dumps(v)}\n' for k,v in asdict(config).items()))
    script='''
import sys,torch
from torch.utils.data import TensorDataset
from peershift.mpi_training import run_mpi_training
def data(seed):return TensorDataset(torch.rand(100,1,28,28,generator=torch.Generator().manual_seed(seed)),torch.arange(100)%10)
run_mpi_training(sys.argv[1],sys.argv[2],datasets=(data(123),data(456)))
'''
    for name in ('mpi','repeat'):
        result=launch(script,path,tmp_path/name,ranks=3,timeout=60)
        assert result.returncode==0,result.stderr
        for log in ('controller','selections','evaluations','aggregation'):
            assert parse(tmp_path/f'{name}/{log}.jsonl') == parse(tmp_path/f'serial/{log}.jsonl')
        strip=lambda rows:[{k:v for k,v in r.items() if k!='runtime_seconds'} for r in rows]
        assert strip(parse(tmp_path/f'{name}/utility.jsonl')) == strip(parse(tmp_path/'serial/utility.jsonl'))
        summary=json.loads((tmp_path/name/'summary.json').read_text())
        assert summary['utility_probe_validation_evaluations']==24 and summary['utility_probe_extra_model_messages']==0
        assert summary['local_steps']==72 and summary['selected_model_contributions']==36
        assert summary['discovery_sent_model_messages']==72
    for rank,c in enumerate(captured):
        saved=torch.load(tmp_path/f'mpi/rank-{rank}/final_model.pt',weights_only=True)
        assert all(torch.equal(v,saved[k]) for k,v in c.model.state_dict().items())


def test_bandit_outside_step_then_cooldown_has_no_forced_round_updates():
    settings=AdaptiveSettings(history_window=2,loss_window=4,warmup_rounds=4,cooldown_rounds=2)
    controller=BanditController(settings,0,6,2)
    controller.rng.random=lambda:0.
    for t in range(4):
        controller.begin_round(t)
        controller.observe_round(t,1,1.,before_loss=1.)
    decision=controller.begin_round(4)
    assert decision['bandit_action']==1
    assert decision['branch_probability']==pytest.approx(.05)
    assert decision['selected_peer_probability']==pytest.approx(.05/3)
    observed=controller.observe_round(4,5,5.,before_loss=1.)
    assert observed['bandit_reward']==-1. and controller.updates==[0,1]
    assert observed['next_state']=='cooldown'
    for t,state in [(5,'cooldown'),(6,'cooldown'),(7,'normal'),(8,'normal')]:
        row=controller.begin_round(t)
        assert row['state_for_selection']==state and row['bandit_action'] is None
        assert row['branch_probability']==1. and row['selected_peer_probability']==.5
        result=controller.observe_round(t,1,1.,before_loss=1.)
        assert result['bandit_reward'] is None and controller.updates==[0,1]
    assert controller.begin_round(9)['bandit_action']==1


def test_probe_restores_rng_when_validation_fails(monkeypatch):
    import peershift.utility as utility
    loader=DataLoader(TensorDataset(torch.zeros(4,1,28,28),torch.zeros(4,dtype=torch.long)),
        batch_size=2,generator=torch.Generator().manual_seed(19))
    probe=UtilityProbe(cfg(utility_probe_interval=1,adaptive_warmup_rounds=0),0,loader)
    states=[snapshot(make_model(4)) for _ in range(3)]
    py=random.getstate();ns=np.random.get_state();ts=torch.get_rng_state();ls=loader.generator.get_state()
    def fail(*args):
        random.random();np.random.random();torch.rand(1);iter(loader)
        raise RuntimeError('controlled validation failure')
    monkeypatch.setattr(utility,'evaluate',fail)
    with pytest.raises(RuntimeError,match='controlled validation failure'):probe.measure(0,states,[0.,2.,1.])
    assert random.getstate()==py and torch.equal(torch.get_rng_state(),ts) and torch.equal(loader.generator.get_state(),ls)
    now=np.random.get_state();assert now[0]==ns[0] and np.array_equal(now[1],ns[1]) and now[2:]==ns[2:]
