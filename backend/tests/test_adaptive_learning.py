"""Adaptive decisions depend on local validation, with shared serial/MPI behavior."""
from dataclasses import asdict
import json

import pytest

torch=pytest.importorskip('torch')
from torch.utils.data import TensorDataset
from peershift.training import TrainingConfig,run_training


def data(seed):
    return TensorDataset(torch.rand(100,1,28,28,generator=torch.Generator().manual_seed(seed)),torch.arange(100)%10)


def parse(path):return [json.loads(row) for row in path.read_text().splitlines()]


def cfg(**changes):
    fields=dict(num_clients=3,k=1,rounds=12,local_steps=2,batch_size=2,hidden_size=4,
        train_per_client=7,validation_per_client=4,test_samples=7,history_window=3,policy='adaptive',
        adaptive_history_window=4,adaptive_loss_window=4,adaptive_warmup_rounds=4,adaptive_patience=1,
        adaptive_entropy_threshold=1.,adaptive_min_relative_improvement=1.,
        adaptive_exploration_probability=1.,adaptive_exploration_rounds=2,adaptive_cooldown_rounds=2)
    fields.update(changes)
    return TrainingConfig(**fields)


def test_training_cycles_are_auditable_and_test_data_cannot_change_choices(tmp_path):
    config=cfg()
    train=data(123)
    tests=[data(456),TensorDataset(data(789).tensors[0],torch.zeros(100,dtype=torch.long))]
    for index,test in enumerate(tests):run_training(config,tmp_path/str(index),datasets=(train,test))
    for name in ('controller','selections','aggregation'):
        assert parse(tmp_path/f'0/{name}.jsonl')==parse(tmp_path/f'1/{name}.jsonl')
    assert parse(tmp_path/'0/evaluations.jsonl')!=parse(tmp_path/'1/evaluations.jsonl')
    rows=parse(tmp_path/'0/controller.jsonl')
    first=[row for row in rows if row['client']==0]
    assert [row['state_for_selection'] for row in first]==['normal']*4+['exploring']*2+['cooldown']*2+['normal']*2+['exploring']*2
    assert [row['history_count'] for row in first][6:10]==[0,1,2,3]
    selections=parse(tmp_path/'0/selections.jsonl')
    for row in selections:
        assert row['selection_branch']==('exploration' if row['controller_state']=='exploring' else 'top_k')
    summary=json.loads((tmp_path/'0/summary.json').read_text())
    assert summary['controller_triggers']==6 and summary['outside_pool_selections']==12
    assert summary['logical_model_exchanges']==summary['aggregation_events']==36
    assert summary['local_steps']==72


def test_warmup_matches_top_k_exactly(tmp_path,monkeypatch):
    import peershift.training as training
    clients=[]
    original=training.LearningClient
    def capture(*args,**kwargs):
        result=original(*args,**kwargs);clients.append(result);return result
    monkeypatch.setattr(training,'LearningClient',capture)
    settings=cfg(rounds=3)
    baseline=TrainingConfig(**(asdict(settings)|dict(policy='top_k')))
    for name,config in [('adaptive',settings),('top_k',baseline)]:
        run_training(config,tmp_path/name,datasets=(data(123),data(456)))
    a=parse(tmp_path/'adaptive/selections.jsonl');b=parse(tmp_path/'top_k/selections.jsonl')
    assert [row['selected_peer'] for row in a]==[row['selected_peer'] for row in b]
    assert not (tmp_path/'top_k/controller.jsonl').exists()
    for adaptive,top in zip(clients[:3],clients[3:]):
        assert all(torch.equal(value,top.model.state_dict()[key]) for key,value in adaptive.model.state_dict().items())


@pytest.mark.mpi
@pytest.mark.parametrize('partition,metric,rule,probability',[('iid','flat_l2','fixed_self',1.),('label_skew','sum_tensor_l2','uniform_self_and_peers',1.),('iid','sum_tensor_l2','uniform_self_and_peers',.5)])
def test_adaptive_serial_mpi_state_selection_and_tensor_parity(tmp_path,monkeypatch,partition,metric,rule,probability):
    pytest.importorskip('mpi4py')
    from test_mpi_transport import launch
    import peershift.training as training
    config=cfg(partition=partition,labels_per_client=4,similarity_metric=metric,aggregation_rule=rule,own_weight=.7,adaptive_exploration_probability=probability)
    path=tmp_path/'config.toml'
    path.write_text(''.join(f'{key}={json.dumps(value)}\n' for key,value in asdict(config).items()))
    clients=[]
    original=training.LearningClient
    def capture(*args,**kwargs):
        result=original(*args,**kwargs);clients.append(result);return result
    monkeypatch.setattr(training,'LearningClient',capture)
    run_training(config,tmp_path/'serial',datasets=(data(123),data(456)))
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
    for name in ('controller','selections','evaluations','aggregation'):
        expected=parse(tmp_path/f'serial/{name}.jsonl')
        assert parse(tmp_path/f'mpi/{name}.jsonl')==expected
        assert parse(tmp_path/f'repeat/{name}.jsonl')==expected
    for rank,client in enumerate(clients):
        state=torch.load(tmp_path/f'mpi/rank-{rank}/final_model.pt',weights_only=True)
        for key,value in client.model.state_dict().items():torch.testing.assert_close(state[key],value,rtol=1e-6,atol=1e-6)
    summary=json.loads((tmp_path/'mpi/summary.json').read_text())
    assert summary['controller_triggers']==6
    if probability==1.:
        assert summary['outside_pool_selections']==12
    else:
        import random
        streams=[random.Random(f'{config.seed}:exploration:{client}') for client in range(config.num_clients)]
        expected=[]
        controllers=parse(tmp_path/'mpi/controller.jsonl')
        for row in controllers:
            exploring=row['state_for_selection']=='exploring'
            assert row['effective_exploration_probability']==(probability if exploring else 0.)
            expected.append('exploration' if exploring and streams[row['client']].random()<probability else 'top_k')
        assert set(expected)=={'top_k','exploration'}
        assert [row['selection_branch'] for row in parse(tmp_path/'mpi/selections.jsonl')]==expected
        assert summary['outside_pool_selections']==expected.count('exploration')
        # Public telemetry retains preceding history across controller-only resets.
        choices=parse(tmp_path/'mpi/selections.jsonl')
        diagnostics=parse(tmp_path/'mpi/aggregation.jsonl')
        for row in diagnostics:
            assert row['history_length_before_selection']==min(row['round'],config.history_window)
            prior=[choice['selected_peer'] for choice in choices if choice['client']==row['client'] and max(0,row['round']-config.history_window)<=choice['round']<row['round']]
            assert row['unique_peers_before_selection']==len(set(prior))
    assert summary['local_steps']==72 and summary['selected_model_contributions']==36
    assert summary['discovery_sent_model_messages']==72
    assert summary['selected_payload_retransmission_messages']==0
    assert summary['metadata_collective_calls']==summary['aggregation_events']==36


def test_adaptive_rejects_multiple_collaborators():
    with pytest.raises(ValueError,match='Only closest'):cfg(num_collaborators=2)



def test_unavailable_exploration_pool_preserves_top_k_trajectory(tmp_path,monkeypatch):
    import peershift.training as training
    captured=[]
    original=training.LearningClient
    def capture(*args,**kwargs):
        client=original(*args,**kwargs);captured.append(client);return client
    monkeypatch.setattr(training,'LearningClient',capture)
    settings=cfg(k=2)
    baseline=TrainingConfig(**(asdict(settings)|dict(policy='top_k')))
    datasets=(data(123),data(456))
    for name,config in [('adaptive',settings),('baseline',baseline)]:
        run_training(config,tmp_path/name,datasets=datasets)
    assert parse(tmp_path/'adaptive/evaluations.jsonl')==parse(tmp_path/'baseline/evaluations.jsonl')
    adaptive=parse(tmp_path/'adaptive/selections.jsonl')
    top=parse(tmp_path/'baseline/selections.jsonl')
    assert [row['selected_peer'] for row in adaptive]==[row['selected_peer'] for row in top]
    for a,b in zip(captured[:3],captured[3:]):
        assert all(torch.equal(value,b.model.state_dict()[key]) for key,value in a.model.state_dict().items())
    controllers=parse(tmp_path/'adaptive/controller.jsonl')
    assert all(row['state_for_selection']=='normal' and row['reason']=='outside_top_k_pool_empty' and row['warning_streak']==0 for row in controllers)
    summary=json.loads((tmp_path/'adaptive/summary.json').read_text())
    assert summary['controller_triggers']==summary['outside_pool_selections']==0
    assert summary['controller_rounds_by_state']==dict(normal=36,exploring=0,cooldown=0)
    assert not (tmp_path/'baseline/controller.jsonl').exists()
