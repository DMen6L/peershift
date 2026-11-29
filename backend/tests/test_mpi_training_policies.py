"""Existing scalar-peer policies must have identical serial/MPI trajectories."""
from dataclasses import asdict
import json

import pytest

torch=pytest.importorskip('torch')
pytest.importorskip('mpi4py')
from torch.utils.data import TensorDataset
from test_mpi_transport import launch
from test_mpi_training import FIXTURE, parse

pytestmark=pytest.mark.mpi


@pytest.mark.parametrize('policy,metric,rule,probability,k',[
    ('top_k','flat_l2','fixed_self',.1,2),
    ('top_k','sum_tensor_l2','uniform_self_and_peers',.1,2),
    ('random','flat_l2','fixed_self',.1,2),
    ('random','sum_tensor_l2','uniform_self_and_peers',.1,2),
    ('fixed_exploration','flat_l2','fixed_self',.5,2),
    ('fixed_exploration','sum_tensor_l2','uniform_self_and_peers',.5,2),
    ('fixed_exploration','flat_l2','fixed_self',0.,2),
    ('fixed_exploration','flat_l2','fixed_self',1.,2),
    ('fixed_exploration','flat_l2','fixed_self',1.,3),
])
def test_scalar_policies_match_serial_models_logs_rng_and_budgets(tmp_path,monkeypatch,policy,metric,rule,probability,k):
    import peershift.training as training
    cfg=training.TrainingConfig(num_clients=4,rounds=3,local_steps=4,batch_size=2,
        train_per_client=5,validation_per_client=3,test_samples=7,hidden_size=4,
        history_window=2,policy=policy,k=k,similarity_metric=metric,aggregation_rule=rule,
        own_weight=.7,exploration_probability=probability)
    config=tmp_path/'config.toml'
    config.write_text(''.join(f'{key}={json.dumps(value)}\n' for key,value in asdict(cfg).items()))
    clients,score_matrices,rng_states=[],[],{}
    original_client,original_scores,original_select=training.LearningClient,training.similarities,training.select_peer
    def client(*args,**kwargs):
        result=original_client(*args,**kwargs)
        clients.append(result)
        return result
    def scores(*args,**kwargs):
        result=original_scores(*args,**kwargs)
        score_matrices.append(result)
        return result
    def choose(client_id,*args,**kwargs):
        result=original_select(client_id,*args,**kwargs)
        rng_states[client_id]=json.loads(json.dumps([kwargs['rng'].getstate(),kwargs['exploration_rng'].getstate()]))
        return result
    monkeypatch.setattr(training,'LearningClient',client)
    monkeypatch.setattr(training,'similarities',scores)
    monkeypatch.setattr(training,'select_peer',choose)
    make_data=lambda seed:TensorDataset(torch.rand(60,1,28,28,generator=torch.Generator().manual_seed(seed)),torch.arange(60)%10)
    training.run_training(cfg,tmp_path/'serial',datasets=(make_data(123),make_data(456)))
    script=FIXTURE+'''
import sys,json
from pathlib import Path
from mpi4py import MPI
import peershift.mpi_training as training
original=training.select_peer
last=None
def choose(*args,**kwargs):
    global last
    result=original(*args,**kwargs)
    last=[kwargs['rng'].getstate(),kwargs['exploration_rng'].getstate()]
    return result
training.select_peer=choose
training.run_mpi_training(sys.argv[1],sys.argv[2],datasets=datasets)
Path(sys.argv[2],f'rank-{MPI.COMM_WORLD.rank}','selection_rng.json').write_text(json.dumps(last))
'''
    result=launch(script,config,tmp_path/'mpi',ranks=4,timeout=60)
    assert result.returncode==0,result.stderr
    assert training.TrainingConfig.load(tmp_path/'mpi/config.toml')==cfg
    assert json.loads((tmp_path/'mpi/partitions.json').read_text())==json.loads((tmp_path/'serial/partitions.json').read_text())
    for name in ('selections','evaluations','aggregation'):
        assert parse(tmp_path/f'mpi/{name}.jsonl')==parse(tmp_path/f'serial/{name}.jsonl')
    selections=parse(tmp_path/'mpi/selections.jsonl')
    for row in selections:
        peer=row['selected_peer']
        assert peer!=row['client'] and 'selected_peers' not in row
        ranked=sorted((other for other in range(4) if other!=row['client']),
                      key=lambda other:(-score_matrices[row['round']][row['client']][other],other))
        if row['selection_branch']=='top_k': assert peer in ranked[:k]
        elif row['selection_branch']=='exploration': assert peer in ranked[k:]
        else: assert row['selection_branch']=='random'
        if policy=='fixed_exploration' and probability==0:
            assert row['selection_branch']=='top_k' and row['fallback_reason'] is None
        if policy=='fixed_exploration' and probability==1:
            assert row['selection_branch']==('top_k' if k==3 else 'exploration')
            assert row['fallback_reason']==('no_outside_candidates' if k==3 else None)
    for rank,c in enumerate(clients):
        state=torch.load(tmp_path/f'mpi/rank-{rank}/final_model.pt',weights_only=True)
        for name,value in c.model.state_dict().items():
            torch.testing.assert_close(state[name],value,rtol=1e-6,atol=1e-6)
        assert json.loads((tmp_path/f'mpi/rank-{rank}/selection_rng.json').read_text())==rng_states[rank]
    exchanges=parse(tmp_path/'mpi/exchanges.jsonl')
    for row,selection in zip(exchanges,selections):
        assert row['policy']==policy and row['selected_peers']==[selection['selected_peer']]
        assert row['selection_branch']==selection['selection_branch']
        assert row['fallback_reason']==selection['fallback_reason']
        assert row['source_snapshot_unchanged'] and row['selected_snapshot_reuse']
    summary=json.loads((tmp_path/'mpi/summary.json').read_text())
    assert summary['local_steps']==48 and summary['aggregation_events']==12
    assert summary['selected_model_contributions']==12
    assert summary['discovery_sent_model_messages']==summary['discovery_received_model_messages']==36
    assert summary['discovery_sent_model_bytes']==summary['discovery_received_model_bytes']
    assert summary['selected_payload_retransmission_bytes']==summary['selected_payload_retransmission_messages']==0
