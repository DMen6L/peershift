from dataclasses import asdict
import json

import pytest

torch = pytest.importorskip('torch')
from test_adaptive_learning import cfg, data, parse
from peershift.training import run_training, TrainingConfig


@pytest.mark.mpi
@pytest.mark.parametrize('partition', ['iid', 'label_skew'])
def test_v2_mpi_serial_reproducibility_tensors_budgets_and_no_test_leakage(tmp_path, monkeypatch, partition):
    pytest.importorskip('mpi4py')
    from test_mpi_transport import launch
    import peershift.training as training
    config = cfg(policy='adaptive_v2', partition=partition, labels_per_client=4,
        adaptive_v2_min_probability=.4, adaptive_v2_max_probability=.8,
        adaptive_v2_min_rounds=2, adaptive_v2_max_rounds=4)
    clients = []
    original = training.make_client
    def capture(*args):
        client = original(*args); clients.append(client); return client
    monkeypatch.setattr(training, 'make_client', capture)
    run_training(config, tmp_path/'serial', datasets=(data(123), data(456)))
    run_training(config, tmp_path/'test-mutated', datasets=(data(123), data(789)))
    for name in ('selections', 'controller', 'aggregation'):
        assert parse(tmp_path/f'serial/{name}.jsonl') == parse(tmp_path/f'test-mutated/{name}.jsonl')
    path = tmp_path/'config.toml'
    path.write_text(''.join(f'{key}={json.dumps(value)}\n' for key,value in asdict(config).items()))
    script = '''
import sys,torch
from torch.utils.data import TensorDataset
from peershift.mpi_training import run_mpi_training
def data(seed):return TensorDataset(torch.rand(100,1,28,28,generator=torch.Generator().manual_seed(seed)),torch.arange(100)%10)
run_mpi_training(sys.argv[1],sys.argv[2],datasets=(data(123),data(456)))
'''
    for name in ('mpi', 'repeat'):
        result = launch(script, path, tmp_path/name, ranks=3, timeout=60)
        assert result.returncode == 0, result.stderr
        for log in ('controller', 'selections', 'evaluations', 'aggregation'):
            assert parse(tmp_path/f'{name}/{log}.jsonl') == parse(tmp_path/f'serial/{log}.jsonl')
    for rank, client in enumerate(clients[:3]):
        state = torch.load(tmp_path/f'mpi/rank-{rank}/final_model.pt', weights_only=True)
        for key,value in client.model.state_dict().items():
            torch.testing.assert_close(state[key], value, rtol=1e-6, atol=1e-6)
    summary = json.loads((tmp_path/'mpi/summary.json').read_text())
    assert summary['local_steps'] == 72 and summary['selected_model_contributions'] == 36
    assert summary['discovery_sent_model_messages'] == 72 and summary['selected_payload_retransmission_messages'] == 0
    assert summary['controller_version'] == 2 and summary['controller_episodes']


def test_v1_v2_equal_sizing_produces_identical_training(tmp_path, monkeypatch):
    import peershift.training as training
    clients = []
    original = training.make_client
    def capture(*args):
        c = original(*args); clients.append(c); return c
    monkeypatch.setattr(training, 'make_client', capture)
    v1 = cfg(exploration_probability=.5, adaptive_exploration_probability=.5)
    v2 = TrainingConfig(**(asdict(v1) | dict(policy='adaptive_v2', adaptive_v2_min_probability=.5,
        adaptive_v2_max_probability=.5, adaptive_v2_min_rounds=2, adaptive_v2_max_rounds=2)))
    for name, config in [('v1', v1), ('v2', v2)]:
        run_training(config, tmp_path/name, datasets=(data(123), data(456)))
    assert parse(tmp_path/'v1/evaluations.jsonl') == parse(tmp_path/'v2/evaluations.jsonl')
    for a,b in zip(clients[:3], clients[3:]):
        assert all(torch.equal(value, b.model.state_dict()[key]) for key,value in a.model.state_dict().items())
