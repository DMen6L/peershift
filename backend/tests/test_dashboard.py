"""Launcher boundaries, committed snapshots, and real subprocess lifecycle."""
import http.client
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time

import pytest

from peershift import dashboard as web
from peershift.dashboard_results import snapshot


@pytest.mark.parametrize('settings', [dict(num_clients=7), dict(num_clients=1), dict(seed=True),
    dict(rounds=101), dict(policy='unknown'), dict(dataset='other'), dict(k=3),
    dict(num_collaborators=2), dict(partition='other'), dict(labels_per_client=11)])
def test_rejects_invalid_or_extra_fields(settings):
    with pytest.raises(web.RequestError):
        web.configuration(settings)


def test_resolved_small_profile_and_six_client_limit():
    pytest.importorskip('torch')
    config = web.configuration(dict(num_clients=6, policy='closest', num_collaborators=5, k=5))
    assert config['num_clients'] == 6 and config['num_collaborators'] == 5 and config['k'] == 1
    assert (config['local_steps'], config['train_per_client'], config['hidden_size']) == (2, 64, 16)
    assert config['dataset'] == 'mnist'


def seed_artifacts(root, config, *, through=0):
    root.mkdir(parents=True, exist_ok=True)
    (root.parent/'config.toml').write_text('num_clients=2\nrounds=2\npolicy="adaptive"\nk=1\n')
    for name in ('selections', 'evaluations', 'aggregation', 'controller'):
        rows = [dict(round=r, client=c) for r in range(-1 if name == 'evaluations' else 0, through+1) for c in range(config['num_clients'])]
        (root/f'{name}.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))


def test_snapshot_hides_partial_flushes_and_unfinished_lines(tmp_path):
    config = dict(num_clients=2, rounds=2, policy='adaptive')
    root = tmp_path/'results'
    seed_artifacts(root, config)
    with (root/'selections.jsonl').open('a') as stream:
        stream.write('{"round":1,"client":0}\n{"round":1')
    result = snapshot(root, config)
    assert result['completed_rounds'] == 1
    assert len(result['files']['selections.jsonl'].splitlines()) == 2
    (root/'controller.jsonl').write_text('{"round":0,"client":0}\n')
    assert snapshot(root, config)['completed_rounds'] == 0
    assert 'summary.json' not in snapshot(root, config)['files']


def test_snapshot_duplicate_and_incomplete_final_are_errors(tmp_path):
    config = dict(num_clients=2, rounds=2, policy='adaptive')
    root = tmp_path/'results'
    seed_artifacts(root, config)
    with pytest.raises(ValueError, match='complete round'):
        snapshot(root, config, final=True)
    with (root/'selections.jsonl').open('a') as stream:
        stream.write('{"round":0,"client":0}\n')
    with pytest.raises(ValueError, match='Duplicate'):
        snapshot(root, config)


@pytest.fixture
def manager(tmp_path, monkeypatch):
    # Lifecycle tests execute real child processes without requiring MNIST/MPI.
    monkeypatch.setattr(web, 'configuration', lambda settings: web.DEFAULTS | dict(local_steps=2) | settings)
    instance = web.JobManager(tmp_path/'jobs', grace=.1)
    monkeypatch.setattr(instance, 'prerequisites', lambda dataset="mnist": [])
    yield instance
    instance.close()


def terminal(manager, identifier, timeout=10):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        job = manager.get(identifier)
        if job['status'] not in web.ACTIVE and 'finished' in job:
            return job
        time.sleep(.02)
    raise AssertionError('Job did not terminate')


def test_failure_is_persisted_and_log_tail_is_bounded(manager, monkeypatch):
    monkeypatch.setattr(manager, 'command', lambda job: [sys.executable, '-c', 'import sys;print("x"*20000);sys.exit(3)'])
    job = manager.create({})
    result = terminal(manager, job['id'])
    assert result['status'] == 'failed' and 'code 3' in result['error']
    assert len(result['output']) <= 16384
    assert (manager.root/job['id']/'config.toml').exists()
    assert json.loads((manager.root/job['id']/'job.json').read_text())['status'] == 'failed'


def test_single_job_cancel_and_timeout(manager, monkeypatch):
    monkeypatch.setattr(manager, 'command', lambda job: [sys.executable, '-c', 'import time;time.sleep(60)'])
    job = manager.create({})
    with pytest.raises(web.RequestError) as error:
        manager.create({})
    assert error.value.status == 409
    manager.cancel(job['id'])
    assert terminal(manager, job['id'])['status'] == 'cancelled'
    manager.timeout = .1
    job = manager.create({})
    assert terminal(manager, job['id'])['status'] == 'failed'
    assert 'timeout' in manager.get(job['id'])['error']


def test_cancel_kills_descendant_group(manager, monkeypatch, tmp_path):
    pidfile = tmp_path/'child.pid'
    script = ('import subprocess,sys,time;from pathlib import Path;'
              'p=subprocess.Popen([sys.executable,"-c","import time;time.sleep(60)"]);'
              'Path(sys.argv[1]).write_text(str(p.pid));time.sleep(60)')
    monkeypatch.setattr(manager, 'command', lambda job: [sys.executable, '-c', script, str(pidfile)])
    job = manager.create({})
    deadline = time.monotonic()+5
    while not pidfile.exists() and time.monotonic() < deadline:
        time.sleep(.02)
    assert pidfile.exists()
    pid = int(pidfile.read_text())
    manager.cancel(job['id'])
    assert terminal(manager, job['id'])['status'] == 'cancelled'
    # A terminated orphan can briefly remain a zombie; it must not be executing.
    import subprocess
    status = subprocess.run(['ps', '-o', 'stat=', '-p', str(pid)], capture_output=True, text=True).stdout.strip()
    assert not status or status.startswith('Z')


def test_argv_and_recovery(manager):
    job = dict(id='a'*32, config=dict(num_clients=6))
    args = manager.command(job)
    assert args[1:4] == ['-n', '6', sys.executable]
    assert args[4:7] == ['-m', 'peershift', 'mpi-train']
    assert args[-1].endswith('/results')
    with pytest.raises(RuntimeError, match='Another dashboard'):
        web.JobManager(manager.root)


def test_restart_marks_unfinished_jobs_interrupted(tmp_path):
    root = tmp_path/'store'
    path = root/('b'*32)
    path.mkdir(parents=True)
    (path/'job.json').write_text(json.dumps(dict(id=path.name, config={}, created=0, status='running')))
    instance = web.JobManager(root)
    try:
        assert instance.list()[0]['status'] == 'interrupted'
    finally:
        instance.close()


def test_http_origin_token_validation_and_static_allowlist(manager):
    server = web.make_server(manager, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    def request(method, path, payload=None, headers=None):
        connection = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=5)
        connection.request(method, path, json.dumps(payload) if payload is not None else None, headers or {})
        response = connection.getresponse()
        status, body = response.status, response.read()
        connection.close()
        return status, body
    try:
        status, body = request('GET', '/api/session')
        assert status == 200 and json.loads(body)['token'] == server.token
        assert request('GET', '/')[0] == 200
        assert request('GET', '/README.md')[0] == 404
        assert request('GET', '/../backend/pyproject.toml')[0] == 404
        assert request('GET', '/api/session', headers={'Host': 'evil.example'})[0] == 403
        assert request('POST', '/api/runs', {}, {'Content-Type': 'application/json'})[0] == 403
        headers = {'Content-Type': 'application/json', 'X-PeerShift-Token': server.token, 'Origin': 'https://evil.example'}
        assert request('POST', '/api/runs', {}, headers)[0] == 403
        headers['Origin'] = f'http://127.0.0.1:{server.server_port}'
        assert request('POST', '/api/unknown', {}, headers)[0] == 404
        manager.command = lambda job: [sys.executable, '-c', 'raise SystemExit(2)']
        status, body = request('POST', '/api/runs', {}, headers)
        assert status == 202
        identifier = json.loads(body)['id']
        assert terminal(manager, identifier)['status'] == 'failed'
        assert request('GET', f'/api/runs/{identifier}')[0] == 200
    finally:
        server.shutdown(); server.server_close(); thread.join()


@pytest.mark.mpi
def test_six_rank_launcher_matches_serial_learning(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    pytest.importorskip('mpi4py')
    import peershift.training as training
    from torch.utils.data import TensorDataset
    def data(seed, size):
        return TensorDataset(torch.rand(size, 1, 28, 28, generator=torch.Generator().manual_seed(seed)), torch.arange(size)%10)
    manager = web.JobManager(tmp_path/'jobs')
    monkeypatch.setattr(manager, 'prerequisites', lambda dataset="mnist": [])
    script = '''
import sys, torch
from torch.utils.data import TensorDataset
from peershift.mpi_training import run_mpi_training
def data(seed,size):return TensorDataset(torch.rand(size,1,28,28,generator=torch.Generator().manual_seed(seed)),torch.arange(size)%10)
run_mpi_training(sys.argv[1],sys.argv[2],datasets=(data(123,600),data(456,100)))
'''
    original_command = manager.command
    def command(job):
        args = original_command(job)
        return args[:4]+['-c', script, args[-3], args[-1]]
    monkeypatch.setattr(manager, 'command', command)
    clients = []
    original_client = training.make_client
    def capture(*args):
        client = original_client(*args); clients.append(client); return client
    monkeypatch.setattr(training, 'make_client', capture)
    try:
        job = manager.create(dict(num_clients=6, rounds=1, policy='closest', num_collaborators=5))
        result = terminal(manager, job['id'], timeout=60)
        assert result['status'] == 'completed', result
        assert result['completed_rounds'] == 1
        folder = manager.root/job['id']/'results'
        config = training.TrainingConfig(**job['config'])
        training.run_training(config, tmp_path/'serial', datasets=(data(123,600), data(456,100)))
        for name in ('selections', 'evaluations', 'aggregation'):
            assert [json.loads(line) for line in (folder/f'{name}.jsonl').read_text().splitlines()] == [
                json.loads(line) for line in (tmp_path/'serial'/f'{name}.jsonl').read_text().splitlines()]
        for rank, client in enumerate(clients):
            saved = torch.load(folder/f'rank-{rank}'/'final_model.pt', weights_only=True)
            for key, value in client.model.state_dict().items():
                torch.testing.assert_close(saved[key], value, atol=1e-6, rtol=1e-6)
        summary = json.loads(result['files']['summary.json'])
        assert summary['discovery_sent_model_messages'] == 30
        assert summary['selected_model_contributions'] == 30
        assert summary['local_steps'] == 12
    finally:
        manager.close()


def test_snapshot_does_not_jump_over_gap_to_later_complete_round(tmp_path):
    config=dict(num_clients=2,rounds=3,policy='adaptive')
    root=tmp_path/'results'
    seed_artifacts(root,config,through=2)
    (root.parent/'config.toml').write_text('num_clients=2\nrounds=3\npolicy="adaptive"\nk=1\n')
    path=root/'aggregation.jsonl'
    full=path.read_text()
    rows=[json.loads(line) for line in full.splitlines()]
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows if (row['round'],row['client'])!=(1,1)))
    result=snapshot(root,config)
    assert result['completed_rounds']==1
    for name in ('selections','evaluations','aggregation','controller'):
        visible=[json.loads(line) for line in result['files'][name+'.jsonl'].splitlines()]
        assert all(row['round']<=0 for row in visible)
    path.write_text(full)
    assert snapshot(root,config)['completed_rounds']==3


@pytest.mark.parametrize('field,bad_value',[
    ('aggregation_events',3),('selected_model_contributions',5),('local_steps',7),
    ('discovery_sent_model_messages',3),('selected_payload_retransmission_messages',1),
])
def test_final_snapshot_rejects_wrong_budget_and_omits_summary_until_final(tmp_path,field,bad_value):
    config=dict(num_clients=2,rounds=2,policy='adaptive',num_collaborators=1,local_steps=2)
    root=tmp_path/'results'
    seed_artifacts(root,config,through=1)
    (root/'manifest.json').write_text('{}')
    for rank in range(2):
        folder=root/f'rank-{rank}'
        folder.mkdir()
        # This fixture tests checkpoint presence, not PyTorch deserialization.
        (folder/'final_model.pt').write_bytes(b'fixture')
    valid=dict(aggregation_events=4,selected_model_contributions=4,local_steps=8,
               discovery_sent_model_messages=4,discovery_received_model_messages=4,
               selected_payload_retransmission_messages=0,selected_payload_retransmission_bytes=0)
    path=root/'summary.json'
    path.write_text(json.dumps(valid))
    assert 'summary.json' not in snapshot(root,config)['files']
    assert json.loads(snapshot(root,config,final=True)['files']['summary.json'])==valid
    path.write_text(json.dumps(valid|{field:bad_value}))
    with pytest.raises(ValueError,match='summary disagrees'):
        snapshot(root,config,final=True)
