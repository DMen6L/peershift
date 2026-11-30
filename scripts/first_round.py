"""Bounded, frozen multi-dataset MPI pilot; raw artifacts remain reproducible.

Run through `uv run --project backend --extra learning --extra mpi python ...`.
"""
import argparse
from dataclasses import asdict
import hashlib
import itertools
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import shutil
import statistics
import subprocess
import sys
import time

from peershift.datasets import DATASETS, RAW_FILES
from peershift.provenance import code_provenance
from peershift.training import TrainingConfig, load_datasets

REPO = Path(__file__).resolve().parents[1]
POLICIES = ['top_k', 'random', 'fixed_exploration', 'closest', 'adaptive', 'adaptive_v2']
SEEDS = [11, 22, 33, 44, 55]
PROFILE = dict(num_clients=4, rounds=60, local_steps=2, batch_size=16, hidden_size=32,
    train_per_client=128, validation_per_client=64, test_samples=512, learning_rate=.05,
    k=2, num_collaborators=1, labels_per_client=4, similarity_metric='sum_tensor_l2',
    aggregation_rule='uniform_self_and_peers', data_dir=str(REPO/'backend/data'))


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2)+'\n')
    temp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def configuration(dataset, partition, seed, policy):
    return asdict(TrainingConfig(**PROFILE, dataset=dataset, partition=partition, seed=seed, policy=policy))


def save_config(path, config):
    path.write_text(''.join(f'{key} = {json.dumps(value)}\n' for key,value in config.items()))


def prepare(root, download=False):
    root.mkdir(parents=True, exist_ok=True)
    if (root/'protocol.json').exists():
        raise ValueError('Protocol already exists; use a fresh output root')
    datasets = {}
    for name, cls in DATASETS.items():
        train, test = load_datasets(TrainingConfig(dataset=name, data_dir=PROFILE['data_dir']), download=download)
        files = {filename: digest(Path(PROFILE['data_dir'])/cls/'raw'/filename) for filename in RAW_FILES}
        datasets[name] = dict(train_size=len(train), test_size=len(test), input_shape=list(train[0][0].shape),
            labels=sorted(set(train.targets.tolist())), dataset_class=f'{type(train).__module__}.{type(train).__name__}', raw_sha256=files)
    order = []
    rng = random.Random(20261130)
    for name, partition, seed in itertools.product(DATASETS, ['iid', 'label_skew'], SEEDS):
        policies = POLICIES.copy(); rng.shuffle(policies)
        for policy in policies:
            identifier = f'{name}--{partition}--seed-{seed}--{policy}'
            folder = root/identifier; folder.mkdir()
            config = configuration(name, partition, seed, policy)
            save_config(folder/'submitted.toml', config)
            order.append(dict(id=identifier, dataset=name, partition=partition, seed=seed, policy=policy, submitted_sha256=digest(folder/'submitted.toml')))
    protocol = dict(driver_sha256=digest(Path(__file__)), dependencies={name: version(name) for name in ('torch','torchvision','numpy','mpi4py')}, title='First Round', created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        purpose='Small exploratory comparison, not a powered superiority trial or collapse detector ground truth',
        profile=PROFILE, seeds=SEEDS, policies=POLICIES, datasets=datasets, execution='sequential real MPI; one rank per client',
        job_count=len(order), order=order, **code_provenance(), python=platform.python_version(), platform=platform.platform(),
        tuning='none; controller defaults frozen; held-out test outcomes not used for changes',
        runtime_limits=dict(job_seconds=120, matrix_seconds=2700),
        replication_unit='paired seed; clients and rounds are correlated observations',
        known_confounds=['small topology and datasets subsets', 'IID and label-skew use different images and pooled class frequencies',
          'shared held-out subset within a paired seed; test evaluated every round for reporting only',
          'all policies pay dense discovery, including random; no communication-saving conclusion',
          'single host; sequential wall times still subject to cache/OS variation'])
    source_root=REPO/'backend/src/peershift'
    (root/'source_snapshot').mkdir()
    for path in source_root.glob('*.py'): shutil.copy2(path, root/'source_snapshot'/path.name)
    shutil.copy2(Path(__file__), root/'first_round_driver.py')
    write_json(root/'protocol.json', protocol)
    print(f'Prepared {len(order)} short jobs; no training has run.', flush=True)


def execute(config_path, output, log, timeout=120):
    args = [shutil.which('mpiexec'), '-n', str(PROFILE['num_clients']), sys.executable,
            '-m', 'peershift', 'mpi-train', '--config', str(config_path), '--output', str(output)]
    started = time.monotonic()
    with log.open('wb') as stream:
        process = subprocess.Popen(args, cwd=REPO, stdin=subprocess.DEVNULL, stdout=stream,
            stderr=subprocess.STDOUT, start_new_session=True, env=os.environ | {'PYTHONUNBUFFERED':'1'})
        try:
            code = process.wait(timeout=timeout)
        except BaseException:
            import signal
            try: os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError: pass
            try: process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try: os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError: pass
                process.wait()
            raise
    return dict(returncode=code, launcher_wall_seconds=time.monotonic()-started, command=args)


def check_sources(protocol):
    if digest(Path(__file__)) != protocol['driver_sha256']:
        raise ValueError('Experiment driver changed after protocol freeze')
    if code_provenance()['code_source_sha256'] != protocol['code_source_sha256']:
        raise ValueError('Package sources changed after protocol freeze; use a new round/output root')


def pilot(root):
    protocol = json.loads((root/'protocol.json').read_text()); check_sources(protocol)
    folder = root/'runtime-pilot'; folder.mkdir()
    save_config(folder/'submitted.toml', configuration('mnist','iid',11,'top_k'))
    result = execute(folder/'submitted.toml', folder/'results', folder/'process.log')
    result['estimated_matrix_seconds'] = result['launcher_wall_seconds']*protocol['job_count']
    write_json(folder/'execution.json', result)
    # No learning metrics are inspected to choose the operational budget.
    print(json.dumps(result), flush=True)
    if result['returncode']: raise RuntimeError('Runtime pilot failed; see its process.log')


def run(root):
    protocol = json.loads((root/'protocol.json').read_text()); check_sources(protocol)
    pilot_result = json.loads((root/'runtime-pilot/execution.json').read_text())
    if pilot_result['returncode'] or pilot_result['estimated_matrix_seconds'] > 2700:
        raise ValueError('Pilot requires an explicitly revised runtime protocol before the matrix')
    started = time.monotonic()
    outcomes = []
    for index, item in enumerate(protocol['order']):
        check_sources(protocol)
        folder = root/item['id']
        if digest(folder/'submitted.toml') != item['submitted_sha256']:
            raise ValueError(f'Submitted configuration changed after freeze: {item["id"]}')
        if (folder/'execution.json').exists():
            outcome = json.loads((folder/'execution.json').read_text())
            outcomes.append(dict(id=item['id'], **outcome))
            if outcome['returncode'] != 0: raise RuntimeError(f'Existing failed job: {item["id"]}')
            continue
        if time.monotonic()-started > 2700:
            raise TimeoutError('Matrix time bound reached; preserve and report partial completion')
        try:
            outcome = execute(folder/'submitted.toml', folder/'results', folder/'process.log')
        except BaseException as error:
            write_json(folder/'failure.json', dict(error=repr(error)))
            raise
        write_json(folder/'execution.json', outcome)
        outcomes.append(dict(id=item['id'], **outcome))
        write_json(root/'progress.json', dict(completed=len(outcomes), expected=len(protocol['order']), outcomes=outcomes))
        print(f'{index+1}/{len(protocol["order"])} {item["id"]} exit={outcome["returncode"]} {outcome["launcher_wall_seconds"]:.2f}s', flush=True)
        if outcome['returncode'] != 0: raise RuntimeError(f'Job failed: {item["id"]}; see process.log')
    for name, info in protocol['datasets'].items():
        for filename, expected in info['raw_sha256'].items():
            assert digest(Path(PROFILE['data_dir'])/DATASETS[name]/'raw'/filename) == expected, 'Dataset cache changed'
    write_json(root/'completed.json', dict(jobs=len(outcomes), elapsed_this_invocation=time.monotonic()-started,
        raw_datasets_rechecked=True, code_source_sha256=code_provenance()['code_source_sha256']))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','pilot','run'])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--download',action='store_true')
    args=parser.parse_args()
    if args.action=='prepare':prepare(args.output.resolve(),args.download)
    elif args.action=='pilot':pilot(args.output.resolve())
    else:run(args.output.resolve())
