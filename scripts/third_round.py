"""Frozen bounded utility/learned-selector comparison; no held-out ranking."""
import argparse
from dataclasses import asdict
import itertools
import json
from pathlib import Path
import random
import shutil
import time

import first_round as base
import second_round as transport
from peershift.training import TrainingConfig, load_datasets
from peershift.datasets import DATASETS
from peershift.provenance import code_provenance

SEEDS = [606, 707, 808]
POLICIES = ['top_k', 'adaptive', 'adaptive_v2', 'adaptive_bandit']


def config(dataset, seed, k, policy):
    return asdict(TrainingConfig(**(base.PROFILE | dict(num_clients=6, k=k)), dataset=dataset,
        seed=seed, partition='label_skew', policy=policy, utility_probe_interval=10))


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError('Use a fresh empty output root')
    previous=json.loads((base.REPO/'backend/runs/second-round-2026-11-30/protocol.json').read_text())
    for name in DATASETS:
        train,test=load_datasets(TrainingConfig(dataset=name, data_dir=base.PROFILE['data_dir']))
        assert (len(train),len(test)) == (60000,10000)
        for filename,expected in previous['datasets'][name]['raw_sha256'].items():
            assert base.digest(Path(base.PROFILE['data_dir'])/DATASETS[name]/'raw'/filename)==expected
    cases=list(itertools.product(DATASETS,SEEDS,[1,2],POLICIES))
    random.Random(2026113003).shuffle(cases)
    order=[]
    for dataset,seed,k,policy in cases:
        identifier=f'{dataset}--seed-{seed}--n6--k{k}--{policy}'
        job=root/identifier;job.mkdir()
        base.save_config(job/'submitted.toml',config(dataset,seed,k,policy))
        order.append(dict(id=identifier,dataset=dataset,seed=seed,num_clients=6,k=k,policy=policy,
                          submitted_sha256=base.digest(job/'submitted.toml')))
    protocol=dict(title='Third Round — immediate intervention utility and experimental binary LinUCB',
        created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),seeds=SEEDS,policies=POLICIES,
        datasets=previous['datasets'],cases=[[6,1],[6,2]],job_count=len(order),order=order,
        profile=config('mnist',SEEDS[0],1,'top_k'),**code_provenance(),
        driver_sha256=base.digest(Path(__file__)),base_driver_sha256=base.digest(Path(base.__file__)),
        transport_driver_sha256=base.digest(Path(transport.__file__)),
        analysis='Local controller-validation only; no heldout metric access, threshold tuning or selective dropping',
        bandit='Per-client online LinUCB reset each job; alpha=.1 epsilon=.1 ridge=1; six fixed features; clipped relative chosen-merge reward; forced rounds do not update; one outside round then cooldown/fresh-window reset',
        utility='All policies, zero-based rounds10/20/30/40/50, all6clients, independent sampled inside/outside one-peer merges; 2 extra validation passes/checkpoint; no live feedback or RNG mutation',
        calibration='Describe warning vs immediate sampled utility by N/K, never relabel as harmful-collapse truth or tune thresholds on this matrix',
        primary='Final macro local-validation loss; paired seed differences, mean and sample SD; report all seeds and adverse cases',
        limitations=['3 seeds, small label-restricted local data, single host',
            'online bandit changes gating, dose and learning together; no isolated trigger improvement claim',
            'chosen-merge reward is not a causal advantage over TopK',
            'probe utility is immediate and sampled, not long-horizon recovery',
            'no superiority, detector-accuracy, wire-byte or multihost claims'],runtime_limits=dict(job_seconds=120,matrix_seconds=1800))
    base.write_json(root/'protocol.json',protocol)
    snap=root/'source_snapshot';snap.mkdir()
    for path in (base.REPO/'backend/src/peershift').glob('*.py'):shutil.copy2(path,snap/path.name)
    for path in (Path(__file__),Path(base.__file__),Path(transport.__file__)):shutil.copy2(path,root/path.name)
    print(f'Prepared {len(order)} jobs; no training yet.',flush=True)


def check(root):
    p=json.loads((root/'protocol.json').read_text())
    assert base.digest(Path(__file__))==p['driver_sha256'], 'Driver changed after freeze'
    assert base.digest(Path(base.__file__))==p['base_driver_sha256']
    assert base.digest(Path(transport.__file__))==p['transport_driver_sha256']
    assert code_provenance()['code_source_sha256']==p['code_source_sha256'], 'Engine changed after freeze'
    for item in p['order']:
        assert base.digest(root/item['id']/'submitted.toml')==item['submitted_sha256']
    return p


def pilot(root):
    p=check(root);folder=root/'runtime-pilot';folder.mkdir()
    base.save_config(folder/'submitted.toml',config('mnist',606,2,'adaptive_bandit'))
    result=transport.execute(folder/'submitted.toml',folder/'results',folder/'process.log',6)
    result['estimated_matrix_seconds']=result['launcher_wall_seconds']*p['job_count']
    base.write_json(folder/'execution.json',result)
    assert result['returncode']==0
    print(json.dumps(result),flush=True)


def compatibility(root):
    check(root)
    for policy in ('top_k','adaptive','adaptive_v2'):
        old=base.REPO/'backend/runs/second-round-2026-11-30'/f'mnist--seed-101--n6--k1--{policy}'
        folder=root/'legacy-compatibility'/policy;folder.mkdir(parents=True)
        shutil.copy2(old/'submitted.toml',folder/'submitted.toml')
        result=transport.execute(folder/'submitted.toml',folder/'results',folder/'process.log',6)
        base.write_json(folder/'execution.json',result);assert result['returncode']==0
    print('Three legacy compatibility jobs completed; excluded from matrix.',flush=True)


def run(root):
    p=check(root)
    timing=json.loads((root/'runtime-pilot/execution.json').read_text())
    assert timing['returncode']==0 and timing['estimated_matrix_seconds']<=1800
    started=time.monotonic();outcomes=[]
    for i,item in enumerate(p['order']):
        check(root)
        folder=root/item['id']
        if (folder/'execution.json').exists():result=json.loads((folder/'execution.json').read_text())
        else:
            if time.monotonic()-started>1800:raise TimeoutError('Retain partial artifacts; do not change protocol')
            result=transport.execute(folder/'submitted.toml',folder/'results',folder/'process.log',6)
            base.write_json(folder/'execution.json',result)
        outcomes.append(dict(id=item['id'],**result))
        base.write_json(root/'progress.json',dict(completed=len(outcomes),expected=p['job_count'],outcomes=outcomes))
        print(f'{i+1}/{p["job_count"]} {item["id"]} exit={result["returncode"]}',flush=True)
        assert result['returncode']==0
    for name,info in p['datasets'].items():
        for filename,expected in info['raw_sha256'].items():
            assert base.digest(Path(base.PROFILE['data_dir'])/DATASETS[name]/'raw'/filename)==expected
    base.write_json(root/'completed.json',dict(jobs=len(outcomes),raw_datasets_rechecked=True,elapsed_this_invocation=time.monotonic()-started))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','pilot','compatibility','run']);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();globals()[args.action](args.output.resolve())
