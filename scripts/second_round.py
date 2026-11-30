"""Second Round: frozen N/K controller-exposure diagnostic, not threshold tuning."""
import argparse
from dataclasses import asdict
import itertools
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import os

import first_round as base
from peershift.training import TrainingConfig, load_datasets
from peershift.datasets import DATASETS, RAW_FILES
from peershift.provenance import code_provenance

CASES=[(4,1),(4,2),(4,3),(6,1),(6,2),(6,3),(6,5)]
SEEDS=[101,202,303]
POLICIES=['top_k','adaptive','adaptive_v2']
TITLE='Second Round — differentiating client counts and K'


def config(dataset,seed,n,k,policy):
    profile=base.PROFILE | dict(num_clients=n,k=k)
    return asdict(TrainingConfig(**profile,dataset=dataset,partition='label_skew',seed=seed,policy=policy))


def prepare(root):
    root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise ValueError('Use a fresh empty output root')
    previous=json.loads((base.REPO/'backend/runs/first-round-2026-11-30/protocol.json').read_text())
    assert code_provenance()['code_source_sha256']==previous['code_source_sha256'], 'Engine changed since First Round'
    for name in DATASETS:
        train,test=load_datasets(TrainingConfig(dataset=name,data_dir=base.PROFILE['data_dir']))
        assert (len(train),len(test))==(60000,10000)
        for filename,expected in previous['datasets'][name]['raw_sha256'].items():
            assert base.digest(Path(base.PROFILE['data_dir'])/DATASETS[name]/'raw'/filename)==expected
    order=[];rng=random.Random(2026113002)
    for name,seed,n in itertools.product(DATASETS,SEEDS,[4,6]):
        experiments=[(k,p) for nn,k in CASES if nn==n for p in POLICIES]+[(1,'random')]
        rng.shuffle(experiments)
        for k,policy in experiments:
            identifier=f'{name}--seed-{seed}--n{n}--k{k}--{policy}'
            folder=root/identifier;folder.mkdir()
            base.save_config(folder/'submitted.toml',config(name,seed,n,k,policy))
            order.append(dict(id=identifier,dataset=name,seed=seed,num_clients=n,k=k,policy=policy,
                submitted_sha256=base.digest(folder/'submitted.toml')))
    protocol=dict(title=TITLE,created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        cases=CASES,seeds=SEEDS,profile=base.PROFILE,policies=POLICIES+['random'],datasets=previous['datasets'],
        dependencies=previous['dependencies'],order=order,job_count=len(order),**code_provenance(),
        driver_sha256=base.digest(Path(__file__)),base_driver_sha256=base.digest(Path(base.__file__)),
        primary_analysis='Validation/controller observations only; no test-accuracy ranking or threshold selection',
        geometry_reference='log(K)/log(N-1) describes a fixed uniform pool population, not expected finite rolling entropy',
        shadow_analysis='Non-intervening rolling signals on actual Top-K traces, no resets; streak opportunities are not live interventions',
        controls='K=N-1 suppresses exploration; V1/V2 selected peers, validation trajectory and final tensors must equal Top-K',
        pairing='Exact config/initial weights/partitions/batches within (dataset,seed,N,K); cross-K data matched within N; cross-N pooled work/data differ',
        limitations=['three fresh seeds are diagnostic replication, not a powered learning trial',
          'only label-skew examined here; pooled class mix and total work change with N',
          'test metrics produced by existing training engine are not summarized or used for choices',
          'all policies use one collaborator and pay dense discovery', 'no ground-truth harmful-collapse labels'],
        runtime_limits=dict(job_seconds=120,matrix_seconds=2700))
    base.write_json(root/'protocol.json',protocol)
    (root/'source_snapshot').mkdir()
    for path in (base.REPO/'backend/src/peershift').glob('*.py'):shutil.copy2(path,root/'source_snapshot'/path.name)
    shutil.copy2(Path(__file__),root/'second_round_driver.py');shutil.copy2(Path(base.__file__),root/'first_round_dependency.py')
    print(f'Prepared {len(order)} jobs; no training yet.',flush=True)


def check(root):
    p=json.loads((root/'protocol.json').read_text())
    if base.digest(Path(__file__))!=p['driver_sha256'] or base.digest(Path(base.__file__))!=p['base_driver_sha256']:
        raise ValueError('Driver changed after freeze')
    if code_provenance()['code_source_sha256']!=p['code_source_sha256']:raise ValueError('Engine changed after freeze')
    for item in p['order']:
        if base.digest(root/item['id']/'submitted.toml')!=item['submitted_sha256']:raise ValueError('Submitted config changed: '+item['id'])
    return p


def execute(path,output,log,n):
    args=[shutil.which('mpiexec'),'-n',str(n),sys.executable,'-m','peershift','mpi-train','--config',str(path),'--output',str(output)]
    start=time.monotonic()
    with log.open('wb') as stream:
        process=subprocess.Popen(args,cwd=base.REPO,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
            start_new_session=True,env=os.environ|{'PYTHONUNBUFFERED':'1'})
        try:code=process.wait(timeout=120)
        except BaseException:
            import signal
            try:os.killpg(process.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                process.wait()
            raise
    return dict(returncode=code,launcher_wall_seconds=time.monotonic()-start,command=args)


def pilot(root):
    p=check(root);folder=root/'runtime-pilot';folder.mkdir()
    base.save_config(folder/'submitted.toml',config('mnist',101,6,2,'top_k'))
    result=execute(folder/'submitted.toml',folder/'results',folder/'process.log',6)
    result['estimated_matrix_seconds']=result['launcher_wall_seconds']*p['job_count']
    base.write_json(folder/'execution.json',result);print(json.dumps(result),flush=True)
    if result['returncode']:raise RuntimeError('Pilot failed')


def run(root):
    p=check(root);timing=json.loads((root/'runtime-pilot/execution.json').read_text())
    if timing['returncode'] or timing['estimated_matrix_seconds']>2700:raise ValueError('Runtime needs a revised frozen protocol')
    start=time.monotonic();results=[]
    for i,item in enumerate(p['order']):
        if code_provenance()['code_source_sha256']!=p['code_source_sha256']:raise ValueError('Engine changed')
        if base.digest(Path(__file__))!=p['driver_sha256'] or base.digest(Path(base.__file__))!=p['base_driver_sha256']:raise ValueError('Driver changed')
        folder=root/item['id']
        if base.digest(folder/'submitted.toml')!=item['submitted_sha256']:raise ValueError('Submitted config changed')
        if (folder/'execution.json').exists():
            result=json.loads((folder/'execution.json').read_text())
        else:
            if time.monotonic()-start>2700:raise TimeoutError('Matrix limit reached; retain partial artifacts')
            try:result=execute(folder/'submitted.toml',folder/'results',folder/'process.log',item['num_clients'])
            except BaseException as error:
                base.write_json(folder/'failure.json',dict(error=repr(error)));raise
            base.write_json(folder/'execution.json',result)
        results.append(dict(id=item['id'],**result))
        base.write_json(root/'progress.json',dict(completed=len(results),expected=len(p['order']),outcomes=results))
        print(f'{i+1}/{len(p["order"])} {item["id"]} exit={result["returncode"]} {result["launcher_wall_seconds"]:.2f}s',flush=True)
        if result['returncode']:raise RuntimeError('Failed job '+item['id'])
    for name,info in p['datasets'].items():
        for filename,expected in info['raw_sha256'].items():
            assert base.digest(Path(base.PROFILE['data_dir'])/DATASETS[name]/'raw'/filename)==expected
    base.write_json(root/'completed.json',dict(jobs=len(results),raw_datasets_rechecked=True,elapsed_this_invocation=time.monotonic()-start))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','pilot','run']);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();globals()[args.action](args.output.resolve())
