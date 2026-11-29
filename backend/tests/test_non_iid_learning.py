"""Label-skew learning remains reproducible and matches the serial reference."""
from dataclasses import asdict
import json

import pytest

torch=pytest.importorskip('torch')
from torch.utils.data import TensorDataset
from peershift.training import TrainingConfig,run_training,training_partitions


def parse(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def fixture(seed):
    return TensorDataset(torch.rand(100,1,28,28,generator=torch.Generator().manual_seed(seed)),torch.arange(100)%10)


@pytest.mark.parametrize('values',[dict(labels_per_client=True),dict(labels_per_client=0),dict(labels_per_client=11),
    dict(partition='label_skew',labels_per_client=4,validation_per_client=3)])
def test_label_config_validation(values):
    with pytest.raises(ValueError):TrainingConfig(**values)


def test_iid_remains_label_free_and_test_subset_is_unchanged():
    iid=TrainingConfig(num_clients=3,train_per_client=7,validation_per_client=4,test_samples=7)
    old=training_partitions(iid,100,100)
    assert old==training_partitions(iid,100,100,labels=object())
    skew=TrainingConfig(**(asdict(iid)|dict(partition='label_skew',labels_per_client=4)))
    allocated=training_partitions(skew,100,100,labels=list(range(10))*10)
    assert allocated['test']==old['test']
    assert 'partition_info' not in old


@pytest.mark.mpi
@pytest.mark.parametrize('policy,collaborators',[('top_k',1),('random',1),('fixed_exploration',1),('closest',1),('closest',2)])
def test_non_iid_serial_mpi_learning_matches(tmp_path,monkeypatch,policy,collaborators):
    pytest.importorskip('mpi4py')
    from test_mpi_transport import launch
    import peershift.training as training
    cfg=TrainingConfig(num_clients=3,k=1,rounds=3,local_steps=4,batch_size=2,
        train_per_client=7,validation_per_client=4,test_samples=7,hidden_size=4,
        history_window=2,policy=policy,num_collaborators=collaborators,exploration_probability=.5,
        partition='label_skew',labels_per_client=4)
    config=tmp_path/'config.toml'
    config.write_text(''.join(f'{key}={json.dumps(value)}\n' for key,value in asdict(cfg).items()))
    clients=[]
    original=training.LearningClient
    def capture(*args,**kwargs):
        client=original(*args,**kwargs);clients.append(client);return client
    monkeypatch.setattr(training,'LearningClient',capture)
    for name in ('serial','repeat'):
        run_training(cfg,tmp_path/name,datasets=(fixture(123),fixture(456)))
    script='''
import sys,torch
from torch.utils.data import TensorDataset
from peershift.mpi_training import run_mpi_training
def data(seed):return TensorDataset(torch.rand(100,1,28,28,generator=torch.Generator().manual_seed(seed)),torch.arange(100)%10)
run_mpi_training(sys.argv[1],sys.argv[2],datasets=(data(123),data(456)))
'''
    result=launch(script,config,tmp_path/'mpi',ranks=3,timeout=60)
    assert result.returncode==0,result.stderr
    assert TrainingConfig.load(tmp_path/'mpi/config.toml')==cfg
    for name in ('selections','evaluations','aggregation'):
        expected=parse(tmp_path/f'serial/{name}.jsonl')
        assert parse(tmp_path/f'repeat/{name}.jsonl')==expected
        assert parse(tmp_path/f'mpi/{name}.jsonl')==expected
    parts=json.loads((tmp_path/'serial/partitions.json').read_text())
    assert parts==json.loads((tmp_path/'mpi/partitions.json').read_text())
    assert parts['partition_info']['coverage_complete']
    for rank,client in enumerate(clients[:3]):
        state=torch.load(tmp_path/f'mpi/rank-{rank}/final_model.pt',weights_only=True)
        for key,value in client.model.state_dict().items():
            torch.testing.assert_close(state[key],value,rtol=1e-6,atol=1e-6)
    summary=json.loads((tmp_path/'mpi/summary.json').read_text())
    assert summary['partition']=='label_skew' and summary['local_steps']==36
    assert summary['discovery_sent_model_messages']==18
    assert summary['selected_model_contributions']==9*collaborators
    assert summary['selected_payload_retransmission_messages']==0


@pytest.mark.mpi
@pytest.mark.parametrize('fault',['worker_labels','class_capacity'])
def test_non_iid_mpi_data_errors_terminate_before_output(tmp_path,fault):
    pytest.importorskip('mpi4py')
    from test_mpi_transport import launch
    config=tmp_path/'config.toml'
    config.write_text('num_clients=3\npartition="label_skew"\nlabels_per_client=4\ntrain_per_client=7\nvalidation_per_client=4\ntest_samples=7\npolicy="closest"\nrounds=1\nlocal_steps=1\nhidden_size=4\n')
    script='''
import sys,torch
from torch.utils.data import TensorDataset
from mpi4py import MPI
from peershift.mpi_training import run_mpi_training
x=torch.ones(100,1,28,28)
y=torch.arange(100)%10
if sys.argv[3]=='class_capacity':y=torch.zeros(100,dtype=torch.long)
if sys.argv[3]=='worker_labels' and MPI.COMM_WORLD.rank==1:y=(y+1)%10
run_mpi_training(sys.argv[1],sys.argv[2],datasets=(TensorDataset(x,y),TensorDataset(x,torch.arange(100)%10)))
'''
    result=launch(script,config,tmp_path/'output',fault,ranks=3,timeout=30)
    assert result.returncode!=0
    assert ('Assigned training labels differ' if fault=='worker_labels' else 'available') in result.stderr
    assert not (tmp_path/'output').exists()


def test_serial_label_skew_uses_only_owned_samples_and_persistent_batches(tmp_path,monkeypatch):
    import peershift.training as training
    from torch.utils.data import DataLoader
    phase=None
    class RecordingData(TensorDataset):
        def __init__(self,seed):
            super().__init__(*fixture(seed).tensors)
            self.reads=[]
        def __getitem__(self,index):
            self.reads.append((phase,index))
            return super().__getitem__(index)
    train,test=RecordingData(123),RecordingData(456)
    original_train,original_evaluate=training.local_train,training.evaluate
    clients=[]
    original_client=training.LearningClient
    def capture(*args,**kwargs):
        result=original_client(*args,**kwargs);clients.append(result);return result
    def train_model(model,*args,**kwargs):
        nonlocal phase
        phase=('train',id(model))
        try:return original_train(model,*args,**kwargs)
        finally:phase=None
    def evaluate_model(model,*args,**kwargs):
        nonlocal phase
        phase=('evaluate',id(model))
        try:return original_evaluate(model,*args,**kwargs)
        finally:phase=None
    monkeypatch.setattr(training,'LearningClient',capture)
    monkeypatch.setattr(training,'local_train',train_model)
    monkeypatch.setattr(training,'evaluate',evaluate_model)
    cfg=TrainingConfig(num_clients=3,rounds=2,local_steps=3,batch_size=2,hidden_size=4,
        train_per_client=7,validation_per_client=4,test_samples=7,partition='label_skew',labels_per_client=4)
    run_training(cfg,tmp_path,datasets=(train,test))
    parts=json.loads((tmp_path/'partitions.json').read_text())
    assert all(context is not None for context,index in train.reads+test.reads)
    for rank,(client,part) in enumerate(zip(clients,parts['clients'])):
        observed=[index for context,index in train.reads if context==('train',id(client.model))]
        loader=DataLoader(TensorDataset(torch.tensor(part['train'])),batch_size=2,shuffle=True,
                          generator=torch.Generator().manual_seed(cfg.seed+rank+1))
        batches=training.cycle(loader)
        expected=[index for _ in range(6) for index in next(batches)[0].tolist()]
        assert observed==expected
        validations=[index for context,index in train.reads if context==('evaluate',id(client.model))]
        assert len(validations)==20 and set(validations)==set(part['validation'])
    assert len(test.reads)==3*3*7
    assert all(context[0]=='evaluate' and index in parts['test'] for context,index in test.reads)
