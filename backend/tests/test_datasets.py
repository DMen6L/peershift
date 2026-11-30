"""Offline IDX fixtures exercise real torchvision classes, not dataset downloads."""
from dataclasses import asdict
import json
import struct

import pytest

torch=pytest.importorskip('torch')
from peershift.datasets import DATASETS, RAW_FILES, cached
from peershift.training import TrainingConfig, load_datasets, run_training


def idx_cache(root, name):
    folder=root/DATASETS[name]/'raw'; folder.mkdir(parents=True)
    for prefix,count in [('train',120),('t10k',30)]:
        pixels=bytes((i%256 for i in range(count*784)))
        (folder/f'{prefix}-images-idx3-ubyte').write_bytes(struct.pack('>IIII',2051,count,28,28)+pixels)
        (folder/f'{prefix}-labels-idx1-ubyte').write_bytes(struct.pack('>II',2049,count)+bytes(i%10 for i in range(count)))


@pytest.mark.parametrize('name', DATASETS)
def test_real_class_cache_shape_labels_and_no_download(tmp_path,name):
    idx_cache(tmp_path,name)
    assert cached(name,tmp_path)
    train,test=load_datasets(TrainingConfig(dataset=name,data_dir=str(tmp_path)))
    image,label=train[7]
    assert image.shape==(1,28,28) and image.dtype==torch.float32
    assert 0<=image.min()<=image.max()<=1 and label==7
    assert len(train)==120 and len(test)==30
    assert type(train).__name__==DATASETS[name]
    assert train.targets.tolist()==[i%10 for i in range(120)]
    assert not cached('other',tmp_path)


@pytest.mark.parametrize('name',['fashion_mnist','kmnist'])
def test_download_uses_official_https_and_existing_md5s(tmp_path,monkeypatch,name):
    import torchvision.datasets as tv
    import torchvision.datasets.utils as utils
    actual=getattr(tv,DATASETS[name]); calls=[]
    def fake_download(url,download_root,filename,md5):
        calls.append((url,download_root,filename,md5))
    monkeypatch.setattr(utils,'download_and_extract_archive',fake_download)
    def factory(*args,**kwargs):
        assert kwargs['download'] is False
        return kwargs['train']
    factory.resources=actual.resources
    monkeypatch.setattr(tv,DATASETS[name],factory)
    assert load_datasets(TrainingConfig(dataset=name,data_dir=str(tmp_path)),download=True)==(True,False)
    assert len(calls)==4
    assert all(url.startswith('https://') and path==str(tmp_path/DATASETS[name]/'raw') for url,path,_,_ in calls)
    assert [(filename,md5) for _,_,filename,md5 in calls]==actual.resources


@pytest.mark.parametrize('name',['fashion_mnist','kmnist'])
@pytest.mark.mpi
def test_new_dataset_serial_mpi_parity_iid_and_label_skew(tmp_path,name):
    pytest.importorskip('mpi4py')
    from test_mpi_transport import launch
    idx_cache(tmp_path/'data',name)
    for partition in ('iid','label_skew'):
        cfg=TrainingConfig(dataset=name,data_dir=str(tmp_path/'data'),partition=partition,
            labels_per_client=4,num_clients=3,k=1,rounds=3,local_steps=2,batch_size=2,
            hidden_size=4,train_per_client=8,validation_per_client=4,test_samples=20,policy='adaptive_v2')
        config=tmp_path/f'{partition}.toml'
        config.write_text(''.join(f'{k}={json.dumps(v)}\n' for k,v in asdict(cfg).items()))
        serial=tmp_path/f'{partition}-serial';mpi=tmp_path/f'{partition}-mpi'
        run_training(cfg,serial)
        result=launch('from peershift.mpi_training import run_mpi_training\nimport sys\nrun_mpi_training(sys.argv[1],sys.argv[2])',config,mpi,ranks=3,timeout=60)
        assert result.returncode==0,result.stderr
        for log in ('selections','evaluations','aggregation','controller'):
            a=[json.loads(line) for line in (serial/f'{log}.jsonl').read_text().splitlines()]
            b=[json.loads(line) for line in (mpi/f'{log}.jsonl').read_text().splitlines()]
            assert a==b
        assert json.loads((mpi/'manifest.json').read_text())['dataset']==name
        assert json.loads((serial/'manifest.json').read_text())['dataset_class'].endswith(DATASETS[name])


def test_dashboard_selects_supported_dataset_only():
    from peershift.dashboard import configuration, RequestError
    for name in DATASETS:
        assert configuration(dict(dataset=name))['dataset']==name
    with pytest.raises(RequestError):configuration(dict(dataset='cifar10'))
