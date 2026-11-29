"""Deterministic fixed-budget label allocation and explicit failure contracts."""
from collections import Counter
from copy import deepcopy
import random
from types import SimpleNamespace

import pytest

from peershift.partitioning import label_skew_partitions, label_values, training_labels, validate_client_labels


def config(**changes):
    fields=dict(seed=42,num_clients=3,labels_per_client=4,train_per_client=9,validation_per_client=5)
    fields.update(changes)
    return SimpleNamespace(**fields)


@pytest.mark.parametrize('count',[1,2,4,10])
def test_fixed_quotas_supports_histograms_coverage_and_no_overlap(count):
    labels=[index%10 for index in range(1000)]
    cfg=config(labels_per_client=count,train_per_client=2*count+1,validation_per_client=count+1)
    clients,info=label_skew_partitions(cfg,labels,len(labels))
    assert (clients,info)==label_skew_partitions(cfg,labels,len(labels))
    all_indices=[]
    for part in clients:
        assert len(set(part['label_support']))==count
        for split,total in [('train',cfg.train_per_client),('validation',cfg.validation_per_client)]:
            indices=part[split]
            all_indices.extend(indices)
            assert len(indices)==total
            actual=Counter(labels[index] for index in indices)
            assert set(actual)==set(part['label_support'])
            assert max(actual.values())-min(actual.values())<=1
            assert part[split+'_label_counts']=={str(label):actual[label] for label in range(10)}
        validate_client_labels(part,labels)
    assert len(all_indices)==len(set(all_indices))
    covered=sorted({labels[index] for index in all_indices})
    assert info['covered_classes']==covered
    assert info['missing_classes']==sorted(set(range(10))-set(covered))
    assert info['coverage_complete']==(cfg.num_clients*count>=10)


def test_seeded_allocation_does_not_consume_global_randomness():
    labels=list(range(10))*30
    before=random.getstate()
    first=label_skew_partitions(config(seed=42),labels,len(labels))
    assert random.getstate()==before
    assert first!=label_skew_partitions(config(seed=43),labels,len(labels))


@pytest.mark.parametrize('labels', [None,[False]*100,[1.0]*100,[[1]]*100,[10]*100,[-1]*100,[1]*99])
def test_invalid_labels_rejected(labels):
    with pytest.raises(ValueError,match='Training labels'):
        label_skew_partitions(config(),labels,100)


def test_per_class_capacity_is_checked_without_redistribution():
    with pytest.raises(ValueError,match=r'Label .* needs .* only .* available'):
        label_skew_partitions(config(),[0]*100,100)


@pytest.mark.parametrize('count',[True,0,11,2.5])
def test_invalid_support_size(count):
    with pytest.raises(ValueError,match='labels_per_client'):
        label_skew_partitions(config(labels_per_client=count),list(range(10))*20,200)


def test_minimum_per_split_budget_and_metadata_without_image_reads():
    with pytest.raises(ValueError,match='fit both'):
        label_skew_partitions(config(validation_per_client=3),list(range(10))*20,200)
    class MetadataData:
        targets=list(range(10))*20
        def __len__(self):return 200
        def __getitem__(self,index):raise AssertionError('Partitioning must not read images')
    assert training_labels(MetadataData())==MetadataData.targets


def test_assigned_label_digest_catches_swaps_that_keep_histograms():
    labels=list(range(10))*20
    part=label_skew_partitions(config(),labels,len(labels))[0][0]
    changed=labels.copy()
    first=part['train'][0]
    second=next(index for index in part['train'] if labels[index]!=labels[first])
    changed[first],changed[second]=changed[second],changed[first]
    assert Counter(changed[index] for index in part['train'])==Counter(labels[index] for index in part['train'])
    with pytest.raises(ValueError,match='Assigned training labels differ'):
        validate_client_labels(part,changed)
    bad=deepcopy(part)
    bad['train_label_counts']['0']+=1
    with pytest.raises(ValueError,match='histogram'):
        validate_client_labels(bad,labels)


def test_tensor_metadata_and_missing_metadata_fail_clearly():
    torch=pytest.importorskip('torch')
    from torch.utils.data import TensorDataset
    dataset=TensorDataset(torch.zeros(20,1,28,28),torch.arange(20)%10)
    assert training_labels(dataset)==list(range(10))*2
    with pytest.raises(ValueError,match='one-dimensional integer'):
        training_labels(TensorDataset(dataset.tensors[0],dataset.tensors[1].float()))
    with pytest.raises(ValueError,match='requires dataset.targets'):
        training_labels(list(range(20)))
