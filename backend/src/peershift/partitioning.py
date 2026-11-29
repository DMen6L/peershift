"""Fixed-budget MNIST label allocation, independent of training and transport."""
from collections import Counter
import hashlib
import json
import random


CLASSES = tuple(range(10))


def label_values(values, size):
    """Normalize integer metadata without loading images or applying transforms."""
    if getattr(getattr(values, 'device', None), 'type', 'cpu') != 'cpu':
        raise ValueError('Training labels must be CPU metadata')
    if hasattr(values, 'tolist'):
        values = values.tolist()
    if (not isinstance(values, (list, tuple)) or len(values) != size
            or any(type(label) is not int or label not in CLASSES for label in values)):
        raise ValueError('Training labels must be a one-dimensional integer sequence of dataset length, in 0..9')
    return list(values)


def training_labels(dataset):
    """MNIST.targets or TensorDataset labels; never scan dataset.__getitem__."""
    if hasattr(dataset, 'targets'):
        values = dataset.targets
    else:
        from torch.utils.data import TensorDataset
        if not isinstance(dataset, TensorDataset) or len(dataset.tensors) < 2:
            raise ValueError('label_skew requires dataset.targets or TensorDataset label metadata')
        values = dataset.tensors[1]
    return label_values(values, len(dataset))


def label_counts(labels, indices):
    counts = Counter(labels[index] for index in indices)
    return {str(label): counts[label] for label in CLASSES}


def assignment_digest(labels, partition):
    record = {split: [[index, labels[index]] for index in partition[split]]
              for split in ('train', 'validation')}
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def validate_client_labels(partition, labels):
    """Check assigned index/label pairs and saved histograms on a worker."""
    indices = partition['train'] + partition['validation']
    if (any(type(index) is not int or not 0 <= index < len(labels) for index in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError('Invalid or overlapping client partition indices')
    if assignment_digest(labels, partition) != partition['label_assignment_sha256']:
        raise ValueError('Assigned training labels differ from partition manifest')
    for split in ('train', 'validation'):
        counts = label_counts(labels, partition[split])
        if counts != partition[split+'_label_counts']:
            raise ValueError('Client label histogram differs from partition manifest')
        if sorted(int(label) for label, count in counts.items() if count) != sorted(partition['label_support']):
            raise ValueError('Client label support differs from partition manifest')


def label_skew_partitions(config, labels, train_size):
    """Cyclic seeded supports; exact near-balanced quotas; no replacement/retries."""
    labels = label_values(labels, train_size)
    count = config.labels_per_client
    if (type(count) is not int or not 1 <= count <= len(CLASSES)
            or min(config.train_per_client, config.validation_per_client) < count):
        raise ValueError('labels_per_client must be 1..10 and fit both train and validation budgets')
    order = list(CLASSES)
    random.Random(f'{config.seed}:label_support').shuffle(order)
    supports = [[order[(client*count+offset) % len(order)] for offset in range(count)]
                for client in range(config.num_clients)]
    pools = {label: [] for label in CLASSES}
    for index, label in enumerate(labels):
        pools[label].append(index)
    quotas, demand = [], Counter()
    for support in supports:
        splits = {}
        for split, total in (('train', config.train_per_client), ('validation', config.validation_per_client)):
            base, remainder = divmod(total, count)
            splits[split] = {label: base + (offset < remainder) for offset, label in enumerate(support)}
            demand.update(splits[split])
        quotas.append(splits)
    for label in CLASSES:
        if demand[label] > len(pools[label]):
            raise ValueError(f'Label {label} needs {demand[label]} examples, only {len(pools[label])} available; reduce budgets or change support settings/seed')
        random.Random(f'{config.seed}:label_samples:{label}').shuffle(pools[label])
    offsets, clients = Counter(), []
    for client, (support, splits) in enumerate(zip(supports, quotas)):
        partition = dict(label_support=support)
        for split, allocation in splits.items():
            indices = []
            for label, amount in allocation.items():
                start = offsets[label]
                indices.extend(pools[label][start:start+amount])
                offsets[label] += amount
            random.Random(f'{config.seed}:label_split:{client}:{split}').shuffle(indices)
            partition[split] = indices
            partition[split+'_label_counts'] = label_counts(labels, indices)
        partition['label_assignment_sha256'] = assignment_digest(labels, partition)
        clients.append(partition)
    covered = sorted({label for support in supports for label in support})
    info = dict(method='label_skew', allocator='cyclic_fixed_quota_v1', seed=config.seed,
                labels_per_client=count, class_order=order,
                available_label_counts={str(label): len(pools[label]) for label in CLASSES},
                covered_classes=covered, missing_classes=sorted(set(CLASSES)-set(covered)),
                coverage_complete=len(covered) == len(CLASSES))
    return clients, info
