"""Synchronous receiver-side gossip runner; no network transport."""
from contextlib import nullcontext
from dataclasses import dataclass, asdict
from collections import deque
import hashlib
import json
import random
import time
from pathlib import Path
import tomllib
import platform
from importlib.metadata import version
import torch
from torch.utils.data import DataLoader, Subset
from .learning import (make_model, snapshot, aggregate, aggregate_peers, aggregation_weights,
                       similarities, local_train, evaluate)
from .selection import select_peer, closest_select
from .detector import peer_entropy, repetition_rate, collaboration_metrics
from .partitioning import label_skew_partitions, training_labels
from .adaptive import AdaptiveSettings, AdaptiveController, controller_selection_fields, controller_summary
from .adaptive_v2 import ADAPTIVE_POLICIES, AdaptiveV2Settings, AdaptiveV2Controller
from .adaptive_bandit import BanditSettings, BanditController
from .utility import UtilityProbe
from .datasets import DATASETS, load as load_dataset_pair


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    num_clients: int = 10
    rounds: int = 10
    local_steps: int = 10
    batch_size: int = 32
    learning_rate: float = .05
    own_weight: float = .5
    k: int = 2
    history_window: int = 20
    train_per_client: int = 500
    validation_per_client: int = 100
    test_samples: int = 1000
    hidden_size: int = 128
    policy: str = 'top_k'
    exploration_probability: float = 0.1
    adaptive_history_window: int = 10
    adaptive_loss_window: int = 6
    adaptive_warmup_rounds: int = 10
    adaptive_patience: int = 3
    adaptive_entropy_threshold: float = .5
    adaptive_min_relative_improvement: float = .01
    adaptive_exploration_probability: float = .5
    adaptive_exploration_rounds: int = 3
    adaptive_cooldown_rounds: int = 5
    adaptive_v2_min_probability: float = .25
    adaptive_v2_max_probability: float = .75
    adaptive_v2_min_rounds: int = 2
    adaptive_v2_max_rounds: int = 5
    bandit_alpha: float = .1
    bandit_epsilon: float = .1
    bandit_ridge: float = 1.
    utility_probe_interval: int = 0
    num_collaborators: int = 1
    similarity_metric: str = 'flat_l2'
    aggregation_rule: str = 'fixed_self'
    dataset: str = 'mnist'
    model: str = 'mlp'
    partition: str = 'iid'
    labels_per_client: int = 2
    device: str = 'cpu'
    data_dir: str = 'backend/data'

    def __post_init__(self):
        for key in ('num_clients','rounds','local_steps','batch_size','k','history_window','train_per_client','validation_per_client','test_samples','hidden_size'):
            if type(getattr(self,key)) is not int or getattr(self,key) < 1:
                raise ValueError(f'{key} must be a positive integer')
        if (type(self.seed) is not int or self.num_clients < 2
                or (self.policy != 'closest' and self.k >= self.num_clients)):
            raise ValueError('Invalid seed, client count or K')
        if type(self.num_collaborators) is not int or not 1 <= self.num_collaborators < self.num_clients:
            raise ValueError('Invalid collaborator count')
        if self.policy != 'closest' and self.num_collaborators != 1:
            raise ValueError('Only closest supports multiple collaborators')
        if self.similarity_metric not in ('flat_l2', 'sum_tensor_l2'):
            raise ValueError('Unknown similarity metric')
        if self.aggregation_rule not in ('fixed_self', 'uniform_self_and_peers'):
            raise ValueError('Unknown aggregation rule')
        import math
        for key in ('learning_rate','own_weight'):
            value = getattr(self,key)
            if type(value) not in (int,float) or not math.isfinite(value):
                raise ValueError(f'Invalid {key}')
        if self.learning_rate <= 0 or not 0 <= self.own_weight <= 1:
            raise ValueError('Invalid learning rate or averaging weight')
        probability = self.exploration_probability
        if type(probability) not in (int, float) or not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError('Exploration probability must be between zero and one')
        if type(self.labels_per_client) is not int or not 1 <= self.labels_per_client <= 10:
            raise ValueError('labels_per_client must be an integer in 1..10')
        if self.partition == 'label_skew' and min(self.train_per_client, self.validation_per_client) < self.labels_per_client:
            raise ValueError('Both train and validation budgets must be at least labels_per_client')
        AdaptiveSettings.from_training(self)
        AdaptiveV2Settings.from_training(self)
        BanditSettings(self.bandit_alpha, self.bandit_epsilon, self.bandit_ridge)
        if type(self.utility_probe_interval) is not int or self.utility_probe_interval < 0:
            raise ValueError('utility_probe_interval must be a nonnegative integer; zero disables probes')
        if self.utility_probe_interval and self.num_collaborators != 1:
            raise ValueError('Utility probes require one collaborator')
        if self.policy not in ('top_k','random','fixed_exploration','closest',*ADAPTIVE_POLICIES) or self.partition not in ('iid','label_skew') or self.dataset not in DATASETS or (self.model,self.device) != ('mlp','cpu'):
            raise ValueError('Unsupported training configuration')

    @classmethod
    def load(cls,path):
        with open(path,'rb') as stream:
            return cls(**tomllib.load(stream))


@dataclass
class LearningClient:
    model: object
    optimizer: object
    batches: object
    validation: object
    history: deque
    controller: AdaptiveController | None = None


def cycle(loader):
    while True:
        yield from loader


def _benefit_summary(benefits):
    """Classify immediate benefits using the documented numerical tolerance."""
    return dict(
        mean_aggregation_benefit=sum(benefits)/len(benefits),
        improved=sum(b > 1e-8 for b in benefits),
        worsened=sum(b < -1e-8 for b in benefits),
        unchanged=sum(abs(b) <= 1e-8 for b in benefits),
    )


def load_datasets(config, download=False):
    """Open the configured dataset; MPI serializes downloads at rank zero."""
    return load_dataset_pair(config, download)


def training_partitions(config, train_size, test_size, labels=None):
    """Shared seeded assignment; IID path remains label-free and unchanged."""
    required = config.num_clients*(config.train_per_client+config.validation_per_client)
    if train_size < required or test_size < config.test_samples:
        raise ValueError('Insufficient dataset samples')
    if config.partition == 'label_skew':
        clients, info = label_skew_partitions(config, labels, train_size)
        test_indices = list(range(test_size))
        random.Random(f'{config.seed}:test').shuffle(test_indices)
        return dict(clients=clients, test=test_indices[:config.test_samples], partition_info=info)
    indices = list(range(train_size))
    random.Random(f'{config.seed}:partition').shuffle(indices)
    test_indices = list(range(test_size))
    random.Random(f'{config.seed}:test').shuffle(test_indices)
    partitions = []
    for i in range(config.num_clients):
        start = i*(config.train_per_client+config.validation_per_client)
        partitions.append(dict(train=indices[start:start+config.train_per_client],
                               validation=indices[start+config.train_per_client:start+config.train_per_client+config.validation_per_client]))
    return dict(clients=partitions, test=test_indices[:config.test_samples])


def make_client(config, train, partition, initial, client_id):
    """Own model/SGD and persistent, explicitly seeded minibatch iterator."""
    model = make_model(config.hidden_size)
    model.load_state_dict(initial)
    generator = torch.Generator().manual_seed(config.seed+client_id+1)
    loader = DataLoader(Subset(train, partition['train']), batch_size=config.batch_size,
                        shuffle=True, generator=generator)
    validation = DataLoader(Subset(train, partition['validation']), batch_size=config.batch_size)
    controller = None
    if config.policy == 'adaptive':
        controller = AdaptiveController(AdaptiveSettings.from_training(config),client_id,config.num_clients,config.k)
    elif config.policy == 'adaptive_v2':
        controller = AdaptiveV2Controller(AdaptiveSettings.from_training(config),client_id,config.num_clients,config.k,
                                          AdaptiveV2Settings.from_training(config))
    elif config.policy == 'adaptive_bandit':
        controller = BanditController(AdaptiveSettings.from_training(config), client_id, config.num_clients,
            config.k, config.seed, BanditSettings(config.bandit_alpha, config.bandit_epsilon, config.bandit_ridge))
    return LearningClient(model, torch.optim.SGD(model.parameters(), lr=config.learning_rate),
                          cycle(loader), validation, deque(maxlen=config.history_window),
                          controller)


def observe_controller(controller, round_index, peer, after, before):
    if isinstance(controller, BanditController):
        return controller.observe_round(round_index, peer, after, before_loss=before)
    return controller.observe_round(round_index, peer, after)


def run_training(config, output, datasets=None, download=False):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output directory must be empty')
    if datasets is None:
        datasets = load_datasets(config, download)
    train, test = datasets
    partition_data = training_partitions(config, len(train), len(test),
                                         training_labels(train) if config.partition == 'label_skew' else None)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config.seed)
    initial = snapshot(make_model(config.hidden_size))
    clients = [make_client(config, train, partition, initial, i)
               for i, partition in enumerate(partition_data['clients'])]
    probes = [UtilityProbe(config, i, c.validation) for i, c in enumerate(clients)] if config.utility_probe_interval else []
    test_loader = DataLoader(Subset(test, partition_data['test']), batch_size=config.batch_size)
    streams=[random.Random(f'{config.seed}:client:{i}') for i in range(config.num_clients)]
    exploration_streams=[random.Random(f'{config.seed}:exploration:{i}') for i in range(config.num_clients)]
    output.mkdir(parents=True,exist_ok=True)
    (output/'config.toml').write_text(''.join(f'{k} = {json.dumps(v)}\n' for k,v in asdict(config).items()))
    (output/'partitions.json').write_text(json.dumps(partition_data))
    fingerprint=hashlib.sha256(b''.join(v.numpy().tobytes() for v in initial.values())).hexdigest()
    (output/'manifest.json').write_text(json.dumps(dict(python=platform.python_version(),torch=torch.__version__,torchvision=version("torchvision"),initial_model=fingerprint,
        dataset=config.dataset, dataset_class=f'{type(train).__module__}.{type(train).__name__}',
        similarity_metric=config.similarity_metric, aggregation_rule=config.aggregation_rule,
        num_collaborators=config.num_collaborators,
        partition=config.partition,
        candidate_discovery='all post-training snapshots in memory; no network discovery')))
    benefits=[]
    controller_records=[]
    additional_validation_seconds=0.0
    utility_evaluations, utility_seconds = 0, 0.
    started=time.perf_counter()
    with (output/'evaluations.jsonl').open('w') as evaluations, (output/'selections.jsonl').open('w') as selections, (output/'aggregation.jsonl').open('w') as diagnostics, (
        (output/'controller.jsonl').open('w') if config.policy in ADAPTIVE_POLICIES else nullcontext()
    ) as controller_log, (
        (output/'utility.jsonl').open('w') if probes else nullcontext()
    ) as utility_log:
        def record(round_index):
            validation_losses=[]
            for i,c in enumerate(clients):
                val,_=evaluate(c.model,c.validation); loss,accuracy=evaluate(c.model,test_loader)
                validation_losses.append(val)
                evaluations.write(json.dumps(dict(round=round_index,client=i,validation_loss=val,test_loss=loss,test_accuracy=accuracy))+'\n')
            return validation_losses
        record(-1)
        for round_index in range(config.rounds):
            for c in clients:
                local_train(c.model,c.optimizer,c.batches,config.local_steps)
            states=[snapshot(c.model) for c in clients]
            scores=similarities(states, metric=config.similarity_metric)
            evaluation_started=time.perf_counter()
            before=[evaluate(c.model,c.validation)[0] for c in clients]
            additional_validation_seconds += time.perf_counter()-evaluation_started
            adaptive_decisions={}
            grouped = config.policy == 'closest'
            if grouped:
                prior=[{f'{key}_before_selection': value for key, value in
                        collaboration_metrics(c.history,config.num_clients-1).items()} for c in clients]
                choices=[(closest_select(i,scores[i],config.num_collaborators),'closest',None)
                         for i in range(config.num_clients)]
            else:
                prior=[dict(history_length_before_selection=len(c.history),
                            entropy_before_selection=peer_entropy(c.history,config.num_clients-1),
                            repetition_rate_before_selection=repetition_rate(c.history),
                            unique_peers_before_selection=len(set(c.history))) for c in clients]
                decisions=[]
                for i,c in enumerate(clients):
                    adaptive=c.controller.begin_round(round_index) if c.controller else None
                    if adaptive is not None:adaptive_decisions[i]=adaptive
                    decisions.append(select_peer(i,scores[i],config.k,
                        policy=adaptive['sampling_policy'] if adaptive is not None else config.policy,
                        rng=streams[i],exploration_probability=adaptive['effective_exploration_probability'] if adaptive is not None else config.exploration_probability,
                        exploration_rng=exploration_streams[i]))
                choices=[((d.selected_peer,),d.selection_branch,d.fallback_reason) for d in decisions]
            for i, probe in enumerate(probes):
                result = probe.measure(round_index, states, scores[i])
                if result is not None:
                    utility_log.write(json.dumps(result)+'\n')
                    utility_evaluations += result['extra_validation_evaluations']
                    utility_seconds += result['runtime_seconds']
            for i,(c,(peers,branch,fallback)) in enumerate(zip(clients,choices)):
                if config.aggregation_rule == 'fixed_self' and len(peers) == 1:
                    aggregate(c.model,states[i],states[peers[0]],config.own_weight)
                else:
                    aggregate_peers(c.model,states[i],[states[peer] for peer in peers],
                                    rule=config.aggregation_rule,own_weight=config.own_weight)
                if grouped:
                    c.history.append(tuple(sorted(peers)))
                    self_weight, peer_weights = aggregation_weights(len(peers),config.aggregation_rule,config.own_weight)
                    details=dict(selected_peers=list(peers),selected_peer_distances=[-scores[i][peer] for peer in peers],
                                 similarity_metric=config.similarity_metric,aggregation_rule=config.aggregation_rule,
                                 self_weight=self_weight,selected_peer_weights=list(peer_weights),
                                 **collaboration_metrics(c.history,config.num_clients-1))
                else:
                    c.history.append(peers[0])
                    details=dict(selected_peer=peers[0],entropy=peer_entropy(c.history,config.num_clients-1),
                                 repetition_rate=repetition_rate(c.history),unique_peers=len(set(c.history)))
                if i in adaptive_decisions:
                    details.update(controller_selection_fields(adaptive_decisions[i]))
                selections.write(json.dumps(dict(round=round_index,client=i,policy=config.policy,
                    selection_branch=branch,fallback_reason=fallback,**details))+'\n')
            after=record(round_index)
            for i,(peers,_,_) in enumerate(choices):
                benefit=before[i]-after[i]
                benefits.append(benefit)
                if grouped:
                    self_weight, peer_weights = aggregation_weights(len(peers),config.aggregation_rule,config.own_weight)
                    peer_details=dict(selected_peers=list(peers),selected_peer_distances=[-scores[i][peer] for peer in peers],
                                      similarity_metric=config.similarity_metric,aggregation_rule=config.aggregation_rule,
                                      self_weight=self_weight,selected_peer_weights=list(peer_weights),
                                      benefit_scope='joint_aggregation')
                else:
                    peer_details=dict(selected_peer=peers[0],selected_peer_distance=-scores[i][peers[0]])
                if i in adaptive_decisions:
                    peer_details.update(controller_selection_fields(adaptive_decisions[i]))
                    controller_record=observe_controller(clients[i].controller,round_index,peers[0],after[i],before[i])
                    controller_record.update(selection_branch=choices[i][1],fallback_reason=choices[i][2])
                    controller_records.append(controller_record)
                    controller_log.write(json.dumps(controller_record)+'\n')
                if probes:
                    probes[i].observe(round_index, peers[0], after[i])
                diagnostics.write(json.dumps(dict(round=round_index,client=i,**peer_details,
                    policy=config.policy,validation_loss_before_aggregation=before[i],
                    validation_loss_after_aggregation=after[i],aggregation_benefit=benefit,
                    **prior[i]))+'\n')
    aggregation_events=config.rounds*config.num_clients
    exchanges=aggregation_events*config.num_collaborators
    benefit_summary = _benefit_summary(benefits)
    counts = {name: benefit_summary[name] for name in ('improved', 'worsened', 'unchanged')}
    summary=dict(partition=config.partition,local_steps=aggregation_events*config.local_steps,logical_model_exchanges=exchanges,
                 aggregation_events=aggregation_events,collaborators_per_event=config.num_collaborators,
                 similarity_metric=config.similarity_metric,aggregation_rule=config.aggregation_rule,
                 estimated_parameter_payload_bytes=exchanges*sum(v.numel()*v.element_size() for v in initial.values()),
                 runtime_seconds=time.perf_counter()-started,
                 additional_validation_seconds=additional_validation_seconds,
                 **benefit_summary)
    if probes:
        summary.update(utility_probe_validation_evaluations=utility_evaluations,
                       utility_probe_seconds=utility_seconds, utility_probe_extra_model_messages=0)
    if config.policy in ADAPTIVE_POLICIES:summary.update(controller_summary(controller_records))
    if 'partition_info' in partition_data:
        summary['partition_info'] = partition_data['partition_info']
    (output/'summary.json').write_text(json.dumps(summary))
    lines=[f'Policy: {config.policy}; clients: {config.num_clients}; rounds: {config.rounds}; exchanges: {exchanges}',
           f'Aggregation events: {aggregation_events}; collaborators per event: {config.num_collaborators}',
           f'Metric: {config.similarity_metric}; averaging rule: {config.aggregation_rule}',
           f'Mean immediate validation benefit: {summary["mean_aggregation_benefit"]:.8f}']
    if 'partition_info' in partition_data:
        info = partition_data['partition_info']
        lines.append(f'Data partition: label_skew; covered classes: {info["covered_classes"]}; missing classes: {info["missing_classes"]}')
    lines.extend(f'{name.capitalize()}: {count} ({100*count/aggregation_events:.1f}%)' for name,count in counts.items())
    lines.extend([f'Runtime: {summary["runtime_seconds"]:.4f} seconds',
                  f'Additional pre-aggregation validation time: {additional_validation_seconds:.4f} seconds',
                  'Benefit = validation loss before minus after averaging. Positive means immediate local improvement.',
                  'For multiple collaborators, benefit describes the joint merge, not individual peer contributions.',
                  'Payload bytes estimate selected model acquisition; discovery is in-memory and no network traffic is measured.',
                  'Unchanged uses absolute tolerance 1e-8. These observations do not establish collapse or long-term benefit.'])
    (output/'summary.txt').write_text('\n'.join(lines)+'\n')
