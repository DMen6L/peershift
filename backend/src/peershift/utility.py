"""Optional offline immediate-action probes; never feed outcomes to a policy."""
from contextlib import contextmanager
import random
import time

import numpy as np
import torch

from .adaptive import AdaptiveController, AdaptiveSettings
from .adaptive_bandit import context_features
from .learning import aggregate_peers, evaluate, make_model


@contextmanager
def isolated_randomness(loader):
    python_state, numpy_state = random.getstate(), np.random.get_state()
    generator = getattr(loader, 'generator', None)
    loader_state = generator.get_state() if generator is not None else None
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        if generator is not None:
            generator.set_state(loader_state)


class UtilityProbe:
    def __init__(self, config, client_id, validation):
        if config.utility_probe_interval <= 0:
            raise ValueError('UtilityProbe requires a positive interval')
        self.config, self.client_id, self.validation = config, client_id, validation
        # Disable intervention while preserving the exact V1 observation math.
        self.monitor = AdaptiveController(AdaptiveSettings.from_training(config), client_id,
                                          config.num_clients, config.num_clients-1)
        self.streak = 0
        with isolated_randomness(validation):
            self.scratch = make_model(config.hidden_size)

    def measure(self, round_index, states, scores):
        decision = self.monitor.begin_round(round_index)
        joint = decision['concentrated'] and decision['no_sufficient_improvement']
        self.streak = self.streak+1 if joint else 0
        cfg, client = self.config, self.client_id
        if round_index < cfg.adaptive_warmup_rounds or round_index % cfg.utility_probe_interval:
            return None
        row = dict(round=round_index, client=client, ready=decision['ready'],
                   concentrated=decision['concentrated'], progress_warning=decision['no_sufficient_improvement'],
                   joint_warning=joint, sustained_warning=self.streak >= cfg.adaptive_patience,
                   warning_streak=self.streak,
                   features=context_features(decision, self.monitor.peers, cfg.num_clients, cfg.k),
                   extra_validation_evaluations=0, extra_model_messages=0,
                   scope='sampled_same_snapshot_immediate_local_validation_alternatives')
        if cfg.k == cfg.num_clients-1:
            return dict(row, status='outside_pool_empty', runtime_seconds=0.)
        started = time.perf_counter()
        ranked = sorted((p for p in range(cfg.num_clients) if p != client), key=lambda p: (-scores[p], p))
        rng = random.Random(f'{cfg.seed}:utility:{client}:{round_index}')
        inside, outside = rng.choice(ranked[:cfg.k]), rng.choice(ranked[cfg.k:])
        losses = []
        with isolated_randomness(self.validation):
            for peer in (inside, outside):
                aggregate_peers(self.scratch, states[client], [states[peer]],
                                rule=cfg.aggregation_rule, own_weight=cfg.own_weight)
                losses.append(evaluate(self.scratch, self.validation)[0])
        return dict(row, status='measured', inside_peer=inside, outside_peer=outside,
                    inside_peer_probability=1/cfg.k, outside_peer_probability=1/(cfg.num_clients-1-cfg.k),
                    inside_validation_loss=losses[0], outside_validation_loss=losses[1],
                    outside_benefit=losses[0]-losses[1], extra_validation_evaluations=2,
                    runtime_seconds=time.perf_counter()-started)

    def observe(self, round_index, selected_peer, loss):
        self.monitor.observe_round(round_index, selected_peer, loss)
