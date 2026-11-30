"""Experimental rank-local binary LinUCB; observed validation rewards only."""
from dataclasses import dataclass
from collections import Counter
import math
import random
from copy import deepcopy

import numpy as np

from .adaptive import AdaptiveController

FEATURES = ('bias', 'eligible_fraction', 'pool_fraction', 'entropy', 'progress', 'max_peer_fraction')


def context_features(decision, peers, num_clients, k):
    counts = Counter(peers)
    return [1., (num_clients-1)/(num_clients+9), k/(num_clients-1),
            float(decision['controller_entropy'] or 0.),
            max(-1., min(1., decision['relative_improvement'] or 0.)),
            max(counts.values(), default=0)/max(len(peers), 1)]


@dataclass(frozen=True)
class BanditSettings:
    alpha: float = .1
    epsilon: float = .1
    ridge: float = 1.

    def __post_init__(self):
        for key in ('alpha', 'epsilon', 'ridge'):
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f'bandit_{key} must be finite')
        if self.alpha < 0 or not 0 < self.epsilon <= 1 or self.ridge <= 0:
            raise ValueError('Bandit requires alpha>=0, epsilon in (0,1], ridge>0')


class BanditController(AdaptiveController):
    """Fresh windows, one outside selection, then shared cooldown/reset timing.

    Decisions are made at every ready Normal round, independently of the V1
    warning gate. Forced warmup/cooldown/full-pool rounds do not update either
    arm. This is a distinct method, not an isolated change to the V1 trigger.
    """
    def __init__(self, settings, client_id, num_clients, k, seed=42, bandit_settings=BanditSettings()):
        super().__init__(settings, client_id, num_clients, k)
        self.k = k
        self.bandit_settings = bandit_settings
        self.rng = random.Random(f'{seed}:bandit:{client_id}')
        self.a = np.stack([np.eye(len(FEATURES))*bandit_settings.ridge for _ in range(2)])
        self.b = np.zeros((2, len(FEATURES)))
        self.updates = [0, 0]

    def _joint_warning(self, concentrated, stagnant):
        return False

    def begin_round(self, round_index):
        super().begin_round(round_index)
        row = self._pending
        action = None
        features = None
        probability = 0.
        scores = None
        if row['state_before'] == 'normal' and row['ready'] and self.exploration_available:
            features = context_features(row, self.peers, self.num_clients, self.k)
            x = np.asarray(features)
            scores = []
            for a, b in zip(self.a, self.b):
                solved = np.linalg.solve(a, x)
                scores.append(float(x @ np.linalg.solve(a, b) + self.bandit_settings.alpha*math.sqrt(max(0., x @ solved))))
            winner = int(scores[1] > scores[0])  # ties choose inside
            probability = self.bandit_settings.epsilon/2 + (1-self.bandit_settings.epsilon)*winner
            action = int(self.rng.random() < probability)
            row['reason'] = 'bandit_decision'
            if action:
                self.state = 'exploring'
                self.remaining = 1
                row['transitions'].append(dict(phase='before_selection', from_state='normal',
                    to_state='exploring', reason='bandit_outside_action', effective_round=round_index))
        outside = action == 1
        row.update(controller_version=3, state_for_selection=self.state,
                   sampling_policy='fixed_exploration' if outside else 'top_k',
                   effective_exploration_probability=1. if outside else 0.,
                   bandit_action=action, bandit_features=features, bandit_scores=scores,
                   bandit_outside_probability=probability,
                   branch_probability=(probability if outside else 1-probability),
                   selected_peer_probability=(probability/(self.num_clients-1-self.k) if outside else (1-probability)/self.k),
                   bandit_updates_before=list(self.updates))
        return deepcopy(row)

    def observe_round(self, round_index, selected_peer, validation_loss, *, before_loss):
        if type(before_loss) not in (int, float) or not math.isfinite(before_loss) or before_loss < 0:
            raise ValueError('Bandit requires a finite nonnegative pre-merge validation loss')
        action = self._pending['bandit_action'] if self._pending is not None else None
        features = self._pending['bandit_features'] if self._pending is not None else None
        row = super().observe_round(round_index, selected_peer, validation_loss)
        reward = None
        if action is not None:
            reward = max(-1., min(1., (before_loss-validation_loss)/max(abs(before_loss), 1e-12)))
            x = np.asarray(features)
            self.a[action] += np.outer(x, x)
            self.b[action] += reward*x
            self.updates[action] += 1
        row.update(bandit_reward=reward, bandit_updates_after=list(self.updates),
                   reward_scope='observed_chosen_merge_relative_local_validation_gain')
        return row
