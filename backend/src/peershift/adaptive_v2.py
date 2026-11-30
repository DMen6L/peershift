"""Untuned trigger-margin variant; V1 retains its own unchanged controller."""
from dataclasses import dataclass, fields
import math

from .adaptive import AdaptiveController

ADAPTIVE_POLICIES = ('adaptive', 'adaptive_v2')


@dataclass(frozen=True)
class AdaptiveV2Settings:
    min_probability: float = .25
    max_probability: float = .75
    min_rounds: int = 2
    max_rounds: int = 5

    def __post_init__(self):
        for key in ('min_probability', 'max_probability'):
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f'adaptive_v2_{key} must be finite and in (0,1]')
        for key in ('min_rounds', 'max_rounds'):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f'adaptive_v2_{key} must be a positive integer')
        if self.min_probability > self.max_probability or self.min_rounds > self.max_rounds:
            raise ValueError('Adaptive V2 minimum must not exceed maximum')

    @classmethod
    def from_training(cls, config):
        return cls(**{f.name: getattr(config, 'adaptive_v2_'+f.name) for f in fields(cls)})


class AdaptiveV2Controller(AdaptiveController):
    """Share V1 gating/timing, override only episode intensity and V2 telemetry."""
    def __init__(self, settings, client_id, num_clients, k, v2_settings=AdaptiveV2Settings()):
        super().__init__(settings, client_id, num_clients, k)
        self.v2_settings = v2_settings
        self.episode = None
        self.episode_count = 0
        self.followup_losses = []

    def begin_round(self, round_index):
        decision = super().begin_round(round_index)
        if decision['state_before'] == 'normal' and decision['state_for_selection'] == 'exploring':
            cfg, bounds = self.settings, self.v2_settings
            clip = lambda value: min(1., max(0., value))
            entropy_margin = clip((cfg.entropy_threshold-decision['controller_entropy'])/max(cfg.entropy_threshold, .01))
            progress_margin = clip((cfg.min_relative_improvement-decision['relative_improvement'])/max(cfg.min_relative_improvement, .01))
            score = (entropy_margin+progress_margin)/2
            probability = bounds.min_probability+(bounds.max_probability-bounds.min_probability)*score
            duration = bounds.min_rounds+math.floor((bounds.max_rounds-bounds.min_rounds)*score+.5)
            self.remaining = duration
            self.episode_count += 1
            self.followup_losses = []
            self.episode = dict(id=self.episode_count, trigger_round=round_index,
                entropy_margin=entropy_margin, progress_margin=progress_margin, trigger_margin_score=score,
                exploration_probability=probability, planned_rounds=duration,
                baseline_validation_mean=decision['recent_loss_mean'])
        self._pending['controller_version'] = 2
        self._pending['episode'] = dict(self.episode) if self.episode else None
        self._pending['state_rounds_remaining'] = self.remaining
        if decision['state_for_selection'] == 'exploring':
            self._pending['effective_exploration_probability'] = self.episode['exploration_probability']
        return {**self._pending, 'episode': dict(self.episode) if self.episode else None,
                'transitions': [dict(row) for row in self._pending['transitions']]}

    def observe_round(self, round_index, selected_peer, validation_loss):
        record = super().observe_round(round_index, selected_peer, validation_loss)
        if record['state_for_selection'] == 'exploring' and record['next_state'] == 'cooldown':
            record['episode']['exploration_end_validation_loss'] = float(validation_loss)
            record['episode']['exploration_end_round'] = round_index
        if record['state_for_selection'] == 'cooldown':
            self.followup_losses.append(float(validation_loss))
            if record['next_state'] == 'normal':
                record['episode']['cooldown_validation_mean'] = sum(value/len(self.followup_losses) for value in self.followup_losses)
                record['episode']['cooldown_end_round'] = round_index
                record['episode']['followup_observations'] = len(self.followup_losses)
                self.episode = None
                self.followup_losses = []
        return record
