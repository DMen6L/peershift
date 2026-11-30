"""Deterministic, local rule-based exploration; thresholds are untuned heuristics."""
from collections import Counter, deque
from dataclasses import dataclass, fields
import math

from .detector import peer_entropy

ADAPTIVE_POLICIES = ('adaptive', 'adaptive_v2', 'adaptive_bandit')


@dataclass(frozen=True)
class AdaptiveSettings:
    history_window: int = 10
    loss_window: int = 6
    warmup_rounds: int = 10
    patience: int = 3
    entropy_threshold: float = .5
    min_relative_improvement: float = .01
    exploration_probability: float = .5
    exploration_rounds: int = 3
    cooldown_rounds: int = 5

    def __post_init__(self):
        for name in ('history_window','loss_window','patience','exploration_rounds','cooldown_rounds'):
            if type(getattr(self,name)) is not int or getattr(self,name)<1:
                raise ValueError(f'adaptive_{name} must be a positive integer')
        if self.history_window<2 or self.loss_window<4 or self.loss_window%2:
            raise ValueError('Adaptive history window must be >=2; loss window must be even and >=4')
        if type(self.warmup_rounds) is not int or self.warmup_rounds<0:
            raise ValueError('adaptive_warmup_rounds must be a nonnegative integer')
        for name in ('entropy_threshold','min_relative_improvement','exploration_probability'):
            value=getattr(self,name)
            if type(value) not in (int,float) or not math.isfinite(value) or not 0<=value<=1:
                raise ValueError(f'adaptive_{name} must be finite and in 0..1')
        if self.exploration_probability==0:
            raise ValueError('adaptive_exploration_probability must be positive')

    @classmethod
    def from_training(cls, config):
        return cls(**{field.name:getattr(config,'adaptive_'+field.name) for field in fields(cls)})


class AdaptiveController:
    """One begin/observe pair per round; only completed local observations enter decisions."""
    def __init__(self, settings, client_id, num_clients, k):
        if (type(num_clients) is not int or num_clients<2 or type(client_id) is not int
                or not 0<=client_id<num_clients or type(k) is not int or not 1<=k<num_clients):
            raise ValueError('Invalid adaptive client, peer count or K')
        self.settings=settings
        self.client_id,self.num_clients=client_id,num_clients
        self.exploration_available=k<num_clients-1
        self.peers=deque(maxlen=settings.history_window)
        self.losses=deque(maxlen=settings.loss_window)
        self.state='normal'
        self.remaining=0
        self.warning_streak=0
        self.fresh_observations=0
        self.next_round=0
        self._pending=None

    def _joint_warning(self, concentrated, stagnant):
        return concentrated and stagnant

    def begin_round(self, round_index):
        if type(round_index) is not int or round_index!=self.next_round or self._pending is not None:
            raise ValueError('Adaptive rounds require one ordered begin/observe pair')
        cfg=self.settings
        ready=(len(self.peers)==cfg.history_window and len(self.losses)==cfg.loss_window
               and self.fresh_observations>=cfg.warmup_rounds)
        entropy=None
        if self.peers:
            entropy=min(1.,max(0.,peer_entropy(self.peers,min(self.num_clients-1,cfg.history_window))))
        old_mean=recent_mean=improvement=None
        if len(self.losses)==cfg.loss_window:
            half=cfg.loss_window//2
            values=list(self.losses)
            old_mean=sum(value/half for value in values[:half])
            recent_mean=sum(value/half for value in values[half:])
            improvement=(old_mean-recent_mean)/max(abs(old_mean),1e-12)
            if not math.isfinite(improvement):
                raise ValueError('Nonfinite adaptive improvement statistic')
        concentrated=ready and entropy<=cfg.entropy_threshold
        stagnant=ready and improvement<=cfg.min_relative_improvement
        state_before=self.state
        transitions=[]
        if self.state=='normal':
            if not self.exploration_available:
                self.warning_streak=0
                reason='outside_top_k_pool_empty'
            elif not ready:
                self.warning_streak=0
                reason='insufficient_history'
            elif self._joint_warning(concentrated, stagnant):
                self.warning_streak+=1
                reason='joint_warning_pending'
            else:
                self.warning_streak=0
                reason='signals_not_joint'
            streak=self.warning_streak
            if self.warning_streak>=cfg.patience:
                self.state='exploring'
                self.remaining=cfg.exploration_rounds
                self.warning_streak=0
                reason='persistent_joint_warning'
                transitions.append(dict(phase='before_selection',from_state='normal',to_state='exploring',
                                        reason=reason,effective_round=round_index))
        else:
            streak=0
            reason='exploration_period' if self.state=='exploring' else 'cooldown_period'
        probability=cfg.exploration_probability if self.state=='exploring' else 0.
        self._pending=dict(round=round_index,client=self.client_id,state_before=state_before,
            state_for_selection=self.state,effective_exploration_probability=probability,
            sampling_policy='fixed_exploration' if self.state=='exploring' else 'top_k',
            warning_streak=streak,exploration_available=self.exploration_available,
            history_count=len(self.peers),loss_count=len(self.losses),fresh_observations=self.fresh_observations,
            controller_entropy=entropy,old_loss_mean=old_mean,recent_loss_mean=recent_mean,
            relative_improvement=improvement,concentrated=bool(concentrated),
            no_sufficient_improvement=bool(stagnant),ready=ready,reason=reason,transitions=transitions)
        # Do not expose mutable pending state to callers.
        return {**self._pending,'transitions':[dict(row) for row in transitions]}

    def observe_round(self, round_index, selected_peer, validation_loss):
        if (type(round_index) is not int or self._pending is None
                or round_index!=self.next_round):
            raise ValueError('Adaptive observation requires its pending round')
        if (type(selected_peer) is not int or not 0<=selected_peer<self.num_clients
                or selected_peer==self.client_id):
            raise ValueError('Invalid adaptive selected peer')
        if type(validation_loss) not in (int,float) or not math.isfinite(validation_loss):
            raise ValueError('Adaptive validation loss must be finite')
        self.peers.append(selected_peer)
        self.losses.append(float(validation_loss))
        self.fresh_observations+=1
        record=self._pending
        if self.state in ('exploring','cooldown'):
            self.remaining-=1
            if self.remaining==0:
                previous=self.state
                if previous=='exploring':
                    self.state='cooldown'
                    self.remaining=self.settings.cooldown_rounds
                    self.peers.clear();self.losses.clear()
                    self.fresh_observations=0
                    self.warning_streak=0
                else:
                    self.state='normal'
                record['transitions'].append(dict(phase='after_observation',from_state=previous,to_state=self.state,
                    reason='exploration_complete' if previous=='exploring' else 'cooldown_complete',effective_round=round_index+1))
        record.update(selected_peer=selected_peer,validation_loss_after_aggregation=float(validation_loss),next_state=self.state)
        self._pending=None
        self.next_round+=1
        return record


def controller_selection_fields(decision):
    return dict(controller_state=decision['state_for_selection'],
                effective_exploration_probability=decision['effective_exploration_probability'])


def controller_summary(records):
    states=Counter(record['state_for_selection'] for record in records)
    summary = dict(controller_triggers=sum(transition['to_state']=='exploring'
                    for record in records for transition in record['transitions']),
                controller_rounds_by_state={state:states[state] for state in ('normal','exploring','cooldown')},
                outside_pool_selections=sum(record['selection_branch']=='exploration' for record in records))
    if any(record.get('controller_version') == 3 for record in records):
        rewards = [row['bandit_reward'] for row in records if row.get('bandit_reward') is not None]
        summary.update(controller_version=3, bandit_updates=len(rewards),
                       mean_bandit_reward=sum(rewards)/len(rewards) if rewards else None)
    if any(record.get('controller_version') == 2 for record in records):
        episodes = {}
        for record in records:
            episode = record.get('episode')
            if not episode:
                continue
            key = (record['client'], episode['id'])
            entry = episodes.setdefault(key, dict(client=record['client'], outside_pool_selections=0,
                observed_exploration_rounds=0, observed_cooldown_rounds=0, exploration_complete=False, followup_complete=False))
            entry.update(episode)
            if record['state_for_selection'] == 'exploring':
                entry['observed_exploration_rounds'] += 1
                entry['outside_pool_selections'] += record['selection_branch'] == 'exploration'
            if record['state_for_selection'] == 'cooldown':
                entry['observed_cooldown_rounds'] += 1
            entry['exploration_complete'] |= 'exploration_end_round' in episode
            entry['followup_complete'] |= 'cooldown_end_round' in episode
        for entry in episodes.values():
            entry['status'] = 'completed' if entry['followup_complete'] else 'cooldown_truncated' if entry['exploration_complete'] else 'exploration_truncated'
        summary.update(controller_version=2, controller_episodes=list(episodes.values()))
    return summary
