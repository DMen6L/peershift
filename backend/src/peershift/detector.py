from collections import Counter
from dataclasses import dataclass
from math import isfinite, log


def peer_entropy(history, total_peers):
    if not history or total_peers <= 1:
        return 0.0

    counts = Counter(history)
    total = len(history)

    entropy = -sum((count / total) * log(count / total) for count in counts.values())

    return entropy / log(total_peers)


def repetition_rate(history):
    if len(history) < 2:
        return 0.0

    repeated = sum(history[i] == history[i - 1] for i in range(1, len(history)))

    return repeated / (len(history) - 1)


def _positive_int(name, value):
    if type(value) is not int or value < 1:
        raise ValueError(f'{name} must be a positive integer')


def _eligible_peers(total_peers):
    if type(total_peers) is not int or total_peers < 2:
        raise ValueError('total_peers must be at least 2')


def _finite_number(name, value, low, high=None):
    if type(value) is bool or type(value) not in (int, float) or not isfinite(value) or value < low or (high is not None and value > high):
        raise ValueError(f'{name} must be finite and within range')


def _validated_losses(losses):
    losses = list(losses)
    for value in losses:
        if type(value) is bool or type(value) not in (int, float) or not isfinite(value):
            raise ValueError('Validation losses must be finite numbers')
    return losses


def _selection_entropy(history, total_peers):
    if not history:
        return 0.0
    multi_peer = isinstance(history[0], (tuple, list, set))
    if any(isinstance(item, (tuple, list, set)) != multi_peer for item in history):
        raise ValueError('Collaboration history mixes single peers and peer sets')
    if multi_peer:
        return collaboration_metrics(history, total_peers)['peer_selection_entropy']
    if not all(type(peer) is int and peer >= 0 for peer in history):
        raise ValueError('Collaboration history must contain peer ids')
    return peer_entropy(history, total_peers)


def _plateau_trace(losses, window, min_improvement, patience, warmup):
    """Standing windows count only after warmup and reset when loss improves."""
    streak = 0
    improvement = None
    for end in range(len(losses)):
        if end + 1 < max(window, warmup):
            continue
        improvement = losses[end - window + 1] - losses[end]
        streak = 0 if improvement >= min_improvement else streak + 1
    return streak >= patience, streak, improvement


def validation_plateau(losses, *, window, min_improvement, patience, warmup):
    """True when validation loss fails to improve for patience consecutive windows."""
    _positive_int('window', window)
    _positive_int('patience', patience)
    _positive_int('warmup', warmup)
    if window < 2:
        raise ValueError('window must cover a start and an end')
    _finite_number('min_improvement', min_improvement, 0)
    detected, _, _ = _plateau_trace(_validated_losses(losses), window, min_improvement, patience, warmup)
    return detected


def collaboration_concentrated(history, total_peers, *, max_entropy, min_history):
    """True when a long enough history has normalized entropy at or below max_entropy."""
    _eligible_peers(total_peers)
    _positive_int('min_history', min_history)
    _finite_number('max_entropy', max_entropy, 0, 1)
    history = list(history)
    entropy = _selection_entropy(history, total_peers)
    return len(history) >= min_history and entropy <= max_entropy


@dataclass(frozen=True)
class CollapseWarning:
    warning: bool
    plateau: bool
    concentrated: bool
    standing_windows: int
    window_improvement: float | None
    entropy: float
    history_length: int


def collapse_warning(losses, history, total_peers, *, window, min_improvement, patience, warmup, max_entropy, min_history):
    """Warn only when a validation plateau and narrow collaboration both persist.

    Either signal alone leaves warning false. A later improving window clears the plateau.
    """
    losses = _validated_losses(losses)
    history = list(history)
    _positive_int('window', window)
    _positive_int('patience', patience)
    _positive_int('warmup', warmup)
    _eligible_peers(total_peers)
    _positive_int('min_history', min_history)
    if window < 2:
        raise ValueError('window must cover a start and an end')
    _finite_number('min_improvement', min_improvement, 0)
    _finite_number('max_entropy', max_entropy, 0, 1)
    plateau, streak, improvement = _plateau_trace(losses, window, min_improvement, patience, warmup)
    entropy = _selection_entropy(history, total_peers)
    concentrated = len(history) >= min_history and entropy <= max_entropy
    return CollapseWarning(
        warning=plateau and concentrated,
        plateau=plateau,
        concentrated=concentrated,
        standing_windows=streak,
        window_improvement=improvement,
        entropy=entropy,
        history_length=len(history),
    )


def collaboration_metrics(history, total_peers):
    """Multi-peer histories contain one canonical peer set per round.

    Entropy counts individual selections; repetition compares entire peer sets.
    A repeated multi-peer set can have nonzero entropy without exploring.
    """
    rounds = [tuple(sorted(set(peers))) for peers in history]
    selections = [peer for peers in rounds for peer in peers]
    return dict(history_rounds=len(rounds),
                peer_selection_entropy=peer_entropy(selections, total_peers),
                adjacent_peer_set_repetition_rate=repetition_rate(rounds),
                unique_collaborators=len(set(selections)))
