import math

import pytest

from peershift.detector import (
    collaboration_concentrated, collapse_warning, repetition_rate, validation_plateau,
)


RULES = dict(window=3, min_improvement=0.01, patience=2, warmup=3, max_entropy=0.5, min_history=4)


def warning(losses, history, **overrides):
    settings = {**RULES, **overrides}
    return collapse_warning(losses, history, 9, **settings)


def test_falling_loss_with_narrow_peers_stays_quiet():
    status = warning([1.20, 1.05, 0.90, 0.70, 0.50], [7, 7, 7, 7, 7])
    assert status.plateau is False
    assert status.concentrated is True
    assert status.warning is False


def test_plateau_with_diverse_peers_stays_quiet():
    status = warning([0.90, 0.90, 0.899, 0.898, 0.897], [0, 1, 2, 3, 4])
    assert status.plateau is True
    assert status.concentrated is False
    assert status.warning is False
    assert status.standing_windows >= 2


def test_plateau_and_narrow_peers_warn():
    losses = [1.20, 1.05, 0.90]
    assert warning(losses, [7, 7, 7, 7]).plateau is False
    one_standing = warning([1.20, 1.05, 0.90, 0.895, 0.892], [7, 7, 7, 7, 7])
    assert one_standing.plateau is False and one_standing.standing_windows == 1
    status = warning([1.20, 1.05, 0.90, 0.895, 0.892, 0.891], [7, 7, 7, 7, 7, 7])
    assert status.plateau is True
    assert status.concentrated is True
    assert status.warning is True
    assert status.standing_windows == 2
    assert status.window_improvement == pytest.approx(0.004)


def test_one_flat_step_inside_a_decline_does_not_warn():
    status = warning([1.00, 0.80, 0.60, 0.598, 0.597, 0.30], [7, 7, 7, 7, 7, 7])
    assert status.standing_windows == 0
    assert status.plateau is False
    assert status.warning is False


def test_improvement_after_a_warning_clears_it():
    stalled = [0.90, 0.90, 0.899, 0.898, 0.897]
    assert warning(stalled, [7, 7, 7, 7, 7]).warning is True
    recovered = warning(stalled + [0.40], [7, 7, 7, 7, 7, 7])
    assert recovered.plateau is False
    assert recovered.standing_windows == 0
    assert recovered.warning is False
    assert recovered.concentrated is True


def test_two_peer_cycle_is_concentrated_without_consecutive_repeats():
    history = [0, 1, 0, 1]
    assert repetition_rate(history) == 0
    assert collaboration_concentrated(history, 9, max_entropy=0.5, min_history=4) is True


def test_short_or_warmup_history_does_not_fire():
    assert collaboration_concentrated([7, 7, 7], 9, max_entropy=0.5, min_history=4) is False
    assert validation_plateau([0.5, 0.5, 0.5, 0.5, 0.5], window=3, min_improvement=0.01, patience=1, warmup=6) is False
    assert validation_plateau([0.5, 0.5, 0.5, 0.5, 0.5, 0.5], window=3, min_improvement=0.01, patience=1, warmup=6) is True


def test_exact_minimum_improvement_is_still_learning():
    assert validation_plateau([0.50, 0.40, 0.49], window=3, min_improvement=0.01, patience=1, warmup=3) is False


def test_repeated_peer_set_counts_individual_selections():
    history = [(1, 2), (1, 2), (1, 2), (1, 2)]
    assert collaboration_concentrated(history, 9, max_entropy=0.5, min_history=4) is True
    status = warning([0.9, 0.9, 0.899, 0.898, 0.897], history + [(1, 2)])
    assert status.warning is True


@pytest.mark.parametrize('kwargs', [
    dict(window=1),
    dict(window=True),
    dict(patience=0),
    dict(warmup=0),
    dict(min_improvement=-0.01),
    dict(min_improvement=float('nan')),
    dict(max_entropy=1.1),
    dict(max_entropy=True),
    dict(min_history=0),
])
def test_invalid_detector_settings(kwargs):
    with pytest.raises(ValueError):
        warning([1.0, 0.9, 0.8], [1, 2, 3, 4], **kwargs)


@pytest.mark.parametrize('losses,history', [
    ([1.0, float('nan'), 0.8], [1, 1, 1, 1]),
    ([1.0, True, 0.8], [1, 1, 1, 1]),
    ([1.0, 0.9, 0.8], [1, (2,), 1, 1]),
    ([1.0, 0.9, 0.8], ['1', '1', '1', '1']),
])
def test_invalid_observations(losses, history):
    with pytest.raises(ValueError):
        warning(losses, history)


def test_entropy_matches_normalized_definition():
    status = warning([1.2, 1.0, 0.8, 0.6], [0, 1, 0, 1])
    assert status.entropy == pytest.approx(math.log(2) / math.log(9))
    assert status.history_length == 4
