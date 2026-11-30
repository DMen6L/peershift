"""Pure second-round diagnostics: no model training or outcome selection."""
from dataclasses import asdict
import importlib.util
import json
import math
from pathlib import Path

import pytest

pytest.importorskip('torch')
from peershift.training import TrainingConfig

ROOT = Path(__file__).resolve().parents[2]


def analysis():
    spec = importlib.util.spec_from_file_location('second_round_analysis', ROOT/'scripts/analyze_second_round.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture(n=4, k=2, rounds=30, improving=False):
    config = asdict(TrainingConfig(num_clients=n,k=k,rounds=rounds))
    choices = [dict(round=t,client=c,selected_peer=(c+1+t%2)%n) for t in range(rounds) for c in range(n)]
    evaluations = [dict(round=t,client=c,validation_loss=.8**t if improving else 1.,test_accuracy=object(),test_loss=object()) for t in range(rounds) for c in range(n)]
    return config,choices,evaluations


@pytest.mark.parametrize('n,concentrated',[(4,False),(6,True)])
def test_balanced_two_peer_geometry(n,concentrated):
    config,choices,evaluations=fixture(n=n)
    rows=analysis().shadow_trace(config,choices,evaluations)
    assert len(rows)==n*20 and min(r['round'] for r in rows)==10
    assert all(r['entropy']==pytest.approx(math.log(2)/math.log(n-1)) for r in rows)
    assert all(r['concentrated'] is concentrated for r in rows)
    assert sum(r['raw_streak_onset'] for r in rows)==(n if concentrated else 0)


def test_progress_and_initial_test_values_never_fabricate_stagnation():
    config,choices,evaluations=fixture(n=6,improving=True)
    baseline=analysis().shadow_trace(config,choices,evaluations)
    assert all(r['concentrated'] and not r['stagnant'] and not r['joint'] for r in baseline)
    initial=[dict(round=-1,client=c,validation_loss=float('nan'),test_loss=object()) for c in range(6)]
    assert analysis().shadow_trace(config,choices,initial+evaluations)==baseline
    changed=[dict(row,validation_loss=999.) if row['round']==10 else row for row in evaluations]
    changed_rows=analysis().shadow_trace(config,choices,changed)
    assert [r for r in changed_rows if r['round']==10]==[r for r in baseline if r['round']==10]


def test_shadow_streak_onsets_do_not_repeat_or_require_available_pool():
    config,choices,evaluations=fixture(n=6,k=5)
    rows=analysis().shadow_trace(config,choices,evaluations)
    assert sum(r['raw_streak_onset'] for r in rows)==6
    assert {r['round'] for r in rows if r['raw_streak_onset']}=={12}
    assert not any(r['eligible_streak_onset'] for r in rows)
    assert max(r['streak'] for r in rows)==20


def test_driver_rejects_changed_config_before_launch(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    import second_round as driver
    config=tmp_path/'job';config.mkdir();submitted=config/'submitted.toml';submitted.write_text('seed=1\n')
    protocol=dict(driver_sha256=driver.base.digest(Path(driver.__file__)),base_driver_sha256=driver.base.digest(Path(driver.base.__file__)),
        code_source_sha256=driver.code_provenance()['code_source_sha256'],order=[dict(id='job',submitted_sha256=driver.base.digest(submitted))])
    (tmp_path/'protocol.json').write_text(json.dumps(protocol));submitted.write_text('seed=2\n')
    def forbidden(*args,**kwargs):raise AssertionError('must not launch')
    monkeypatch.setattr(driver,'execute',forbidden)
    with pytest.raises(ValueError,match='Submitted config changed'):driver.run(tmp_path)
