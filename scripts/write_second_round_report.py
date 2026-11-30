"""Render the validation-only Second Round diagnostic; no parameter selection."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as stats


def read(path):return list(csv.DictReader(path.open()))
def f(row,key):return float(row[key])
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',*['| '+' | '.join(str(v) for v in row)+' |' for row in rows]])

def render(root,derived,path):
    p=json.loads((derived/'protocol.json').read_text());audit=json.loads((derived/'audit.json').read_text())
    points=read(derived/'per_run.csv');agg=read(derived/'aggregate.csv');shadows=read(derived/'baseline_shadow.csv');deltas=read(derived/'validation_deltas.csv')
    cases=[tuple(c) for c in p['cases']];datasets=list(p['datasets']);seeds=p['seeds']
    exposure=[];live=[];validation=[];geometry=[]
    for dataset in datasets:
        for n,k in cases:
            s=[v for v in shadows if (v['dataset'],int(v['num_clients']),int(v['k']))==(dataset,n,k)]
            ready=sum(int(v['ready']) for v in s)
            a={policy:next(v for v in agg if (v['dataset'],int(v['num_clients']),int(v['k']),v['policy'])==(dataset,n,k,policy)) for policy in ('top_k','adaptive','adaptive_v2')}
            selected={policy:[v for v in points if (v['dataset'],int(v['num_clients']),int(v['k']),v['policy'])==(dataset,n,k,policy)] for policy in ('adaptive','adaptive_v2')}
            rate=lambda field:100*sum(int(v[field]) for v in s)/ready
            exposure.append([dataset,f'{n}/{k}',f'{math.log(k)/math.log(n-1):.3f}',ready,
                f'{rate("concentrated"):.1f}%',f'{rate("stagnant"):.1f}%',f'{rate("joint"):.1f}%',
                sum(int(v['eligible_streak_onsets']) for v in s),
                f'{a["adaptive"]["triggered_jobs"]}/3',f'{a["adaptive_v2"]["triggered_jobs"]}/3',
                f'{sum(int(v["outside_choices"]) for v in selected["adaptive"])}/{sum(int(v["outside_choices"]) for v in selected["adaptive_v2"])}'])
            for policy in ('adaptive','adaptive_v2'):
                values=selected[policy]
                live.append([dataset,f'{n}/{k}',policy,sum(int(v['ready_normal']) for v in values),sum(int(v['not_ready_normal']) for v in values),sum(int(v['non_normal']) for v in values),
                    sum(int(v['concentration_only']) for v in values),sum(int(v['plateau_only']) for v in values),sum(int(v['joint']) for v in values),sum(int(v['neither']) for v in values),sum(int(v['triggers']) for v in values)])
            def paired(policy):
                values=sorted([v for v in deltas if (v['dataset'],int(v['num_clients']),int(v['k']),v['policy'])==(dataset,n,k,policy)],key=lambda v:int(v['seed']))
                x=[f(v,'validation_loss_delta') for v in values]
                return f'{stats.mean(x):+.4f} ± {stats.stdev(x):.4f} ('+', '.join(f'{v:+.4f}' for v in x)+')'
            validation.append([dataset,f'{n}/{k}',f'{f(a["top_k"],"final_validation_loss_mean"):.4f}',paired('adaptive'),paired('adaptive_v2'),paired('random')])
        n4={int(v['seed']):v for v in shadows if v['dataset']==dataset and int(v['num_clients'])==4 and int(v['k'])==2}
        n6={int(v['seed']):v for v in shadows if v['dataset']==dataset and int(v['num_clients'])==6 and int(v['k'])==2}
        diffs=[100*(int(n6[s]['concentrated'])/int(n6[s]['ready'])-int(n4[s]['concentrated'])/int(n4[s]['ready'])) for s in seeds]
        geometry.append([dataset,*[f'{v:+.2f}' for v in diffs],f'{stats.mean(diffs):+.2f}'])
    activated={policy:sum(int(v['triggers'])>0 for v in points if v['policy']==policy) for policy in ('adaptive','adaptive_v2')}
    outside={policy:sum(int(v['outside_choices']) for v in points if v['policy']==policy) for policy in ('adaptive','adaptive_v2')}
    total_wall=sum(f(v,'launcher_seconds') for v in points)
    k2_rates={n:[100*sum(int(v['concentrated']) for v in shadows if v['dataset']==dataset and int(v['num_clients'])==n and int(v['k'])==2)/sum(int(v['ready']) for v in shadows if v['dataset']==dataset and int(v['num_clients'])==n and int(v['k'])==2) for dataset in datasets] for n in (4,6)}
    archive=root.with_suffix('.tar.gz')
    archive_note=f"- Portable raw archive: [`{archive.name}`](../../backend/runs/{archive.name}), {archive.stat().st_size:,} bytes; SHA256 `{hashlib.sha256(archive.read_bytes()).hexdigest()}`. The adjacent `.sha256` file records the digest. Dataset caches are separate. The archive is also ignored by Git.\n" if archive.is_file() else ''
    text=f'''# Second Round — differentiating client count and Top-K size

Date: {p['created_utc']}. **Controller-exposure diagnostic; no threshold tuning or held-out-accuracy ranking.**

## Summary

- **{len(points)}/{p['job_count']} real MPI jobs completed**, using the unchanged First Round learning engine and controller defaults. No application/algorithm update was needed for these settings.
- All three datasets were examined under label-skew with fresh seeds **{seeds}**. Cases: **{cases}** (N/K). Top-K, V1 and V2 ran in every case; one random reference ran per dataset/seed/N and is reused across K comparisons.
- V1 activated in **{activated['adaptive']}/63** jobs and V2 in **{activated['adaptive_v2']}/63**. Actual exploration-branch peer selections totalled **{outside['adaptive']}** and **{outside['adaptive_v2']}**, respectively.
- All **{audit['full_pool_controls']}** full-pool negative controls passed: V1/V2 made no intervention and matched Top-K's selected peers, validation trajectory and final model tensors exactly.
- This diagnostic tests which settings expose the implemented warning conditions. It supplies **no ground-truth harmful-collapse labels** and does not establish a best controller.

## What the results mean

The differentiating test worked: K=2 produced concentration warnings in **{min(k2_rates[4]):.1f}–{max(k2_rates[4]):.1f}%** of ready Top-K shadow checks with four clients, versus **{min(k2_rates[6]):.1f}–{max(k2_rates[6]):.1f}%** with six, across the three datasets. Both controllers activated in all nine N6/K2 jobs. A fixed entropy threshold therefore has substantial sensitivity to the eligible peer population and pool geometry. These observations do not establish that the extra warnings are correct harmful-collapse detections.

Learning outcomes changed with the pool. At **N6/K1**, both adaptive variants had lower mean final local validation loss than Top-K on all three datasets, with mixed seed-level KMNIST outcomes. At **N6/K2**, both had higher mean loss on all three datasets. With four clients/K1, Fashion-MNIST and KMNIST also show that concentrated collaboration can outperform the tested exploration. Concentration plus a short progress warning is therefore insufficient to guarantee a useful intervention.

V2 selected outside the pool **{outside['adaptive_v2']}** times versus V1's **{outside['adaptive']}**, but showed no consistent validation advantage. Keep both variants available; these data do not justify promoting V2 as an improvement. Some triggered episodes made no outside selection before the run ended or their random exploration draw chose the normal branch, so activation and actual intervention must remain distinct.

![Validation comparison](second_round/validation_effects.png)

The immediate outcome is a working differentiating diagnostic rather than an algorithm change. A useful next experiment would branch from the **same pre-trigger model/data/RNG checkpoint**, compare intervention against continuing Top-K for a fixed horizon, and record validation gain or harm. That would test whether a warning identifies a useful action. A separate, preregistered entropy-calibration comparison could test topology sensitivity while preserving V1/V2 and keeping held-out outcomes out of tuning. More independent seeds are needed before any broad performance claim.

## What changed, and what stayed fixed

Only client count and Top-K pool size vary within this round. The three seeds are new relative to First Round; all cases within a seed/N use identical initial weights, train/controller-validation/test indices and minibatch generators. Within N, all policy/K cells use the same pooled samples. N=6 adds clients and therefore increases total training data, work, label mix and peer information; cross-N quality changes are **not** a pure network-size causal effect.

The unchanged profile is 60 rounds, 2 local steps/client/round, batch16, hidden32 MLP, lr0.05, train128/validation64 per client, one actual collaborator, uniform self-plus-peer averaging and summed tensor-L2 similarity. Label-skew assigns four labels/client. Full-model discovery is dense. No training, detector or V2 bounds were adjusted after observing results. The six-rank timing pilot is excluded from all tables.

Source fingerprint: `{p['code_source_sha256']}` (same as First Round). Both drivers and every submitted config were hashed before execution. Raw dataset SHA256s were checked before and after the matrix. Software verification and analysis audits are described below.

Three seeds are diagnostic replications, not a powered learning trial. Clients and rolling windows are correlated observations. Rates below describe recorded exposure; their many windows are not independent statistical replications.

## Fixed-pool reference versus observed signals

For a **fixed** uniformly sampled K-peer pool, population normalized entropy is `log(K)/log(N−1)`. This is **not expected finite-window entropy**, and dynamic Top-K membership can expose more peers than K over time. The observed shadow history always uses the actual last ten choices.

At K=2 the reference changes from **0.631 (N4)** to **0.431 (N6)**, crossing the unchanged concentration threshold of 0.5. The table quantifies that structural sensitivity without calling either topology harmful.

![Signal exposure](second_round/signal_exposure.png)

The following are **non-intervening shadow diagnostics on actual Top-K trajectories**: at round t, only completed selections/losses through t−1 enter ten-choice/six-loss windows. Initial round−1 loss is excluded. No shadow interventions, cooldown or window resets occur. A qualifying joint-warning streak is counted once when length first reaches patience3; it is an opportunity in this fixed trajectory, **not a prediction of the adaptive policy's later trajectory**. Unavailable outside pools cannot produce eligible opportunities.

{table(['Dataset','N/K','Fixed-pool H','Ready checks (3 seeds)','Concentrated','Progress warning','Joint','Eligible streak onsets','V1 jobs active','V2 jobs active','V1/V2 outside choices'],exposure)}

Ready shadow counts are 600 for each N4 case and 900 for each N6 case (three seeds × clients × 50 post-warmup decisions). Both signals are required; high concentration alone does not force exploration. Progress warning means relative validation improvement ≤1%, including worsening or zero-loss convergence; it is not proof of a harmful plateau. “Outside choices” counts the actual exploration branch, not merely the Exploring state. Random is not assigned this branch and its K is unused.

### Observed K=2 concentration-rate contrast

Values are **N6 minus N4 percentage points**, calculated within each fresh seed from shadow exposure, then averaged. This is a structural/operational contrast with data/work confounds, not a causal accuracy claim.

{table(['Dataset',*[f'Seed {s}' for s in seeds],'Mean difference pp'],geometry)}

## Live controller behavior and exclusions

![Live activation](second_round/live_activation.png)

Live controller windows reset after Exploring and gather fresh observations during Cooldown, so their ready-check denominators differ from the non-intervening shadow. The table preserves all exclusions. Ready, unready-Normal and non-Normal counts sum to all client-rounds for each live policy/case. The four ready-state signal categories sum to Ready; a trigger requires three consecutive joint warnings and an available outside pool.

{table(['Dataset','N/K','Policy','Ready Normal','Unready Normal','Non-Normal','Concentration only','Progress warning only','Joint','Neither','Triggers'],live)}

State classification here uses `state_before`: the trigger selection begins in Normal and switches to Exploring before peer selection. Exploring/Cooldown occupancy and frozen V2 episodes remain available in [controller transitions](second_round/live_transitions.json) and raw traces. Baselines have no live controller records; their zero counters mean “not running,” not evidence of a negative detection.

## Validation outcomes, not held-out model selection

The existing engine still writes test metrics for reproducibility, but **this analysis does not access or summarize test accuracy/loss**. The table uses only local controller-validation losses. Lower loss is better; a negative difference favours the displayed policy for this observed local validation metric. Within N/K, paired differences compare identical data and budgets. Across N, class mix and information differ. These observations are not estimates of causal collapse recovery.

Each delta is **mean ± sample SD across three seeds**, followed by the three individual seed differences in ascending seed order. No significance tests or confidence claims are made. The same random reference is reused across K within N; repeated appearances are not additional independent random runs.

{table(['Dataset','N/K','Top-K mean loss','V1 − Top-K','V2 − Top-K','Random − Top-K (reused)'],validation)}

## Controls, costs and interpretation limits

- K=N−1 full-pool cases cannot explore outside the pool. {audit['full_pool_controls']} exact V1/V2 controls passed, including final model-tensor equality; random has the same marginal uniform distribution there but different candidate ordering can give different seeded choices.
- Every N4 job used 480 local steps, 240 model contributions and 720 discovery sends; N6 used 720 steps, 360 contributions and 1,800 sends. Model payload retransmissions were zero. Policy comparisons within N match work; N4 and N6 totals do not.
- The sum of observed MPI launcher durations was **{total_wall:.1f} seconds ({total_wall/60:.2f} minutes)**. Startup/cache/OS effects remain; this is single-host MPI and does not measure network wire overhead or multi-host behavior.
- Label-skew pooled class frequencies and image assignments change with N. Top-K candidate membership also changes during learning. The fixed-pool reference alone therefore cannot determine measured gate exposure or validation outcomes.
- Warning exposure is not detector accuracy. A plateau may reflect convergence, model/data limits or validation noise; concentration may be useful specialization. No real precision/recall is claimed.

## Verification

Independent tester checks before the matrix passed: **287 backend tests** in the standard suite and **287 in the strict learning/MPI suite (no skips)**, plus **14 frontend Node tests**. A fresh selection-simulator CLI run and a second process produced the same 1,000 eligible selections. Five focused diagnostic regression tests cover entropy geometry, historical-only validation windows, warning streaks/unavailable pools and frozen-config tamper rejection. The final results audit checks all 207 complete jobs, within-N data/initialization pairing, validation trajectories and 36 exact full-pool controls. No controller, learning or frontend code was changed for Second Round.

The main agent completed a separate raw-data recomputation: 2,637 artifact digests, 63,720 selections, 16,200 shadow decisions, 38,880 live controller records, 189 paired differences, 69 aggregate cells and 36 exact full-pool controls passed. First-trigger timings also match the paired Top-K shadow before interventions change trajectories; see [main-agent provenance](second_round/verification.json). After the earlier usage-limit interruption, the **independent tester also completed the final numeric audit: PASS**, including all 207 validation means, 69 aggregates, 189 differences, shadow/live cross-tabs, 36 exact controls, 18 pairing groups and the archive checksum. See [independent verification](second_round/verification_independent.json). Separately, all 2,400 First Round artifact hashes and its driver hash still match.

```sh
uv run --project backend pytest backend/tests
uv run --project backend --extra learning --extra mpi pytest backend/tests --require-learning
uv run --project backend peershift simulate --config backend/configs/default.toml --output /tmp/peershift-fresh-output
```

## Artifacts and reproduction

- [Frozen protocol](second_round/protocol.json), [audit and checksums](second_round/audit.json), [per-run metrics](second_round/per_run.csv), [aggregate means/SDs](second_round/aggregate.csv).
- [Top-K shadow summaries](second_round/baseline_shadow.csv), [every shadow decision](second_round/shadow_rounds.csv), [paired validation differences](second_round/validation_deltas.csv), [full-pool exact controls](second_round/full_pool_controls.csv), [validation curves](second_round/validation_curves.json).
- Raw results: [`backend/runs/second-round-2026-11-30/`](../../backend/runs/second-round-2026-11-30/), including all configs, traces, summaries, models, sources and process records. This root is ignored by Git; retain/share it separately.
{archive_note}\
- [Protocol review](../research/2026-11-30-differentiating-round-protocol.md), [independent results interpretation](../research/2026-11-30-differentiating-round-results.md). First Round files remain intact.

```sh
uv run --project backend --extra learning --extra mpi python scripts/second_round.py prepare --output backend/runs/second-round-reproduction
uv run --project backend --extra learning --extra mpi python scripts/second_round.py pilot --output backend/runs/second-round-reproduction
uv run --project backend --extra learning --extra mpi python scripts/second_round.py run --output backend/runs/second-round-reproduction
uv run --project backend --extra learning --extra mpi --with matplotlib python scripts/analyze_second_round.py --input backend/runs/second-round-reproduction --output docs/reports/second_round_reproduction
```

Use the existing cached datasets or prepare them using the [dataset instructions](../../frontend/README.md#additional-datasets). Existing runs are protected and hash mismatches stop execution. The raw First Round protocol is a dependency for preparing this exact follow-up; the frozen study intentionally keeps that comparison's engine/data/profile identity.
'''
    path.write_text(text)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--raw',type=Path,required=True);parser.add_argument('--derived',type=Path,required=True);parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args();render(args.raw,args.derived,args.report)
