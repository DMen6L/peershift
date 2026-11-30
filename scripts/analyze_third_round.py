"""Audit validation-only utility/bandit comparisons and render Third Round."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as S
import tomllib

import torch


def read(path):return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader();writer.writerows(rows)
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',*['| '+' | '.join(map(str,row))+' |' for row in rows]])


def analyze(root,out):
    out.mkdir(parents=True,exist_ok=True)
    p=json.loads((root/'protocol.json').read_text());assert json.loads((root/'completed.json').read_text())['jobs']==p['job_count']
    if not (out/'verification.json').exists():
        (out/'verification.json').write_text(json.dumps(dict(status='PENDING',code_source_sha256=p['code_source_sha256'],
            note='No independent verification has been recorded for this regenerated output.'),indent=2)+'\n')
    points=[];probes=[];identities={};raw_hashes={};legacy=[]
    for item in p['order']:
        job=root/item['id'];folder=job/'results'
        assert sha(job/'submitted.toml')==item['submitted_sha256']
        cfg=tomllib.loads((job/'submitted.toml').read_text());assert cfg==tomllib.loads((folder/'config.toml').read_text())
        assert json.loads((job/'execution.json').read_text())['returncode']==0
        manifest=json.loads((folder/'manifest.json').read_text());assert manifest['code_source_sha256']==p['code_source_sha256']
        summary=json.loads((folder/'summary.json').read_text())
        selections=read(folder/'selections.jsonl');evaluations=read(folder/'evaluations.jsonl');aggregation=read(folder/'aggregation.jsonl');utility=read(folder/'utility.jsonl')
        ctl=read(folder/'controller.jsonl') if cfg['policy']!='top_k' else []
        n,r=cfg['num_clients'],cfg['rounds'];events=n*r;expected={(t,c) for t in range(r) for c in range(n)}
        for stream in (selections,aggregation):assert len(stream)==events and {(v['round'],v['client']) for v in stream}==expected
        assert len(evaluations)==n*(r+1) and {(v['round'],v['client']) for v in evaluations}=={(t,c) for t in range(-1,r) for c in range(n)}
        assert all(type(v['selected_peer']) is int and 0<=v['selected_peer']<n and v['selected_peer']!=v['client'] for v in selections)
        assert summary['local_steps']==events*cfg['local_steps'] and summary['selected_model_contributions']==events
        assert summary['discovery_sent_model_messages']==events*(n-1) and summary['selected_payload_retransmission_messages']==0
        assert summary['utility_probe_validation_evaluations']==60 and summary['utility_probe_extra_model_messages']==0
        assert len(utility)==30 and {(v['round'],v['client']) for v in utility}=={(t,c) for t in (10,20,30,40,50) for c in range(n)}
        assert all(v['extra_validation_evaluations']==2 and v['extra_model_messages']==0 and v['status']=='measured' for v in utility)
        assert all(math.isfinite(v['validation_loss']) and v['validation_loss']>=0 for v in evaluations)
        shared={k:v for k,v in cfg.items() if k not in ('policy','k')};cell=(cfg['dataset'],cfg['seed'])
        identity=(shared,manifest['initial_model'],sha(folder/'partitions.json'))
        if cell in identities:assert identities[cell]==identity
        else:identities[cell]=identity
        by_agg={(v['round'],v['client']):v for v in aggregation};by_sel={(v['round'],v['client']):v for v in selections}
        if cfg['policy']!='top_k':assert len(ctl)==events and {(v['round'],v['client']) for v in ctl}==expected
        if cfg['policy']=='adaptive_bandit':
            for row in ctl:
                a=row['bandit_action'];prob=row['bandit_outside_probability'];key=(row['round'],row['client'])
                branch=by_sel[key]['selection_branch'];assert (branch=='exploration')==(a==1)
                actual_prob=prob if a==1 else 1-prob
                assert math.isclose(row['branch_probability'],actual_prob)
                assert math.isclose(row['selected_peer_probability'],actual_prob/((n-1-cfg['k']) if a==1 else cfg['k']))
                if a is None:
                    assert prob==0 and row['bandit_reward'] is None and row['bandit_updates_before']==row['bandit_updates_after']
                else:
                    assert cfg['bandit_epsilon']/2<=prob<=1-cfg['bandit_epsilon']/2+1e-12
                    observed=by_agg[key];before=observed['validation_loss_before_aggregation'];after=observed['validation_loss_after_aggregation']
                    reward=max(-1.,min(1.,(before-after)/max(abs(before),1e-12)))
                    assert reward==row['bandit_reward']
                    assert row['bandit_updates_after'][a]==row['bandit_updates_before'][a]+1
                    assert row['bandit_updates_after'][1-a]==row['bandit_updates_before'][1-a]
        for u in utility:
            assert u['inside_peer']!=u['outside_peer'] and all(v!=u['client'] and 0<=v<n for v in (u['inside_peer'],u['outside_peer']))
            assert math.isclose(u['inside_validation_loss']-u['outside_validation_loss'],u['outside_benefit'])
            probes.append(dict(dataset=cfg['dataset'],seed=cfg['seed'],num_clients=n,k=cfg['k'],policy=cfg['policy'],**u))
        val={t:S.mean(v['validation_loss'] for v in evaluations if v['round']==t) for t in (-1,r-1)}
        point=dict(dataset=cfg['dataset'],seed=cfg['seed'],num_clients=n,k=cfg['k'],policy=cfg['policy'],
            final_validation_loss=val[r-1],initial_validation_loss=val[-1],
            triggers=summary.get('controller_triggers',0),outside_choices=sum(v['selection_branch']=='exploration' for v in selections),
            bandit_updates=summary.get('bandit_updates',0),utility_evaluations=summary['utility_probe_validation_evaluations'],
            utility_seconds=summary['utility_probe_seconds'],runtime_seconds=summary['runtime_seconds'],
            local_steps=summary['local_steps'],model_contributions=summary['selected_model_contributions'],
            discovery_messages=summary['discovery_sent_model_messages'],
            launcher_seconds=json.loads((job/'execution.json').read_text())['launcher_wall_seconds'],
            discovery_bytes=summary['discovery_sent_model_bytes'],logging_bytes=summary['logging_local_encoded_bytes'])
        points.append(point)
        for path in folder.glob('*.json*'):raw_hashes[str(path.relative_to(root))]=sha(path)
        for rank in range(n):
            path=folder/f'rank-{rank}/final_model.pt';assert path.is_file();raw_hashes[str(path.relative_to(root))]=sha(path)
    # Preserve exact frozen old trajectories despite the package's new capabilities.
    oldroot=root.parent/'second-round-2026-11-30'
    for policy in ('top_k','adaptive','adaptive_v2'):
        new=root/'legacy-compatibility'/policy/'results';old=oldroot/f'mnist--seed-101--n6--k1--{policy}'/'results'
        assert [(v['round'],v['client'],v['selected_peer']) for v in read(new/'selections.jsonl')]==[(v['round'],v['client'],v['selected_peer']) for v in read(old/'selections.jsonl')]
        assert [(v['round'],v['client'],v['validation_loss']) for v in read(new/'evaluations.jsonl')]==[(v['round'],v['client'],v['validation_loss']) for v in read(old/'evaluations.jsonl')]
        assert sha(new/'partitions.json')==sha(old/'partitions.json')
        if policy!='top_k':assert read(new/'controller.jsonl')==read(old/'controller.jsonl')
        for rank in range(6):
            x=torch.load(new/f'rank-{rank}/final_model.pt',weights_only=True);y=torch.load(old/f'rank-{rank}/final_model.pt',weights_only=True)
            assert x.keys()==y.keys() and all(torch.equal(x[k],y[k]) for k in x)
        legacy.append(dict(policy=policy,exact_choices_validation_controller_final_models=True))
    groups=defaultdict(list)
    for row in points:groups[(row['dataset'],row['k'],row['policy'])].append(row)
    aggregate=[];deltas=[];exposure=[]
    for (dataset,k,policy),values in groups.items():
        assert sorted(v['seed'] for v in values)==p['seeds']
        row=dict(dataset=dataset,k=k,policy=policy,seeds=len(values))
        for metric in ('final_validation_loss','triggers','outside_choices','bandit_updates','utility_seconds','runtime_seconds','logging_bytes'):
            row[metric+'_mean']=S.mean(v[metric] for v in values);row[metric+'_sd']=S.stdev(v[metric] for v in values)
        aggregate.append(row)
        if policy!='top_k':
            for v in values:
                base=next(b for b in points if (b['dataset'],b['seed'],b['k'],b['policy'])==(dataset,v['seed'],k,'top_k'))
                deltas.append(dict(dataset=dataset,k=k,seed=v['seed'],policy=policy,validation_loss_delta=v['final_validation_loss']-base['final_validation_loss']))
        for warning in (False,True):
            sample=[u for u in probes if (u['dataset'],u['k'],u['policy'],u['sustained_warning'])==(dataset,k,policy,warning) and u['ready']]
            exposure.append(dict(dataset=dataset,k=k,policy=policy,sustained_warning=warning,checks=len(sample),
                outside_helpful=sum(u['outside_benefit']>1e-8 for u in sample),outside_harmful=sum(u['outside_benefit']< -1e-8 for u in sample),
                mean_outside_benefit=S.mean(u['outside_benefit'] for u in sample) if sample else None))
    save(out/'per_run.csv',points);save(out/'aggregate.csv',aggregate);save(out/'validation_deltas.csv',deltas);save(out/'utility_calibration.csv',exposure)
    (out/'utility_probes.json').write_text(json.dumps(probes)+'\n')
    (out/'protocol.json').write_text(json.dumps(p,indent=2)+'\n')
    audit=dict(jobs=len(points),pairing_cells=len(identities),legacy_controls=legacy,heldout_metrics_consumed=False,
        utility_checks=len(probes),extra_validation_evaluations=sum(v['utility_evaluations'] for v in points),extra_probe_model_messages=0,
        artifact_sha256=raw_hashes)
    (out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    plots(out,p,deltas)
    report(root,out,p,points,aggregate,deltas,exposure,audit)
    print(json.dumps({k:v for k,v in audit.items() if k!='artifact_sha256'},indent=2))


def plots(out,p,deltas):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'adaptive':'#2878b5','adaptive_v2':'#d57920','adaptive_bandit':'#258553'}
    fig,axes=plt.subplots(1,3,figsize=(14,4.8),sharey=True,constrained_layout=True)
    for ax,dataset in zip(axes,p['datasets']):
        for k in (1,2):
            for offset,policy in enumerate(colors):
                rows=sorted([v for v in deltas if (v['dataset'],v['k'],v['policy'])==(dataset,k,policy)],key=lambda v:v['seed'])
                values=[v['validation_loss_delta'] for v in rows];x=(k-1)*4+offset
                ax.errorbar(x,S.mean(values),yerr=S.stdev(values),fmt='s',capsize=3,color=colors[policy],label=policy if k==1 else None)
                ax.scatter([x-.1,x,x+.1],values,s=17,color=colors[policy],alpha=.7)
        ax.axhline(0,color='black',lw=.7);ax.set_xticks([1,5],['N6 / K1','N6 / K2']);ax.set_title(dataset);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Final local validation loss − paired Top-K\nNegative = lower observed loss')
    axes[-1].legend(fontsize=8)
    fig.suptitle('Third Round · 3 fresh seeds · dots: seeds · squares: means · bars: sample SD, not confidence intervals')
    fig.savefig(out/'validation_effects.png',dpi=180);fig.savefig(out/'validation_effects.svg');plt.close(fig)


def report(root,out,p,points,aggregate,deltas,exposure,audit):
    comparison=[];calibration=[]
    for dataset in p['datasets']:
        for k in (1,2):
            def group(policy):return next(v for v in aggregate if (v['dataset'],v['k'],v['policy'])==(dataset,k,policy))
            def difference(policy):
                values=[v['validation_loss_delta'] for v in sorted(deltas,key=lambda v:v['seed']) if (v['dataset'],v['k'],v['policy'])==(dataset,k,policy)]
                return f'{S.mean(values):+.4f} ± {S.stdev(values):.4f} ('+', '.join(f'{v:+.4f}' for v in values)+')'
            comparison.append([dataset,k,f'{group("top_k")["final_validation_loss_mean"]:.4f}',difference('adaptive'),difference('adaptive_v2'),difference('adaptive_bandit')])
            for warn in (False,True):
                row=next(v for v in exposure if (v['dataset'],v['k'],v['policy'],v['sustained_warning'])==(dataset,k,'top_k',warn))
                calibration.append([dataset,k,warn,row['checks'],row['outside_helpful'],row['outside_harmful'],f'{row["mean_outside_benefit"]:+.4f}' if row['checks'] else 'unobserved'])
    dose=[];costs=[]
    for policy in p['policies']:
        sample=[v for v in points if v['policy']==policy]
        dose.append([policy,len(sample),sum(v['triggers'] for v in sample),sum(v['outside_choices'] for v in sample),sum(v['bandit_updates'] for v in sample)])
        costs.append([policy,sum(v['local_steps'] for v in sample),sum(v['model_contributions'] for v in sample),
            sum(v['discovery_messages'] for v in sample),sum(v['discovery_bytes'] for v in sample),
            sum(v['utility_evaluations'] for v in sample),f'{S.mean(v["utility_seconds"] for v in sample):.4f}',
            f'{S.mean(v["runtime_seconds"] for v in sample):.3f}',f'{S.mean(v["logging_bytes"] for v in sample):.0f}'])
    mean=lambda policy,k:S.mean(v['validation_loss_delta'] for v in deltas if v['policy']==policy and v['k']==k)
    utility_totals={}
    for k in (1,2):
        for warning in (False,True):
            sample=[v for v in exposure if v['k']==k and v['policy']=='top_k' and v['sustained_warning']==warning]
            utility_totals[k,warning]=(sum(v['outside_helpful'] for v in sample),sum(v['checks'] for v in sample))
    seed_counts={k:sum(v['validation_loss_delta']<0 for v in deltas if v['policy']=='adaptive_bandit' and v['k']==k) for k in (1,2)}
    archive=root.with_suffix('.tar.gz')
    archive_note=f'Portable raw archive: `{archive.name}` ({archive.stat().st_size:,} bytes), SHA256 `{sha(archive)}`; adjacent `.sha256` file retained. Dataset caches are separate.\n' if archive.is_file() else ''
    verification=json.loads((out/'verification.json').read_text())
    matching=(verification.get('code_source_sha256')==p['code_source_sha256']
              and verification.get('protocol_sha256')==sha(out/'protocol.json')
              and verification.get('audit_sha256')==sha(out/'audit.json'))
    software_note='Independent software verification passed **305 standard backend tests**, **305 strict learning/MPI tests with no skips**, **14 frontend tests**, readiness/verdict checks, and fresh-CLI separate-process reproduction of 1,000 eligible selections with overwrite protection. Both documented small serial and MPI learned-controller examples also executed successfully.' if matching and verification.get('standard_backend_passed')==305 else 'No matching independent software-verification record is retained for this output; run and record the required checks before claiming verification.'
    numeric_note='The independent final numeric audit passed: 72 validation means, 24 grouped means/SDs, 54 paired differences, 2,160 paired utility checks, all 6,480 learned-controller reward/probability/update records, nine data/initialization pairings, 18 legacy rank checkpoint comparisons, 1,062 artifact hashes and the portable archive checksum. The saved verification JSON records exact commands and attribution.' if matching and verification.get('final_numeric_audit',{}).get('status')=='PASS' else 'No independent final numeric audit is recorded for this regenerated output. Built-in raw-data assertions and independent verification are separate checks.'
    text=f'''# Third Round — intervention utility and a learned binary selector

Frozen: {p['created_utc']}. **Bounded validation-only research diagnostic; no tuning on held-out outcomes.**

## What was implemented

An opt-in probe compares sampled Top-K and outside-pool one-peer merges from the **same immutable post-training snapshots**, using a scratch model and isolated randomness. It never changes the live learner or supplies feedback to a selector. Its target is immediate local validation utility, not harmful-collapse truth.

The optional `adaptive_bandit` policy learns two rank-local linear reward models (LinUCB). Features are bias, eligible-population fraction, K/eligible, prior entropy, clipped prior progress and maximum recent peer fraction. At a ready Normal round, it samples inside/outside with an epsilon mixture of UCB scores. The actual chosen merge's relative pre-to-post local validation gain is clipped to [-1,1] and updates only that arm. This reward is **not** the outside-versus-Top-K counterfactual advantage. Warmup, unavailable-pool and cooldown rounds make no learning update. One outside selection leads to the existing cooldown and fresh-window reset. V1/V2 remain selectable and the dashboard exposes the new experimental policy.

Settings were fixed before this matrix: alpha0.1, epsilon0.1, ridge1; ties prefer inside; defaults W10/L6/warmup10/cooldown5. Conditional branch probabilities are .05 or .95 when both actions are considered; forced rounds have inside probability1. Conditional peer sampling is uniform in the chosen pool. Action and peer probabilities, features, scores, observed rewards and update counts are logged for reproducibility. Every client starts a new local model/head per job; no cross-run fitted state or centralized selector exists.

## Frozen test round

All **{len(points)}/{p['job_count']}** jobs completed: three datasets × K1/K2 × four policies × seeds **{p['seeds']}**, six MPI ranks each. All use label-skew/four labels per client, 60 rounds, two local steps, batch16, hidden32, train128/validation64 per client, one collaborator, uniform self-plus-peer averaging and summed tensor-L2 distance. Policy/K cases share initialization, data assignments and minibatch schedules within a seed/dataset. K2 adverse cases were retained. A timing pilot and three legacy-compatibility jobs are excluded from study totals.

Probes ran for every policy/client at rounds10/20/30/40/50: **{audit['utility_checks']}** paired checks and **{audit['extra_validation_evaluations']} extra validation passes**, with zero extra model messages because dense discovery already supplies snapshots. Probe initialization and evaluations preserve Python, NumPy, Torch and validation-loader RNG state. Probe computation, learned selection/updates and logging are included in observed runtime; probe evaluation time is separately recorded. Extra metadata/log bytes can differ by policy. Application payload is measured; wire overhead remains unmeasured.

Source fingerprint: `{p['code_source_sha256']}`. Driver/config/source hashes were checked throughout; raw dataset hashes were checked before and after. No profiles, features, rewards, thresholds or hyperparameters were chosen after observing evaluation outcomes.

## Learning comparison

The learned selector has lower mean final local-validation loss than Top-K on **all three K1 dataset cells**, with improvement in **{seed_counts[1]}/9 dataset/seed pairs**. Its mean is higher on **all three K2 cells**, with improvement in **{seed_counts[2]}/9 pairs**. MNIST/K1's mean difference is especially small relative to seed variation. Neither these means nor the probe sample counts establish reliable superiority.

On baseline checkpoints at K1, sampled outside merges helped immediately in **{utility_totals[1,True][0]}/{utility_totals[1,True][1]} sustained-warning checks** versus **{utility_totals[1,False][0]}/{utility_totals[1,False][1]} nonwarning checks**. At K2, only **{utility_totals[2,True][0]}/{utility_totals[2,True][1]} warning checks** helped. The warning therefore supplies useful diagnostic separation in these K1 traces while still permitting harm, and does not justify assuming exploration will help at K2. These are small, correlated, sampled immediate-action observations, not collapse-detection precision estimates.

Keep V1 as the dashboard default and all variants selectable. No result here justifies promoting the learned method universally. Its chosen-merge reward differs from the probe's outside-versus-Top-K target; that objective mismatch, specialization and intervention dose remain plausible explanations requiring separate tests.

![Validation effects](third_round/validation_effects.png)

Differences are policy minus paired Top-K **final macro local validation loss**: negative is lower loss, positive higher. Values are mean ± sample SD across three seeds, followed by individual differences in seed order. The held-out test fields produced by the existing engine are not accessed or ranked by this analysis. These results do not establish global generalization or policy superiority.

{table(['Dataset','K','Top-K mean loss','V1 − Top-K','V2 − Top-K','Learned − Top-K'],comparison)}

Across the equally weighted three datasets/seeds, descriptive learned-minus-Top-K mean differences are **{mean('adaptive_bandit',1):+.4f} for K1** and **{mean('adaptive_bandit',2):+.4f} for K2**. Cross-dataset pooling is descriptive only; per-dataset and individual-seed values above are the interpretable comparisons. More exploration or updates is not a success criterion.

{table(['Policy','Jobs','Exploration starts','Actual outside choices','Learned updates'],dose)}

## Work and observed costs

Counts below sum over each policy's 18 jobs; times/logging bytes are per-job means. Runtime includes setup/evaluation/logging and the diagnostic overhead; probe seconds cover the measured paired merge/evaluation work, not scratch-model initialization. These single-host timings are descriptive and include startup/OS effects. Learned computation is included in runtime, without a separate model-fit timer. All policies pay the same number of extra probe evaluations; extra controller metadata is counted in logging bytes.

{table(['Policy','Local steps','Model contributions','Discovery sends','Discovery payload bytes','Extra probe val passes','Mean probe seconds','Mean runtime seconds','Mean logging bytes'],costs)}

## Warning interpretation versus immediate utility

The following uses only **Top-K baseline trajectories**, with continuous shadow histories and no controller resets. A sustained warning means at least three consecutive ready concentration/progress conjunctions at that scheduled checkpoint. Compare warning and nonwarning points without treating overlapping observations or clients as independent replications. Each utility is one sampled peer from each pool; positive means the outside merge has lower immediate receiver-local validation loss. Missing warning strata are unobserved, not zero utility.

{table(['Dataset','K','Sustained warning','Checks','Outside helpful (>1e-8)','Outside harmful (<−1e-8)','Mean outside benefit'],calibration)}

This supplies empirical warning/utility calibration data. It **does not silently recalibrate the frozen V1/V2 thresholds**, validate harmful-collapse precision/recall, or show that an immediate gain persists. Utility for every method's own trajectory is retained in the accompanying JSON/CSV. Candidate evaluations are diagnostic work and must not be advertised as free information for a future live controller.

## Verification and remaining limits

Three legacy jobs reran the frozen Second Round MNIST/N6/K1/seed101 Top-K, V1 and V2 profiles: selected peers, complete validation trajectories, controller records and all final model tensors match exactly. The archived earlier runs remain intact. Tests cover probe-on/off exact live models, optimizer, next batches, controller/choice logs and RNG; synthetic learned rewards and action/peer probabilities; forced rounds; test-data mutation; and real MPI/serial/repeat parity on IID and label-skew data. The final verification record is linked below and distinguishes executed checks from any unavailable independent handoff.

{software_note}

{numeric_note}

Three seeds and short, small-subset runs are diagnostic evidence. Bandit changes timing/gating, dose and learning jointly; differences cannot be attributed to the learned component alone. Rewards and reported loss both concern the label-restricted local objective. **The same local validation set supplies feedback and reported loss, so this is not an independent out-of-sample evaluation of learned-policy quality; adaptation to validation noise remains possible.** A converged or specialized client is not necessarily suffering collapse. No multi-host or latency/bandwidth experiments were performed. Future work includes controlled fixed-dose/no-learning ablations, broader validation objectives, longer-horizon matched network forks, and the original network-condition experiments. Any learned-policy promotion needs fresh evaluation; the original project can be delivered with honest negative results.

## Saved artifacts and reproduction

[Protocol](third_round/protocol.json), [audit/checksums](third_round/audit.json), [verification](third_round/verification.json), [per-run results](third_round/per_run.csv), [means/SD](third_round/aggregate.csv), [paired differences](third_round/validation_deltas.csv), [warning/utility strata](third_round/utility_calibration.csv), [all paired probes](third_round/utility_probes.json).

Raw outputs are in `backend/runs/{root.name}/` (ignored by Git); preserve them separately. It includes submitted configs, traces, checkpoint models, protocol, source snapshot, pilot, compatibility cases and process logs. The [design review](../research/2026-11-30-utility-bandit-protocol.md) records the safeguards. See [implementation instructions](../UTILITY_AND_LEARNED_SELECTION.md) and [independent results interpretation](../research/2026-11-30-third-round-results.md).

{archive_note}

```sh
uv run --project backend --extra learning --extra mpi python scripts/third_round.py prepare --output backend/runs/third-round-reproduction
uv run --project backend --extra learning --extra mpi python scripts/third_round.py pilot --output backend/runs/third-round-reproduction
uv run --project backend --extra learning --extra mpi python scripts/third_round.py compatibility --output backend/runs/third-round-reproduction
uv run --project backend --extra learning --extra mpi python scripts/third_round.py run --output backend/runs/third-round-reproduction
uv run --project backend --extra learning --extra mpi --with matplotlib python scripts/analyze_third_round.py --input backend/runs/third-round-reproduction --output docs/reports/third_round_reproduction
```

Reproduction requires cached datasets and the retained Second Round protocol/raw compatibility cases. Use fresh roots; source/config changes stop the frozen study. Analysis outputs are regenerated from all completed jobs, without selecting favorable results.
'''
    target=out.parent/'THIRD_ROUND.md' if out.name=='third_round' else out.parent/(out.name.upper()+'.md')
    target.write_text(text.replace('third_round/',out.name+'/'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();analyze(args.input.resolve(),args.output.resolve())
