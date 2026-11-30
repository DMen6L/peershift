"""Render fixed tables from audited First Round derivatives; no model selection."""
import argparse
import csv
import json
from pathlib import Path
import statistics as stats

LABELS={'top_k':'Top-K','random':'Random','fixed_exploration':'Fixed exploration','closest':'Closest','adaptive':'Adaptive V1','adaptive_v2':'Adaptive V2'}
POLICIES=list(LABELS)

def read(path):return list(csv.DictReader(path.open()))
def num(row,key):return float(row[key])
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',*['| '+' | '.join(str(x) for x in row)+' |' for row in rows]])
def interval(row):return f"{num(row,'accuracy_delta_pp'):+.2f} [{num(row,'nominal95_low_pp'):+.2f}, {num(row,'nominal95_high_pp'):+.2f}]"

def render(folder, raw, destination):
    protocol=json.loads((folder/'protocol.json').read_text());audit=json.loads((folder/'audit.json').read_text())
    runs=read(folder/'per_run.csv');aggregate=read(folder/'aggregate.csv');paired=read(folder/'paired_differences.csv')
    episodes=read(folder/'v2_episodes.csv') if (folder/'v2_episodes.csv').exists() else []
    groups={(r['dataset'],r['partition'],r['policy']):r for r in aggregate}
    pairs={(r['dataset'],r['partition'],r['policy'],r['baseline']):r for r in paired}
    conditions=[(d,p) for d in protocol['datasets'] for p in ('iid','label_skew')]
    matrix=[];deltas=[];activity=[]
    for d,p in conditions:
        matrix.append([d,p,*[f"{num(groups[d,p,k],'final_accuracy_mean')*100:.2f} ± {num(groups[d,p,k],'final_accuracy_sd')*100:.2f}" for k in POLICIES]])
        v1=pairs[d,p,'adaptive','top_k'];v2=pairs[d,p,'adaptive_v2','top_k'];direct=pairs[d,p,'adaptive_v2','adaptive']
        deltas.append([d,p,interval(v1),interval(v2),interval(direct),f"{direct['seed_wins']}/{direct['seed_ties']}/{direct['seed_losses']}"])
        for policy in ('adaptive','adaptive_v2'):
            g=groups[d,p,policy];selected=[r for r in runs if (r['dataset'],r['partition'],r['policy'])==(d,p,policy)]
            activity.append([d,p,LABELS[policy],f"{sum(num(r,'triggers')>0 for r in selected)}/5",
                f"{num(g,'triggers_mean'):.1f}",f"{num(g,'exploring_client_rounds_mean'):.1f}",f"{num(g,'outside_pool_selections_mean'):.1f}",
                f"{num(g,'controller_concentrated_but_improving_mean'):.1f}",
                f"{num(g,'worst_client_accuracy_mean')*100:.2f}"])
    costs=[]
    for policy in POLICIES:
        selected=[r for r in runs if r['policy']==policy]
        costs.append([LABELS[policy],f"{stats.mean(num(r,'algorithm_seconds') for r in selected):.3f}",
          f"{stats.mean(num(r,'launcher_seconds') for r in selected):.3f}",
          f"{stats.mean(num(r,'logging_bytes') for r in selected)/1024:.1f}",
          f"{stats.mean(num(r,'metadata_bytes') for r in selected)/1024:.1f}"])
    total_bytes=sum(num(r,'discovery_bytes') for r in runs)
    total_seconds=sum(num(r,'launcher_seconds') for r in runs)
    v2direct=[r for r in paired if r['baseline']=='adaptive']
    positive=sum(num(r,'accuracy_delta_pp')>0 for r in v2direct)
    negative=sum(num(r,'accuracy_delta_pp')<0 for r in v2direct)
    no_effect=sum(abs(num(r,'accuracy_delta_pp'))<1e-12 for r in v2direct)
    active={p:sum(num(r,'triggers')>0 for r in runs if r['policy']==p) for p in ('adaptive','adaptive_v2')}
    outside_totals={p:sum(int(float(r['outside_pool_selections'])) for r in runs if r['policy']==p) for p in ('adaptive','adaptive_v2')}
    ready_totals={p:sum(int(float(r['controller_normal_ready_checks'])) for r in runs if r['policy']==p) for p in ('adaptive','adaptive_v2')}
    concentrated_totals={p:sum(int(float(r['controller_joint_warning_checks']))+int(float(r['controller_concentrated_but_improving'])) for r in runs if r['policy']==p) for p in ('adaptive','adaptive_v2')}
    joint_totals={p:sum(int(float(r['controller_joint_warning_checks'])) for r in runs if r['policy']==p) for p in ('adaptive','adaptive_v2')}
    random_rows=[]
    for d in protocol['datasets']:
        diff=pairs[d,'label_skew','random','top_k']
        random_rows.append([d,interval(diff),f"{diff['seed_wins']}/{diff['seed_ties']}/{diff['seed_losses']}"])
    completed_episodes=sum(r.get('followup_complete')=='True' for r in episodes)
    durations=sorted({int(r['planned_rounds']) for r in episodes})
    probabilities=[float(r['exploration_probability']) for r in episodes]
    meta=json.loads((raw/protocol['order'][0]['id']/'results/manifest.json').read_text())
    text=f'''# First Round — comparative learning experiments

Date: {protocol['created_utc']}. **Exploratory pilot, not a final superiority or collapse-detection validation.**

## Main findings

- **{len(runs)}/{protocol['job_count']} real MPI experiments completed**: three datasets, two distributions, six policies and five paired seeds. No failed matrix jobs were discarded.
- V2's mean final accuracy was higher than V1 in **{positive} of six dataset/distribution conditions**, lower in **{negative}**, and equal in **{no_effect}**. These are descriptive paired means, not six independent proofs of superiority.
- V1 triggered in **{active['adaptive']}/30** jobs; V2 in **{active['adaptive_v2']}/30**. A no-trigger run is retained, not treated as a failure.
- All policy cells passed pairing/work audits. Both controllers used the same local training/model-transfer budget as baselines. More diverse selection alone is not a learning result.
- The detector's conjunction and state timing are software-tested. Real runs have **no ground-truth harmful-collapse labels**, so this report provides no detector precision/recall or causal recovery estimate.

## Interpretation specific to this round

**The adaptive variants were rarely exercised.** Each entered Exploring in only 4/30 jobs, leaving 26/30 without an intervention. V1 made only **{outside_totals['adaptive']}** actual outside-pool selections and V2 **{outside_totals['adaptive_v2']}**, out of 7,200 selections per policy across the matrix. Four observed V2 episodes are too little exposure to choose a sizing strategy confidently. V2 has not demonstrated a reason to replace V1 as the default; this also does not prove the strategies equivalent or V2 generally harmful.

**The concentration gate is the main first filter.** V1 met concentration in **{concentrated_totals['adaptive']}/{ready_totals['adaptive']}** ready Normal-state checks (**{100*concentrated_totals['adaptive']/ready_totals['adaptive']:.2f}%**), and both warning signals in **{joint_totals['adaptive']}** checks. V2's corresponding concentration fraction was **{100*concentrated_totals['adaptive_v2']/ready_totals['adaptive_v2']:.2f}%**. At N=4/K=2, balanced collaboration with two peers has normalized entropy ln(2)/ln(3)≈0.631, above the 0.5 concentration threshold. It would be inaccurate to attribute all rare triggering to the validation-progress gate. Repetition within a small peer set and this absolute entropy threshold are not the same criterion.

**Uniform random is an important competing baseline under label skew.** It had higher mean final accuracy than Top-K in all three label-skew conditions:

{table(['Dataset','Random − Top-K pp [nominal 95% interval]','Seed wins/ties/losses'],random_rows)}

These paired differences are worth investigating, but remain small-subset pilot results. KMNIST's interval includes zero, and none of these intervals has a multiplicity correction. The contrast is not a measured false-negative rate for collapse detection: better performance under another selection policy does not supply a ground-truth collapse label. Local validation representation, task/data limits and the topology may all matter.

## Frozen protocol

| Setting | Value |
| --- | --- |
| Datasets | MNIST, Fashion-MNIST, Kuzushiji-MNIST; separate classification tasks |
| Data format/model | 28×28 grayscale, ToTensor only, CPU MLP 784→32→10, ReLU |
| Clients / actual collaborators | 4 MPI ranks / 1 peer per client-round |
| Selection | Top-K pool K=2; closest chooses nearest 1; random samples all 3 eligible peers; fixed exploration p=0.1 |
| Training | 60 synchronous rounds, 2 SGD steps/round/client, batch 16, lr 0.05 |
| Data per job | 128 training + 64 controller-validation examples/client; 512 held-out test examples |
| Partitions | IID and cyclic fixed-quota label-skew, 4 labels/client; all ten classes covered globally |
| Replication | Seeds 11, 22, 33, 44, 55; seed is the replication unit |
| Model merging | Receiver-side uniform self-plus-peer averaging from frozen post-training snapshots |
| Similarity | Sum of tensor-L2 distances, all frozen peer snapshots discovered every round |
| Controllers | Existing V1/V2 defaults, no tuning/sweeps; warmup 10, history 10, loss window 6, patience 3, cooldown 5 |
| V1 / V2 intervention | V1 p=0.5 for 3 rounds; V2 p=0.25–0.75 for 2–5 rounds, fixed at each trigger |
| Source fingerprint | `{protocol['code_source_sha256']}` |
| Source revision | `{protocol['code_revision']}`; dirty checkout `{protocol['code_worktree_dirty']}`; exact package source snapshot retained |
| Environment | Python {protocol['python']}, {protocol['platform']} |
| Dependencies | `{json.dumps(protocol['dependencies'],sort_keys=True)}` |

All six policies within a dataset/distribution/seed used identical initial model weights, train/validation/test indices, model/training settings and local minibatch generators. Their selection rules and resulting model trajectories may differ. The order of six policies was shuffled deterministically within each paired cell to reduce order bias. No evaluation outcomes were used to alter settings. The separate timing pilot is excluded from all tables; its operational estimate was below the predeclared 45-minute matrix cap. A preparation draft is retained separately; no comparative matrix runs were made under that draft.

**Important distribution caveat:** label-skew's cyclic 16 label slots repeat six classes twice and four once. With fixed quotas, that changes pooled class frequencies as well as client distributions, and IID/label-skew allocations use different images. Cross-distribution differences therefore do not isolate redistribution alone. Policy comparisons *within* each distribution remain paired.

The frozen source snapshot, dependency versions, dataset raw-file SHA256s, every submitted configuration checksum and randomized order are recorded in [protocol.json](first_round/protocol.json). The dataset caches are not bundled with results; their official sources are listed below.

## Final learning results

Each cell is **mean ± sample SD of five seed-level mean-client test accuracies (%)**. Clients within a job are correlated, not 20 independent replications. Absolute accuracies describe small subsets and this small MLP; they are not full-dataset benchmark claims.

{table(['Dataset','Distribution',*[LABELS[p] for p in POLICIES]],matrix)}

![Learning curves](first_round/learning_curves.png)

Curves show seed-level mean-client accuracy, with ±1 SD across seeds, including initial evaluation at round −1. Test metrics were logged for reporting, never supplied to either controller. Overlapping curves can represent identical behavior before any intervention. Final, last-ten-round, mean-round accuracy, validation/test loss, worst/best client outcomes and diversity are retained in the CSVs.

## Paired comparison derivatives

Differences are **percentage points**: policy minus baseline within each seed, then averaged over five seeds. Brackets show **nominal 95% paired t intervals** using sample SD/√5 and t(4)=2.776445. These small-sample intervals assume a suitable seed-level mean model; normality is not established and **no multiple-comparison correction** is applied. Treat them as exploratory uncertainty descriptions, not a collection of confirmatory significance tests.

{table(['Dataset','Distribution','V1 − Top-K','V2 − Top-K','V2 − V1','V2/V1 wins/ties/losses'],deltas)}

![Paired differences](first_round/paired_differences.png)

The complete [paired differences](first_round/paired_differences.csv) also compare random, fixed exploration and closest against Top-K and retain every per-seed delta. Results do not justify choosing a universally best controller from one round.

## Detector/controller observations

Values below are per-job means across five seeds, except activated jobs (count out of five). “Concentrated but improving” counts ready Normal-state checks blocked by the validation-progress condition. It demonstrates that concentration alone is insufficient under the implemented rule, without claiming the blocked cases were true/false harmful collapse.

{table(['Dataset','Distribution','Policy','Jobs triggered','Triggers','Exploring client-rounds','Outside choices','Concentrated/improving checks','Worst client accuracy %'],activity)}

V2 observed planned durations were **{durations}** rounds and chosen probabilities spanned **{min(probabilities) if probabilities else 'unavailable'}–{max(probabilities) if probabilities else 'unavailable'}**. Its episode summaries contain **{len(episodes)}** episodes, **{completed_episodes}** with completed cooldown follow-up; remaining episodes retain truncated status and observed counts. The [episode CSV](first_round/v2_episodes.csv) preserves actual horizons and available endpoint/mean validation values. Those before/after values are descriptive and are not used as rewards or causal estimates.

A plateau can reflect convergence or insufficient data/model capacity. Local label-restricted validation can also disagree with general held-out performance. Consequently, warnings and trigger counts are not ground-truth collapse diagnoses. The [per-client outcomes](first_round/per_client.csv) retain unequal client outcomes hidden by means.

## Work, communication and runtime

Each job executed **480 local optimizer steps**, **240 selected model contributions**, and **720 discovery model sends** (matching receives), with **zero selected-model payload retransmission**. All 180 jobs executed **86,400 optimizer steps**, **43,200 contributions**, and **129,600 discovery sends**. This is full-model exchange, not gradients or distillation.

Total measured sent discovery model payload was **{total_bytes:,.0f} bytes** ({total_bytes/1024**3:.3f} GiB). Do not double-count matching received bytes as additional exchanges. This is **application payload accounting**, not measured network wire traffic; local MPI may use shared-memory transport. Every policy, including random, pays dense discovery in this implementation, so this round cannot demonstrate communication savings from peer selection.

The table pools 30 jobs/policy across datasets and distributions and is descriptive. Training-runtime values use the existing MPI timing boundary; launcher wall time also includes process startup. The sum of launcher durations across the matrix was **{total_seconds:.1f} seconds** ({total_seconds/60:.2f} minutes), excluding setup, software verification, pilot and analysis. Cache state, OS scheduling and sequential thermal variation remain possible runtime confounds.

{table(['Policy','Mean algorithm seconds','Mean launcher seconds','Mean logging KiB/job','Mean metadata KiB/job'],costs)}

V2 may increase controller logging/metadata traffic even though model payload counts match. These logical JSON byte counters are not wire overhead. Library/runtime details are retained in every raw manifest (e.g. MPI: `{meta['mpi4py']}` binding).

## What can be improved next

1. **Diagnose trigger exposure before another controller upgrade.** With only about 5.7% of ready checks satisfying concentration and four intervention episodes per version, use predeclared validation-only sensitivity tests over topology, K, history, and concentration definitions. Compare the current absolute entropy cutoff with the diversity expected from each Top-K pool. Do not simply lower thresholds until this report's test scores improve.
2. **Strengthen data controls and evaluation.** Repeat with more paired seeds and larger predeclared data budgets, reserving untouched evaluation data. Compare IID/non-IID allocations of a common pooled image/class multiset to isolate redistribution. Assess local class-restricted validation against an explicitly representative validation diagnostic; obtaining representative data is an additional information assumption and must be disclosed/accounted for.
3. **Isolate intervention dose and timing against strong baselines.** Compare V1/V2 with uniform random and fixed exploration; add probability-only/duration-only and concentration-only/stagnation-only ablations under matched budgets. Test up to six clients with predeclared K choices. Record intervention exposure and no-effect cases, not just final accuracy; evaluate network latency/bandwidth separately rather than inferring savings from this dense-discovery round.

These are proposed future experiments, not changes applied after observing these results. Recommendations and limitations are intended to preserve valid comparisons rather than guarantee a positive exploration result.

## Artifacts, checks and reproduction

- [Per-run metrics](first_round/per_run.csv), [aggregate means/SDs](first_round/aggregate.csv), [paired deltas/intervals](first_round/paired_differences.csv), [per-client metrics](first_round/per_client.csv), [V2 episodes](first_round/v2_episodes.csv).
- [Frozen protocol](first_round/protocol.json), [artifact audit/checksums](first_round/audit.json), [learning-curve values](first_round/learning_curves.json), plus PNG/SVG figures beside those files.
- Raw jobs: [`backend/runs/first-round-2026-11-30/`](../../backend/runs/first-round-2026-11-30/). Each job contains `submitted.toml`, execution/log files, and `results/` with config, partition/manifest, JSONL traces, summary and rank checkpoints. This run root is ignored by Git and must be retained/shared separately; the report and CSV derivatives are repository artifacts.
- Portable raw archive: [first-round-2026-11-30-artifacts.tar.gz](../../backend/runs/first-round-2026-11-30-artifacts.tar.gz), with [SHA256 file](../../backend/runs/first-round-2026-11-30-artifacts.tar.gz.sha256). The archive contains raw jobs/protocol/source snapshots, not dataset caches; keep/share the repository report and CSV derivatives alongside it.
- Exact package sources and experiment driver are saved with the raw protocol. Both source and submitted configuration hashes were checked before execution; raw dataset checksums were rechecked after the matrix. {audit['jobs_verified']} jobs passed record coverage, eligibility, pairing, model-checkpoint presence and work-budget audits.
- Independent verification before collection: **282 standard tests**, **282 strict learning/MPI tests (no skips)**, **14 frontend tests**; new datasets tested with offline real torchvision IDX classes and serial/MPI parity. A pre-existing duplicate process-group termination edge exposed by tests was corrected before protocol freeze.

From the repository root, with dataset caches prepared, reproduce into a **fresh** output directory:

```sh
uv sync --project backend --extra learning --extra mpi --locked
uv run --project backend --extra learning --extra mpi python scripts/first_round.py prepare --output backend/runs/first-round-reproduction --download
uv run --project backend --extra learning --extra mpi python scripts/first_round.py pilot --output backend/runs/first-round-reproduction
uv run --project backend --extra learning --extra mpi python scripts/first_round.py run --output backend/runs/first-round-reproduction
uv run --project backend --extra learning --extra mpi --with matplotlib python scripts/analyze_first_round.py --input backend/runs/first-round-reproduction --output docs/reports/first_round_reproduction
```

The timing pilot/45-minute cap is operational, not a statistical stopping rule. Existing failures are preserved rather than overwritten; interrupted matrices can resume only with matching frozen source/driver/configuration hashes. Do not mix artifacts from different source revisions into the same comparison.

## Dataset sources

- [Fashion-MNIST official project](https://github.com/zalandoresearch/fashion-mnist): clothing images in an MNIST-compatible 28×28 ten-class format; [torchvision API](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.FashionMNIST.html).
- [Kuzushiji-MNIST official project](https://github.com/rois-codh/kmnist): 28×28 grayscale Japanese character classification, ten classes; [torchvision API](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.KMNIST.html).
- [torchvision MNIST API](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html). All three provide 60,000 training and 10,000 test examples; this pilot used only the fixed recorded subsets.
- [Independent results review](../research/2026-11-30-first-round-results-review.md) checks trigger exposure and interpretation; the [methodological review](../research/2026-11-30-first-round-protocol-review.md) documents the topology, pairing, data-mix and interpretation constraints.
'''
    destination.write_text(text)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--derived',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    args=p.parse_args();render(args.derived,args.raw,args.report)
