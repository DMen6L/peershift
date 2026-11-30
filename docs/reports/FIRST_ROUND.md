# First Round — comparative learning experiments

Date: 2026-11-30T12:59:44Z. **Exploratory pilot, not a final superiority or collapse-detection validation.**

## Main findings

- **180/180 real MPI experiments completed**: three datasets, two distributions, six policies and five paired seeds. No failed matrix jobs were discarded.
- V2's mean final accuracy was higher than V1 in **0 of six dataset/distribution conditions**, lower in **2**, and equal in **4**. These are descriptive paired means, not six independent proofs of superiority.
- V1 triggered in **4/30** jobs; V2 in **4/30**. A no-trigger run is retained, not treated as a failure.
- All policy cells passed pairing/work audits. Both controllers used the same local training/model-transfer budget as baselines. More diverse selection alone is not a learning result.
- The detector's conjunction and state timing are software-tested. Real runs have **no ground-truth harmful-collapse labels**, so this report provides no detector precision/recall or causal recovery estimate.

## Interpretation specific to this round

**The adaptive variants were rarely exercised.** Each entered Exploring in only 4/30 jobs, leaving 26/30 without an intervention. V1 made only **5** actual outside-pool selections and V2 **6**, out of 7,200 selections per policy across the matrix. Four observed V2 episodes are too little exposure to choose a sizing strategy confidently. V2 has not demonstrated a reason to replace V1 as the default; this also does not prove the strategies equivalent or V2 generally harmful.

**The concentration gate is the main first filter.** V1 met concentration in **340/5952** ready Normal-state checks (**5.71%**), and both warning signals in **59** checks. V2's corresponding concentration fraction was **5.75%**. At N=4/K=2, balanced collaboration with two peers has normalized entropy ln(2)/ln(3)≈0.631, above the 0.5 concentration threshold. It would be inaccurate to attribute all rare triggering to the validation-progress gate. Repetition within a small peer set and this absolute entropy threshold are not the same criterion.

**Uniform random is an important competing baseline under label skew.** It had higher mean final accuracy than Top-K in all three label-skew conditions:

| Dataset | Random − Top-K pp [nominal 95% interval] | Seed wins/ties/losses |
| --- | --- | --- |
| mnist | +9.46 [+2.97, +15.96] | 5/0/0 |
| fashion_mnist | +5.96 [+1.02, +10.90] | 5/0/0 |
| kmnist | +3.08 [-1.43, +7.58] | 4/0/1 |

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
| Source fingerprint | `dddcde44386389c0cabeb09279e4ae876856e55c78d222fb5f4012b4f844f9ab` |
| Source revision | `e3b2801e54a3c048a5ecc346df43de5f71c31789`; dirty checkout `True`; exact package source snapshot retained |
| Environment | Python 3.12.15, macOS-27.2.1-arm64-arm-64bit |
| Dependencies | `{"mpi4py": "4.1.2", "numpy": "2.5.4", "torch": "2.15.0", "torchvision": "0.29.2"}` |

All six policies within a dataset/distribution/seed used identical initial model weights, train/validation/test indices, model/training settings and local minibatch generators. Their selection rules and resulting model trajectories may differ. The order of six policies was shuffled deterministically within each paired cell to reduce order bias. No evaluation outcomes were used to alter settings. The separate timing pilot is excluded from all tables; its operational estimate was below the predeclared 45-minute matrix cap. A preparation draft is retained separately; no comparative matrix runs were made under that draft.

**Important distribution caveat:** label-skew's cyclic 16 label slots repeat six classes twice and four once. With fixed quotas, that changes pooled class frequencies as well as client distributions, and IID/label-skew allocations use different images. Cross-distribution differences therefore do not isolate redistribution alone. Policy comparisons *within* each distribution remain paired.

The frozen source snapshot, dependency versions, dataset raw-file SHA256s, every submitted configuration checksum and randomized order are recorded in [protocol.json](first_round/protocol.json). The dataset caches are not bundled with results; their official sources are listed below.

## Final learning results

Each cell is **mean ± sample SD of five seed-level mean-client test accuracies (%)**. Clients within a job are correlated, not 20 independent replications. Absolute accuracies describe small subsets and this small MLP; they are not full-dataset benchmark claims.

| Dataset | Distribution | Top-K | Random | Fixed exploration | Closest | Adaptive V1 | Adaptive V2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mnist | iid | 77.90 ± 3.13 | 78.60 ± 2.88 | 78.06 ± 3.04 | 76.74 ± 3.12 | 77.90 ± 3.13 | 77.90 ± 3.13 |
| mnist | label_skew | 57.38 ± 4.99 | 66.85 ± 3.79 | 57.49 ± 4.33 | 49.95 ± 1.00 | 57.38 ± 4.99 | 57.38 ± 4.99 |
| fashion_mnist | iid | 64.47 ± 2.09 | 64.70 ± 3.37 | 64.46 ± 2.60 | 63.83 ± 4.28 | 64.47 ± 2.09 | 64.47 ± 2.09 |
| fashion_mnist | label_skew | 51.30 ± 3.46 | 57.26 ± 2.40 | 54.90 ± 1.80 | 46.25 ± 1.29 | 51.38 ± 3.46 | 51.35 ± 3.46 |
| kmnist | iid | 49.62 ± 1.95 | 49.22 ± 2.52 | 49.56 ± 2.33 | 49.04 ± 2.52 | 49.62 ± 1.95 | 49.62 ± 1.95 |
| kmnist | label_skew | 41.57 ± 2.37 | 44.65 ± 2.79 | 41.18 ± 4.14 | 34.70 ± 2.23 | 41.57 ± 2.37 | 41.55 ± 2.40 |

![Learning curves](first_round/learning_curves.png)

Curves show seed-level mean-client accuracy, with ±1 SD across seeds, including initial evaluation at round −1. Test metrics were logged for reporting, never supplied to either controller. Overlapping curves can represent identical behavior before any intervention. Final, last-ten-round, mean-round accuracy, validation/test loss, worst/best client outcomes and diversity are retained in the CSVs.

## Paired comparison derivatives

Differences are **percentage points**: policy minus baseline within each seed, then averaged over five seeds. Brackets show **nominal 95% paired t intervals** using sample SD/√5 and t(4)=2.776445. These small-sample intervals assume a suitable seed-level mean model; normality is not established and **no multiple-comparison correction** is applied. Treat them as exploratory uncertainty descriptions, not a collection of confirmatory significance tests.

| Dataset | Distribution | V1 − Top-K | V2 − Top-K | V2 − V1 | V2/V1 wins/ties/losses |
| --- | --- | --- | --- | --- | --- |
| mnist | iid | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0/5/0 |
| mnist | label_skew | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0/5/0 |
| fashion_mnist | iid | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0/5/0 |
| fashion_mnist | label_skew | +0.08 [-0.14, +0.30] | +0.05 [-0.20, +0.30] | -0.03 [-0.11, +0.05] | 0/4/1 |
| kmnist | iid | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0/5/0 |
| kmnist | label_skew | +0.00 [+0.00, +0.00] | -0.02 [-0.07, +0.03] | -0.02 [-0.07, +0.03] | 0/4/1 |

![Paired differences](first_round/paired_differences.png)

The complete [paired differences](first_round/paired_differences.csv) also compare random, fixed exploration and closest against Top-K and retain every per-seed delta. Results do not justify choosing a universally best controller from one round.

## Detector/controller observations

Values below are per-job means across five seeds, except activated jobs (count out of five). “Concentrated but improving” counts ready Normal-state checks blocked by the validation-progress condition. It demonstrates that concentration alone is insufficient under the implemented rule, without claiming the blocked cases were true/false harmful collapse.

| Dataset | Distribution | Policy | Jobs triggered | Triggers | Exploring client-rounds | Outside choices | Concentrated/improving checks | Worst client accuracy % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mnist | iid | Adaptive V1 | 0/5 | 0.0 | 0.0 | 0.0 | 4.6 | 77.03 |
| mnist | iid | Adaptive V2 | 0/5 | 0.0 | 0.0 | 0.0 | 4.6 | 77.03 |
| mnist | label_skew | Adaptive V1 | 0/5 | 0.0 | 0.0 | 0.0 | 17.0 | 53.67 |
| mnist | label_skew | Adaptive V2 | 0/5 | 0.0 | 0.0 | 0.0 | 17.0 | 53.67 |
| fashion_mnist | iid | Adaptive V1 | 0/5 | 0.0 | 0.0 | 0.0 | 2.2 | 62.70 |
| fashion_mnist | iid | Adaptive V2 | 0/5 | 0.0 | 0.0 | 0.0 | 2.2 | 62.70 |
| fashion_mnist | label_skew | Adaptive V1 | 3/5 | 0.6 | 1.8 | 1.0 | 11.0 | 45.70 |
| fashion_mnist | label_skew | Adaptive V2 | 3/5 | 0.6 | 2.2 | 1.0 | 11.2 | 45.74 |
| kmnist | iid | Adaptive V1 | 0/5 | 0.0 | 0.0 | 0.0 | 12.6 | 48.01 |
| kmnist | iid | Adaptive V2 | 0/5 | 0.0 | 0.0 | 0.0 | 12.6 | 48.01 |
| kmnist | label_skew | Adaptive V1 | 1/5 | 0.2 | 0.6 | 0.0 | 8.8 | 38.16 |
| kmnist | label_skew | Adaptive V2 | 1/5 | 0.2 | 0.8 | 0.2 | 8.6 | 38.12 |

V2 observed planned durations were **[3, 4]** rounds and chosen probabilities spanned **0.3682569176981584–0.5222570424982024**. Its episode summaries contain **4** episodes, **4** with completed cooldown follow-up; remaining episodes retain truncated status and observed counts. The [episode CSV](first_round/v2_episodes.csv) preserves actual horizons and available endpoint/mean validation values. Those before/after values are descriptive and are not used as rewards or causal estimates.

A plateau can reflect convergence or insufficient data/model capacity. Local label-restricted validation can also disagree with general held-out performance. Consequently, warnings and trigger counts are not ground-truth collapse diagnoses. The [per-client outcomes](first_round/per_client.csv) retain unequal client outcomes hidden by means.

## Work, communication and runtime

Each job executed **480 local optimizer steps**, **240 selected model contributions**, and **720 discovery model sends** (matching receives), with **zero selected-model payload retransmission**. All 180 jobs executed **86,400 optimizer steps**, **43,200 contributions**, and **129,600 discovery sends**. This is full-model exchange, not gradients or distillation.

Total measured sent discovery model payload was **13,193,280,000 bytes** (12.287 GiB). Do not double-count matching received bytes as additional exchanges. This is **application payload accounting**, not measured network wire traffic; local MPI may use shared-memory transport. Every policy, including random, pays dense discovery in this implementation, so this round cannot demonstrate communication savings from peer selection.

The table pools 30 jobs/policy across datasets and distributions and is descriptive. Training-runtime values use the existing MPI timing boundary; launcher wall time also includes process startup. The sum of launcher durations across the matrix was **448.9 seconds** (7.48 minutes), excluding setup, software verification, pilot and analysis. Cache state, OS scheduling and sequential thermal variation remain possible runtime confounds.

| Policy | Mean algorithm seconds | Mean launcher seconds | Mean logging KiB/job | Mean metadata KiB/job |
| --- | --- | --- | --- | --- |
| Top-K | 0.893 | 2.485 | 650.0 | 46.6 |
| Random | 0.892 | 2.496 | 651.2 | 46.6 |
| Fixed exploration | 0.899 | 2.495 | 658.7 | 46.6 |
| Closest | 0.889 | 2.500 | 752.9 | 46.6 |
| Adaptive V1 | 0.895 | 2.497 | 872.6 | 46.6 |
| Adaptive V2 | 0.896 | 2.492 | 891.7 | 46.6 |

V2 may increase controller logging/metadata traffic even though model payload counts match. These logical JSON byte counters are not wire overhead. Library/runtime details are retained in every raw manifest (e.g. MPI: `4.1.2` binding).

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
- Exact package sources and experiment driver are saved with the raw protocol. Both source and submitted configuration hashes were checked before execution; raw dataset checksums were rechecked after the matrix. 180 jobs passed record coverage, eligibility, pairing, model-checkpoint presence and work-budget audits.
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
