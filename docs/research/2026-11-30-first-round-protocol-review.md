# First comparative round: protocol review

Date: 2026-11-30. Scope: inspect the proposed bounded comparative matrix and verify two additional dataset formats. Read README, PROJECT_PLAN, shared training/MPI setup, partition interface, learning primitives and saved controller documentation. No dataset downloads, training, benchmark results or application changes were performed. This is methodological advice; the parent owns the frozen protocol and launches.

## Verified dataset fit: four primary sources

- [Official Fashion-MNIST repository](https://github.com/zalandoresearch/fashion-mnist): 60,000 training and 10,000 test images, 28×28 grayscale, ten clothing classes. Designed as an MNIST-format replacement.
- [Official Kuzushiji-MNIST repository](https://github.com/rois-codh/kmnist): KMNIST has 60,000/10,000 28×28 grayscale images and ten character classes, with 6,000/1,000 examples per class. It is distinct from Kuzushiji-49 and Kuzushiji-Kanji, which do not fit the existing ten-output classifier unchanged.
- [Torchvision FashionMNIST API](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.FashionMNIST.html) and [KMNIST API](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.KMNIST.html): each supports train/test selection, transforms, explicit downloading and dataset-specific cache directories.

Therefore both datasets fit the present flatten-784-input, ten-output MLP with the same ToTensor preprocessing. This is an architectural compatibility conclusion, not evidence that one optimizer/model setting is equally effective across tasks. Each dataset is a separate experiment; identically numbered labels do not share semantics across clothing, modern digits and historical characters. Do not mix these datasets across clients under a common ten-class target without a separate multi-task design.

The proposed shared dataset registry must serve serial, MPI and dashboard callers; preserve MNIST default behavior and exact IID index/random-stream logic. Verify metadata label extraction and cached loading for both new providers, and retain root-only MPI downloads. Record provider names, split sizes, transform/version and dataset identity; format compatibility alone does not verify installed-loader behavior.

## Reviewed revised matrix

Use the parent's revised **N=4, K=2**, with one actual collaborator for every method. Six policies: Top-K-pool sampling, random, fixed exploration p=.1, closest m=1, adaptive V1 and V2. Three datasets × two partitions × six policies × seeds [11,22,33,44,55] = 180 sequential four-rank jobs.

Proposed shared settings: 60 rounds, two local steps, batch16, hidden32, training128/validation64 per client, common test512, SGD lr=.05, summed tensor-L2 and uniform self-plus-one-peer averaging. Label skew uses four labels per client. Controller defaults and V2 mapping remain frozen, without per-dataset tuning.

This revision matters: N=3/K=1 would make Top-K and closest m=1 equivalent under common metric/averaging. With N=4/K=2, Top-K samples among two nearest peers, closest picks the nearest, and exploration has one outside-pool candidate. All methods retain equal local work and actual collaborator count.

Per job, training uses 4×60×2 = 480 optimizer steps, nominally 7,680 example presentations (full batch16), 240 selected contributions and 60×4×3 = 720 dense discovery transfers. The 180-job matrix uses 86,400 optimizer steps and nominally 1,382,400 training example presentations. These counts exclude evaluations and process startup. With evaluation initially and after every round, test forwarding alone totals 180×4×61×512 = 22,487,040 examples. Test and validation evaluation may dominate wall time.

## Important limitations and controls

**Small topology:** three eligible peers offer little collaborator diversity. K=2 naturally limits the Top-K baseline; the controller's entropy warning is partly structural. Sixty rounds allow warmup/intervention cycles mechanically but do not guarantee triggers or demonstrate collaborator collapse. No-trigger, incomplete-episode and harmful-exploration outcomes must remain valid results.

**Different global training pools:** cyclic N=4/L=4 label supports use sixteen slots across ten labels, repeating six classes twice and four once. With equal per-support quotas, pooled label-skew training contains 64 examples for repeated classes versus 32 for the rest; IID uses a different random sample pool. Thus policy comparisons within a dataset/partition/seed are controlled, but IID-versus-label-skew contrasts also change pooled examples/global class mix. Describe this confound rather than attributing the whole difference to client redistribution. A later matched-pool allocation study could isolate that question.

**Limited data:** validation64 is only sixteen examples per supported class in label skew, and test512 is a small common subset. Noisy validation can trigger episodes; a common test subset induces correlation among clients. The five run seeds, not four clients or sixty rounds, are independent replication units. Do not pool clients/rounds as hundreds of independent samples or claim dataset-level universality from these three related small-image tasks.

**Evaluation leakage:** freeze all metrics, seeds, settings, episode definitions and decision rules before inspecting test curves. A pilot may estimate runtime/resource failure only; do not modify learning settings based on observed accuracy. If operational budgets change, revise/freeze the complete matrix before its final runs and retain the excluded pilot provenance. No post-hoc best-round or best-dataset policy selection using held-out scores.

**Cost:** every current MPI policy acquires all frozen models and reuses selected snapshots. Report identical dense discovery cost honestly; extra adaptive benefit cannot establish communication savings in this backend. Keep actual payload, logical encoded control/log sizes and measured runtime separately labelled. Runtime includes system variation; do not present one launch's timing as a robust speedup.

## Outcome and report definitions

Primary endpoint: per run, mean final test accuracy across four clients, then five-seed mean, sample standard deviation (ddof1), minimum and maximum. Use percentage points for accuracy differences. Include similarly aggregated final test loss and predeclare any trajectory summary (e.g. normalized trapezoidal test-accuracy area over rounds0..59), rather than choosing it after results. Client spread is descriptive within-run information.

For each dataset/partition, compute paired seed differences against the same Top-K run; summarize those five differences directly. Also show V2-minus-V1. Avoid independent-sample error calculations for paired runs. Five seeds give limited uncertainty resolution; no uncorrected many-comparison significance claims or claims that a positive mean proves superiority.

Report per-seed training/exchange/discovery budgets; trigger counts, state occupancy, actual outside-pool selections and complete/truncated episodes; validation-benefit distribution; payload/control/log bytes and job runtime. Synthetic trace tests assess controller mechanics separately. Real experiments lack ground-truth harmful-collapse labels, so do not report real detector precision/recall or causal episode-recovery effects.

Keep a frozen protocol, code/content revision and dirty-state provenance, dependency/MPI versions, raw resolved configs/manifests/partitions/logs, per-job status/exit code and structured per-seed/aggregate CSVs plus FirstRound Markdown findings. Predeclare runtime cap and failure retry rule. Preserve failed attempts, never silently omit slow/low-scoring jobs, and identify incomplete paired comparisons if a run cannot finish. Resume should skip only fully validated jobs matching the frozen protocol/code identity.

## Three ranked recommendations

1. **Verify dataset adapters before freezing.** Benefit: adds task variety without architecture confounding; effort: small shared registry/config/UI integration. Validate cache separation, label metadata, disjoint partitions, serial/MPI parity and unchanged MNIST behavior through the tester.
2. **Freeze the revised N4/K2 matrix after a runtime-only pilot.** Benefit: distinct policies and bounded executable work; effort: bounded orchestration/provenance. Estimate whole-matrix time including MPI startup/evaluation, run sequentially with a cap, and retain every job status. Keep default adaptive thresholds explicitly untuned.
3. **Report paired exploratory evidence, including null/adverse results.** Benefit: answers whether further controlled work is warranted; effort: structured summaries over existing artifacts. Restrict conclusions to observed small-task settings and flag the topology, data-pool and uncertainty limitations above. Plan larger/matched-pool or network experiments only after these observations are reviewed.

No empirical policy rankings are available from this review. Dataset source facts were verified; runtime, trigger frequency, parity of newly added providers and scientific outcomes remain untested.
