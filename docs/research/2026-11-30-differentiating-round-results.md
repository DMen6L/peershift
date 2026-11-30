# Differentiating Second Round: local-evidence review

Review date: 2026-11-30. Scope: interpret the completed N/K exposure diagnostic using saved validation/controller results only. Inspected SECOND_ROUND.md and second_round/{protocol.json,audit.json,per_run.csv,aggregate.csv,baseline_shadow.csv,validation_deltas.csv,full_pool_controls.csv}, plus the [protocol review](2026-11-30-differentiating-round-protocol.md). No held-out test fields were read or ranked, no training/tuning was performed, and no application/tests/results were edited. This assigned review is the only output. No new literature survey was needed.

## Verdict

The round establishes that the unchanged software can produce substantially different warning exposure and actual exploration under different N/K configurations. It also supplies useful positive and adverse local-validation observations. It does not establish harmful-collapse detection accuracy, causal episode recovery, generalization improvement, an optimal topology or V2 superiority.

The saved audit reports all 207 jobs completed, 18 dataset/seed/N cross-K pairing cells verified, and 36 exact full-pool controls passed. Its heldout_metrics_consumed flag is false. This review checked derived counts and paired deltas, not independently recomputed every raw checksum or checkpoint comparison.

## Verified observations

### Exposure changes without changing thresholds

Top-K shadow diagnostics describe actual unmodified baseline trajectories using only completed observations. N4/K2 concentration rates are 4.5%, 7.8% and 5.8% for MNIST/Fashion-MNIST/KMNIST, whereas N6/K2 rates are 92.0%, 98.7% and 90.1%. This is consistent with the fixed uniform-pool entropy reference crossing the .5 threshold: log(2)/log(3) approximately .631 versus log(2)/log(5) approximately .431. It is not a complete explanation because observed short histories, changing candidate membership and model trajectories also matter.

K1 shadow concentration is near 99–100% for both client counts. K3 concentration is generally low, and full-pool exposure cannot permit intervention because outside-pool availability is false. High concentration is therefore partly a structural consequence of the baseline selection rule and detector normalization, not direct evidence of harmful behavior.

Full-pool V1/V2 cases make no intervention and exactly match paired Top-K selected peers, validation trajectory and final tensors in all 36 controls. This confirms a useful software negative control. It does not establish that full-pool collaboration is universally desirable; random has the same marginal selection distribution there but need not have the same seeded choices because candidate ordering differs.

### Actual intervention is now observable

Each adaptive policy has 63 jobs; V1 and V2 each activate in 32. V1 logs 184 triggers and 232 outside-pool choices; V2 logs 177 triggers and 395 outside choices. V2 therefore makes substantially more actual exploratory choices despite slightly fewer triggers. This demonstrates a changed intervention dose, not greater detector accuracy or benefit. Live histories/reset paths differ after intervention, so identical active-job counts do not imply identical warning/episode sequences.

Report readiness exclusions and live signal denominators separately from shadow. A baseline shadow streak is an opportunity on its own fixed trajectory; it is not a counterfactual prediction of when the live adaptive run will trigger after previous interventions. Ready decisions and overlapping windows are dependent observations, not independent replications.

### N6/K1 and N6/K2 have different local-validation consequences

Mean final receiver-local validation loss differences, policy minus paired Top-K, are:

| Dataset | V1 N6/K1 | V2 N6/K1 | V1 N6/K2 | V2 N6/K2 |
| --- | --- | --- | --- | --- |
| MNIST | -.5479 | -.5965 | +.1749 | +.1995 |
| Fashion-MNIST | -.4213 | -.3871 | +.1244 | +.0983 |
| KMNIST | -.3197 | -.0666 | +.0386 | +.1486 |

Lower loss is better for this local objective. At K1 the means are lower on all three datasets; across nine dataset/seed pairs V1 has eight negative deltas and V2 seven. At K2 the means are higher on all three; V1 has eight positive deltas and V2 nine. K2 thus provides an adverse local-validation case despite abundant intervention exposure. More intervention cannot be used as a success criterion.

Random also has higher mean local-validation loss than K2 Top-K for all three N6 datasets, but lower means than K1 Top-K. This supports investigating task-specific information mixing versus specialization. It does not prove the observed adaptive effects arise solely from one causal mechanism, or describe held-out generalization.

### V2 versus V1 is mixed

At N6/K1, mean V2-minus-V1 validation loss is -.0486 for MNIST, +.0342 for Fashion-MNIST and +.2531 for KMNIST. At N6/K2, it is +.0246, -.0261 and +.1100 respectively. Each cell contains three paired seeds; all seed differences are retained in the source CSVs. These observations do not support calling V2 uniformly better. Nor do they isolate whether probability sizing or duration sizing caused a difference: both change together, and resulting trajectories/episodes change.

## What remains unidentified

Local label-restricted validation is both the progress signal and the reported outcome. Improvement or worsening on that objective does not automatically describe performance on the global class distribution. No independent harmful-collapse labels or intervention utility oracle were supplied, so real detector precision/recall is undefined. A plateau can reflect convergence/noise, and concentrated collaboration can be useful specialization.

Within dataset/N/seed, K and policy cells are paired on indices, initial models and minibatch schedules. Across N, total data/work, pooled class frequencies, image identities and information sources change; comparisons cannot isolate a pure network-size effect. The study uses only three fresh seeds, small local splits, 60 rounds and one host. These support a mechanism diagnostic rather than a powered learning trial. Dense discovery also makes model payload budgets equal across policies at a given N, ruling out a communication-saving conclusion.

Calibration should not silently normalize away all K differences: selecting within one versus several useful peers is itself an algorithmic distinction. Conversely, a universal entropy threshold across N/K should not be presented as the same rarity or anomaly level. Any future detector must declare whether it detects absolute diversity restriction, unusually concentrated behavior relative to its policy, recoverable learning stagnation, or some combination.

## At most three proposed follow-ups

1. **Calibrate warning interpretation using validation-only controls.** Benefit: separates expected policy concentration from potentially useful intervention opportunities; effort: bounded offline/synthetic analysis plus a separately frozen pilot. Compare the present absolute entropy signal with a declared N/K-aware baseline-relative signal, retaining complete gate cross-tabs and full-pool negative controls. Use training/controller-validation data only, predeclare settings and then evaluate fresh seeds without adapting them mid-matrix. Do not pick thresholds to maximize the reported Second Round validation advantage or manufacture more triggers.

2. **Test intervention dose with fixed-rule ablations in both K1 and K2.** Benefit: distinguishes blanket mixing from adaptive episode-sizing mechanisms; effort: small bounded paired experiment. Compare V1, probability-only sizing, duration-only sizing and V2, with actual single-peer budgets and local work matched. Preserve adverse K2 cases and report actual outside choices/episode horizons. A fixed-exploration comparator at a predeclared dose helps assess whether joint detection adds value. The purpose is to examine benefit/harm tradeoffs, not select only the configuration favorable to V2.

3. **Separate specialization objectives from broader validation diagnostics.** Benefit: determines whether local loss is the appropriate protection target; effort: explicit additional data/evaluation design. Add a fixed class-representative validation set disjoint from training, controller-validation and held-out test, initially as an offline diagnostic with no feedback. Record access assumptions and any communication/evaluation overhead. A controller allowed to use that information becomes a separately named method. Keep future confirmatory evaluation examples untouched until the diagnostic/calibration contract is frozen.

These are advisory experiments, not roadmap changes. No thresholds or reported outcomes were changed as part of this review. The main established result is structural exposure sensitivity plus heterogeneous local-validation effects, including adverse intervention outcomes—not validated harmful-collapse diagnosis.
