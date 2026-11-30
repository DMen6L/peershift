# First Round results: bounded interpretation review

Review date: 2026-11-30. Scope: review saved comparative results, not alter or rerun the frozen experiments. Inspected docs/reports/FIRST_ROUND.md, per_run.csv (180 rows), paired_differences.csv (36 rows), aggregate.csv, v2_episodes.csv (4 rows), audit.json and the analysis script's controller-count definitions. No application/test/dependency/roadmap/result edits, training or new literature survey. The assigned research note is the sole output.

## Verdict

The saved results support a reproducible small comparative pilot and reveal that adaptive intervention was sparse under this protocol. They do not demonstrate V2 superiority, harmful-collapse detector validity, causal episode recovery or communication savings. This is a useful null/adverse exploratory result, not a software failure to be repaired by automatically making triggers more aggressive.

The saved audit reports 180 verified jobs with paired inputs/work/code checks. This review inspected the derived records and audit, not independently rehashed every raw artifact. Dataset/partition/policy/seed cells are complete in the per-run CSV.

## Verified local observations

### Adaptive exposure was small

Each controller has 30 jobs (three datasets × two partitions × five seeds), containing 7,200 client-round selections. V1 triggered in four jobs, four triggers total, and made five actual outside-pool selections. V2 triggered in four jobs, four triggers total, and made six outside-pool selections. Both had 26 no-trigger jobs. Do not confuse a trigger with actual outside-pool sampling.

All four V2 episodes completed exploration and the five-round cooldown follow-up. Planned exploration durations are three or four rounds and probabilities range from .3682569176981584 to .5222570424982024. The four actual outside-pool episode counts are 1, 4, 0 and 1. A fully completed episode can therefore have no actual exploratory choice. Every logged episode's subsequent validation values are descriptive under continued training; declining loss is not proof that exploration caused recovery.

V1 final accuracy equals the paired Top-K value in 29/30 jobs; V2 equals it in 27/30. Both match Top-K on the joint endpoint triple of final accuracy, final test loss and mean-round accuracy in 27/30 jobs. These endpoint agreements do not by themselves prove identical full model trajectories. The defensible concise statement is that both controllers had 26/30 no-trigger jobs, so most runs lacked interventions.

### Rare triggers cannot be attributed only to validation improvement

From the analysis script, the CSV counts refer to ready checks whose state_before is Normal. Across V1: 5,952 such checks; 59 joint-warning checks; 281 concentrated-but-improving checks. Thus concentration was present in 340/5,952, approximately 5.71%, of ready Normal checks. V2 has 5,949 ready checks, 61 joint warnings and 281 concentrated-but-improving checks: 342/5,949, approximately 5.75% concentration. Warnings also require consecutive patience.

This shows that concentration gating itself was restrictive in the observed N4/K2/window setting. Local validation was a gate in the concentrated-but-improving subset, but is not a sufficient explanation for the overwhelming majority of non-trigger checks. The Top-K shortlist contains two of only three eligible peers, making reasonably diverse within-pool histories possible. Neither this structural explanation nor a validation-objective mismatch is established as the sole causal reason.

### Learning comparisons

The V2-minus-V1 mean final accuracy is exactly zero in four dataset/partition cells, -0.029296875 percentage points for Fashion-MNIST label skew and -0.01953125 points for KMNIST label skew. Both latter nominal paired t intervals include zero. Six condition-level means are descriptive summaries, not six independent inferential replications or evidence that the policies are equivalent.

Random-minus-Top-K label-skew mean differences are:

- MNIST: +9.462890625 percentage points; five positive paired seed deltas; nominal interval approximately [+2.97,+15.96].
- Fashion-MNIST: +5.95703125 points; five positive deltas; nominal interval approximately [+1.02,+10.90].
- KMNIST: +3.076171875 points; four positive and one negative delta; nominal interval approximately [-1.43,+7.58].

These observations motivate testing information mixing under this specific small label-skew allocation. They do not establish that random choice universally beats similarity, or that any observed Top-K deficit is harmful collaborator collapse. There are only five independent seed pairs per condition, intervals rely on a small-sample mean model, and many comparisons were inspected without correction.

## Interpretation and costs

Local controller-validation examples share the receiver's restricted label support, while the common test subset spans the global task. Continued local improvement can coexist with poorer shared-task accuracy. The present pilot does not independently quantify how often that objective disagreement explains missed useful interventions; it is a hypothesis for new diagnostics. Validation64 and test512 also introduce sampling noise.

The label-skew allocation changes pooled examples/class frequencies as well as per-client distribution; IID/non-IID differences do not isolate redistribution. Within-condition policy pairing remains useful. All methods pay dense full-snapshot discovery, with identical actual model-transfer and local-step budgets. Higher diversity or more beneficial mixing cannot establish communication savings here. Additional adaptive log traffic and small timing differences are overhead observations, not evidence of system speedup.

Zero nominal intervals from identical paired endpoint values represent zero variability in those observed differences; they are not universal certainty about V1/V2 or unseen seeds/topologies. Episode outcomes are selected by the controller's trigger conditions and elapsed time includes ongoing optimization, preventing a causal interpretation of pre/post changes.

## Three ranked improvements for a subsequent protocol

1. **Measure trigger eligibility before adding controller complexity.** Benefit: isolates lack of exposure from ineffective interventions; effort: small offline diagnostic/synthetic work plus a separately planned validation-only pilot. Report full Normal-state cross-tabs of concentration × progress, warning streak lengths, warmup/reset exclusions and entropy/loss margins. Compare predeclared history/patience/threshold settings using training/controller-validation only, then freeze settings for untouched evaluation. Do not lower thresholds just because this report's held-out random-policy accuracy looks better. Concentration-only and stagnation-only ablations can test the conjunction but must remain labelled heuristic variants.

2. **Test topology and allocation controls.** Benefit: examines whether results survive less constrained collaborator choice; effort: modest new experiments. Predeclare a topology/client-count comparison, for example N4 versus N6 within current resource bounds, with actual selected peers fixed at one and K chosen explicitly rather than silently changing its interpretation. Keep local sample/work budgets stated; changing N changes network-wide data/steps, so separate within-N policy effects from a pure topology claim. Add a matched pooled-sample/class-multiset IID/non-IID allocation study if the question is specifically redistribution. Use paired seeds and a frozen analysis; do not select the configuration that produces the most flattering test result.

3. **Diagnose local-versus-broader validation disagreement with an explicit information model.** Benefit: tests an important warning-signal hypothesis; effort: moderate data/analysis design. Keep existing local validation for decisions initially and add a fixed, disjoint, class-representative validation/probe set as an offline diagnostic, never drawn from held-out test examples. Record whether it is centrally available for post-hoc evaluation or shared with clients. A deployed controller using this set would have extra data/access assumptions and possibly communication costs, so evaluate it as a separate method, not a free improvement. Freeze any decision change using validation-only evidence before evaluating on untouched examples/seeds. Include uncertainty, adverse mixing and sensitivity to validation sample size.

## Remaining questions and evidence limits

Do longer/larger controlled runs expose enough intervention episodes to distinguish V2 sizing from V1? Are target gains better explained by broad mixing rather than recoverable concentration? Which local versus global objective should the detector protect? Would fixed exploration or random sampling suffice without detection overhead? These remain open. The current evidence justifies better exposure/validation diagnostics and controlled follow-up, not a claim that the core hypothesis has been confirmed or disproven.

Sources are the saved local experimental artifacts above and existing [protocol review](2026-11-30-first-round-protocol-review.md). No new external factual claims or empirical results are introduced.
