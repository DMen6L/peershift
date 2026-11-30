# Differentiating round: N/K controller-exposure diagnostic

Review date: 2026-11-30. Scope: bounded methodological review of the proposed follow-up to First Round. Read current README/PROJECT_PLAN, controller implementation, original frozen runner and prior results review. No application/test/dependency/roadmap/result edits, experiments, downloads or fresh literature survey. The assigned brief is the only file written.

## Recommendation

The proposed matrix is suitable as a mechanism/exposure diagnostic: change candidate-pool size and network size while freezing the controller to determine when concentration, insufficient progress and consecutive patience permit intervention. It is not a powered learning-superiority trial or harmful-collapse ground truth. Existing training/configuration supports these cases; no controller or MPI technology change is needed. Use a new frozen experiment runner because the First Round driver hardcodes four ranks. Preserve all original source/config/result artifacts.

The design has three cached datasets, label-skew only, fresh seeds 101/202/303, policies Top-K/V1/V2 at each N/K case, plus random once per N/dataset/seed. N4 uses K1/K2/K3; N6 uses K1/K2/K3/K5. Seven cases × three adaptive/baseline policies × nine dataset/seed pairs gives 189 jobs, plus 18 random references: 207 total (90 four-rank, 117 six-rank). Fresh seeds support a new diagnostic, but do not erase the fact that this protocol was motivated by prior observations.

Freeze 60 rounds, two local steps, batch16, hidden32, training128/validation64 per client, test512, lr=.05, four labels per client, one actual collaborator, metric/aggregation and all controller settings. Any operational reduction must be recorded before the final matrix, based on runtime/resource estimates alone, not observed trigger rates or accuracy.

## What the entropy reference does and does not mean

Use `log(K)/log(N-1)` as the **population entropy reference for a fixed uniformly sampled K-peer pool**, since the current window10 exceeds the eligible counts three/five. Do not call it the expected empirical rolling entropy. Finite windows, unequal random counts, changing similarity ranks and dependence between rounds can change observed entropy. Even K1 can change partners over time as models move.

The reference values explain a useful stress condition: N4/K2 is approximately .631, above the unchanged .5 concentration threshold, whereas N6/K2 is approximately .431, below it. The same K can therefore cross the normalized threshold structurally when N changes, even if selection is perfectly balanced inside a fixed shortlist. This is a designed signal-scale diagnostic, not proof that larger networks suffer more harmful collapse. K3 gives reference1 at N4 and approximately .683 at N6. K1 gives zero for a fixed partner; full-pool K=N-1 gives reference1.

Full-pool cases are negative intervention controls: outside-pool availability is false, so V1/V2 must stay Normal and make exactly the paired Top-K choices/model updates under unchanged streams. Random at the same N samples the same full eligible set distribution, but its candidate ordering differs from full-pool Top-K, so identical seeds need not give identical choices or trajectories. Do not assert that stronger equivalence.

## Pairing, analysis and denominators

Within each dataset/N/seed, keep allocation, initialization, minibatch schedules and test subset identical across all K/policies. Random is run once per N because K does not affect it; label it as a shared reference rather than duplicate it as independent evidence in every K cell.

Changing N at fixed per-client sample/local-work budgets changes total training examples, optimizer steps, graph possibilities and label-slot allocation. Current cyclic L4 supports also change pooled class frequencies with N and use different images. Analyze within-N/K policy differences first; cross-N contrasts do not isolate a pure topology treatment.

Primary outcomes should be entirely validation/controller-based and frozen before collection:

- Complete Normal-state signal cross-tab among ready checks: concentration only, insufficient progress only, both, neither; include counts and rates with explicit denominators.
- Initial insufficient-history rounds, post-exploration fresh-window exclusions, Exploring/Cooldown occupancy, unavailable-pool status and warning-streak lengths. Distinguish state_before from state_for_selection for triggering rounds.
- Triggers per job and per available-ready Normal decision, jobs with any trigger, actual outside choices per all selections and per Exploring selections, plus complete/truncated episode counts.
- Entropy/progress distributions and margins before selection; local validation trajectories and descriptive episode endpoints with actual horizons.

No real precision/recall, causal recovery attribution, or retrospective harmful-collapse labels are justified. Rates across clients/rounds are descriptive dependent observations; use seed-level summaries and show all three seeds/ranges rather than treating thousands of decisions as independent replications. Three seeds suffice to check whether the software exposes a clear designed mechanism, not to rank policy quality robustly. If test metrics are still generated by the unmodified engine, exclude them from case selection, tuning and the primary diagnostic analysis; preserve them without selecting a flattering secondary comparison.

## Operational scope and failure controls

The matrix has 127,440 optimizer steps and nominally 2,039,040 training-example presentations. Dense discovery produces 275,400 global sends. At the existing hidden32 float32 MLP payload of 101,800 bytes, this is 28,035,720,000 application model bytes, excluding metadata/logging, matching receives and wire framing. Local MPI can use shared memory; this is not a claim of physical network volume. All methods at fixed N have equal model payload budgets regardless of actual exploration choices.

Sequential small jobs with at most six CPU ranks are bounded, but 207 launches and repeated evaluation are meaningful work. Use an explicit whole-matrix/job timeout and a runtime-only six-rank pilot before final freeze. Save source/driver/config/data hashes, randomized within-cell order, raw traces, statuses and failures, and verify pairing, work counts and full-pool negative controls. Do not alter frozen First Round artifacts.

If runtime limits require a smaller diagnostic, predeclare one dataset (prefer the dataset with prior completed episodes as an exposure-focused follow-up, explicitly acknowledging that selection basis), all seven N/K cases, all three seeds and the same policy/random rules. That reduces to 69 jobs while preserving the contrasts. Do not start broadly and drop uninteresting cells after viewing outcomes.

## Three priorities and remaining uncertainty

1. Freeze and run the N/K diagnostic with untuned controllers and full-pool negative controls. Benefit: tests whether intervention sparsity is structurally explained; effort: new runner/config manifest, not algorithm changes.
2. Report ready-state cross-tabs, streaks and availability before interpreting episode outcomes. Benefit: distinguishes failed concentration/progress/patience gates; effort: bounded saved-log analysis.
3. Use observations to define a subsequent validation-only hypothesis, not automatically lower thresholds or select a best topology from held-out scores. Benefit: protects later learning comparisons; effort: separate preregistered follow-up if warranted.

The saved First Round review establishes sparse exposure, not its cause. This protocol can describe how exposure changes under N/K conditions, but whether those interventions help generalization or detect recoverable harmful concentration remains unanswered. No new empirical outcome is claimed here.
