# Third Round results: utility and learned binary selection

Review date: 2026-11-30. Scope: bounded interpretation of saved validation/controller/probe results. Inspected THIRD_ROUND.md and third_round/{per_run.csv,aggregate.csv,validation_deltas.csv,utility_calibration.csv,audit.json,protocol.json}. No held-out test fields were read or ranked, no literature expansion or training/tuning occurred, and no application/test/roadmap/raw/derived-result files were changed. This assigned note is the sole output.

## Verdict and verified scope

The saved audit reports 72 completed jobs with heldout_metrics_consumed=false. The frozen profile contains three datasets, N6/K1 and N6/K2, four policies, seeds606/707/808 and fixed learning/controller/bandit settings. The report states that independent probes never supplied selector feedback; LinUCB updated from only the actual chosen live merge's local-validation reward. This review checked the derived tables and protocol, not every underlying implementation test or raw source hash.

The evidence supports a functioning diagnostic and an implemented learned policy with context-dependent positive/adverse local-validation observations. It does not establish that learned choice improves generalization, detects harmful collapse, or is better than a matched non-learning action schedule. Preserving V1 as a default and all variants as explicit experimental options is reasonable; this round supplies no evidence-based mandate to promote the learned selector.

## Verified learning observations

For adaptive_bandit minus paired Top-K final macro receiver-local validation loss (negative is lower):

| Dataset | K1 mean difference | K2 mean difference |
| --- | --- | --- |
| MNIST | -.001484 | +.159461 |
| Fashion-MNIST | -.109470 | +.092265 |
| KMNIST | -.334312 | +.115534 |

K1 has six lower-loss and three higher-loss dataset/seed pairs, two improvements and one worsening in each task. K2 has no lower-loss and nine higher-loss pairs. MNIST/K1's mean is particularly small compared with its seed differences, which range from about -.217 to +.287. Lower means in three task cells do not constitute three independent proofs of benefit or validate a universal ranking.

The report records 327 actual bandit outside choices and 2,398 learned updates, versus V1's 212 and V2's 306 outside choices. Different gating, single-action/cooldown schedules, learning and dose all change together. A learned versus V1/V2 difference therefore cannot be attributed specifically to learning the two reward models.

Final validation is evaluated on the same restricted local set that supplies controller/bandit feedback. It is an operational outcome for that objective, not an independent out-of-sample estimate of the learned policy's decision quality. Repeated reward updates can adapt to noise in a small fixed set. Held-out metrics remaining sealed is appropriate; it also means this diagnostic intentionally leaves broader generalization unresolved.

## Verified immediate-utility calibration

The calibration CSV's Top-K baseline rows contain these sampled paired probes:

- K1 sustained warnings: 23 helpful outside merges among39 checks (about59%); nonwarnings:12/231 (about5%). Weighted mean immediate outside advantage is approximately+.168 for warning checks versus-.654 for nonwarnings.
- K2 sustained warnings:1/12 helpful (about8%); nonwarnings:5/258 (about2%). Weighted mean warning-check outside advantage is approximately-.624, versus-.668 for nonwarnings.

Utility is the inside-merge loss minus outside-merge loss, evaluated from the same receiver/candidate snapshots. Thus positive utility means the sampled outside alternative immediately improves this receiver's local objective relative to the sampled inside alternative. The K1 observations show useful descriptive separation of warning versus nonwarning samples; they do not guarantee a useful action at every warning or a later benefit.

Magnitude matters as well as helpful frequency. For Fashion-MNIST/K1 warning points, eight of14 outside merges help, yet mean utility is approximately-.0124: larger adverse changes offset the helpful majority. Selecting thresholds using helpful percentages alone could favor an action with unfavorable expected magnitude.

These are five scheduled checkpoint rounds per client per job, not an exhaustive assessment of all possible trigger states or all candidate peers. Each check samples one peer from each pool; the other candidates' utility is unobserved. Baseline shadow warnings have no live intervention/reset feedback, and the adaptive/bandit policies subsequently visit different states. Clients/checkpoints share training histories and validation data, so39 or231 checks are not independent replications. Conditional sampled-action utility must not be relabelled harmful-collapse precision or false-positive rate.

## Objective and evaluation limitations

The learned reward compares the actual merged model with the pre-merge own model; the probe compares an outside merge with a Top-K merge. Both inside and outside can improve on the own model while outside is worse than inside. Maximizing the chosen-merge reward need not maximize the probe's relative advantage, and a linear contextual model may be misspecified. This mismatch is a hypothesis supported by definitions, not an established explanation for K2 harm.

No algorithm here directly optimizes long-horizon recovery or global-task generalization. Peer actions change future model/similarity states, so a one-step reward model and standard contextual-bandit assumptions do not identify every downstream network effect. Dense discovery equalizes model payload counts at fixed N; extra evaluation, selection updates and logging remain real computational costs. Shared snapshot availability does not make extra probe passes free.

The report's frozen profiles and retained adverse K2 cells strengthen interpretability, but three fresh seeds, small sample subsets and short runs remain diagnostic. Cross-dataset pooled mean losses combine distinct scales/tasks and should remain secondary descriptive summaries. No reclassification, threshold change, reward adjustment or performance-based policy promotion was undertaken in this review.

## At most three bounded recommendations

1. **Add a matched-schedule no-learning control before crediting learning.** Benefit: separates contextual adaptation from extra mixing or cooldown; effort: a small separately frozen experiment. Compare LinUCB against a constant/random binary decision rule with the same readiness/cooldown rules, exploration floor and one-peer/data/work budgets. Report actual doses and overhead; do not post-hoc match only successful trajectories. Preserve both K1 and adverse K2 cases and show all paired seeds.
2. **Audit reward/utility alignment on development-only data.** Benefit: clarifies which objective the selector is learning; effort: bounded saved-log analysis and, if needed, preregistered probe collection. Compare chosen-action reward, sampled relative utility, action scores and resulting local loss using effect magnitudes as well as signs. Define any new advantage-based training target as a separate policy with explicit extra information/evaluation cost. Keep future evaluation seeds/examples untouched until its specification is fixed; never feed existing probe alternatives into the current method retrospectively.
3. **Test persistence and broader objectives under explicit access assumptions.** Benefit: distinguishes immediate specialization effects from sustained useful collaboration; effort: limited predeclared checkpoints/forks or a disjoint representative-validation diagnostic. Multi-round forks require complete network/optimizer/batch/RNG/controller state and matched alternative horizons. Broader validation data must be separate from held-out test and labelled offline/shared/local, with acquisition costs stated. No causal recovery claim should exceed the precise controlled intervention implemented.

## Open questions and evidence basis

Does learning beat a constant-action control at comparable realized dose? Do local rewards align with longer-horizon relative utility or broader task objectives? Can repeated local-validation feedback overfit? Are enough independent trajectories available for reliable comparison? The current data cannot settle these questions.

Evidence consists of the saved Third Round artifacts and the earlier [utility/bandit protocol review](2026-11-30-utility-bandit-protocol.md). No new empirical outcome, external guarantee or scientific superiority claim is introduced.
