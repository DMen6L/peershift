# After Round 2: evaluate useful interventions before learning a selector

Review date: 2026-11-30. Scope: choose a bounded next methodological increment after mixed exposure/validation results. Inspected current README/PROJECT_PLAN, detector.py, adaptive.py, adaptive_v2.py, SECOND_ROUND.md and the existing differentiating-results review. No training, downloads, tuning or application/test/dependency/roadmap/result edits were performed. Only this assigned brief was written.

## Recommendation and local evidence

First improve the link between warnings and useful actions through a controlled intervention-utility audit. Preserve V1/V2 as named frozen baselines. A learned selector is a plausible later experimental policy, but currently lacks a clearly validated reward, suitable decision data and a controlled evaluation design. It would add a new learning problem rather than automatically solve existing trigger limitations.

Round 2 established that N/K changes warning exposure and that exploration can help or harm the local validation objective. At N6/K1 both controllers had lower mean final local validation loss than Top-K across the three tasks; N6/K2 means were higher across all three. V2 made more outside-pool choices but had mixed results versus V1. These observations challenge any rule that treats larger warning margins as automatically deserving stronger intervention. They do not identify harmful collapse, optimal policies or generalization effects.

The inspected controllers are rule-based: V1 uses fixed episode parameters and V2 maps warning margins to frozen episode parameters. Follow-up validation losses are logged descriptively, not used as a learned reward or update. Documentation still calling these features missing is stale; changing that prose does not supply methodological evidence.

## Two inspected original methodological sources

1. [Beygelzimer et al., Contextual Bandit Algorithms with Supervised Learning Guarantees, AISTATS 2011](https://proceedings.mlr.press/v15/beygelzimer11a/beygelzimer11a.pdf): formalizes contextual action selection where feedback is available only for the chosen action, and develops exploration/policy-learning guarantees under its stated setting. This motivates distinguishing contexts, actions and observed rewards; its guarantees are not a claim about PeerShift.
2. [Wang, Agarwal and Dudik, Optimal and Adaptive Off-policy Evaluation in Contextual Bandits, ICML 2017](https://proceedings.mlr.press/v70/wang17a/wang17a.pdf): studies estimating target-policy value from another policy's logs, including importance-weighted and doubly robust estimators and their uncertainty. Appropriate action support/propensities and statistical assumptions matter; outcome logs alone are not interchangeable counterfactual labels.

PeerShift differs from a simple independent-context recommendation problem: choosing a peer changes the receiver model, later similarities, other clients' future information and subsequent contexts. A contextual bandit can be an engineering heuristic here, but ordinary off-policy estimators/regret statements do not automatically identify its long-horizon effect. No published guarantee or result is transferred to this project.

## Three ranked next steps

### 1. Audit immediate intervention utility from common frozen states

Benefit: answers whether warnings identify a useful available action before increasing controller complexity. Effort: a small explicitly offline diagnostic; no runtime policy change initially.

Predeclare checkpoint rounds, eligible warning/nonwarning groups and an observation cap before new runs. At a selected client-round, retain the same receiver and candidate post-training snapshots. Compare receiver-local validation losses after two alternative one-peer merges: the existing Top-K choice and a documented outside-pool choice. Define immediate relative action benefit as loss after the Top-K merge minus loss after the outside merge. Keep averaging weights and source snapshots identical across branches. Use independent diagnostic randomness without consuming the live learner's RNG or updating its trajectory.

This comparison isolates immediate action differences at the specified state, not long-term recovery. If every candidate is scored, call it an offline oracle/candidate-utility diagnostic and count every extra validation pass. Dense discovery already supplies snapshots but does not make evaluations free. Do not quietly deploy a hindsight best-peer choice as though it had the original information/work budget. Sampling one inside/outside action instead has sampling uncertainty and needs repetitions/seeds.

Include nonwarning checkpoints as well as warning events; evaluating only alarms cannot show whether useful interventions were missed. Treat utility labels as operational outcomes for this action/horizon, not ground-truth harmful-collapse labels. Use the same declared local validation objective across alternatives, with no held-out test access. The existing before/after-own-model benefit alone is insufficient: both branches can improve on the own model while one is worse than continuing Top-K.

For a later H-round fork, replay both alternatives from a complete network checkpoint and freeze subsequent policy definitions. Capture all ranks' models, optimizers, batch iterator permutation/cursor, generator states, controller histories and policy RNGs; a torch generator state alone cannot reconstruct an already-generated sampler permutation at its current cursor. Branch changes propagate through the network, so receiver-only replay does not reproduce the full evolving environment. Report the additional computation and limit the causal claim to that specified simulator intervention protocol.

### 2. Test a declared calibration/action rule on fresh validation-controlled data

Benefit: reduces structural N/K sensitivity and harmful dose choices while retaining interpretability. Effort: bounded analysis and a separately preregistered comparison.

Use diagnostic development runs to test whether entropy relative to an explicit N/K/window reference, prior validation trends or candidate-score gaps predict immediate action benefit. Keep the current absolute-concentration rule as a baseline; baseline-relative concentration measures a different property and should be named accordingly. Distinguish useful specialization from low diversity without assuming either is always beneficial.

Freeze any candidate calibration, horizon, validation objective and decision threshold on development/controller-validation evidence, then compare on fresh seeds/allocations with V1, V2, Top-K, random and a fixed-exploration baseline. Keep one actual peer, local work, data access and discovery accounting matched. Separate development reward data from evaluation validation samples if repeated optimization would otherwise overfit the same small validation set. Reserve untouched held-out evaluation for final reporting; do not choose the rule that reproduces Round 1's favorable test differences. Report null/adverse effects and uncertainty at the seed level.

### 3. Add a learned binary action policy only as an optional later experiment

Benefit: tests whether context-conditioned choices improve on a calibrated simple rule; effort: materially larger, because data collection, action support and evaluation must be specified.

Start with the small action set {sample inside Top-K, sample outside Top-K}, not a neural model selecting arbitrary peer IDs, probabilities and episode lengths simultaneously. Context may include only information available before selection: N/K/window geometry, prior concentration/progress, past observed rewards and accounted candidate-score features. Reward can initially be the observed immediate receiver-validation loss reduction for the chosen merge, or a separately specified fixed-horizon objective. This is a proxy for local utility, not global generalization. Declare scaling/clipping and any cost penalty; extra information, evaluations and learned-update time must be counted.

Collect randomized action data with known nonzero probabilities where both actions are available; log context, action/peer, feasible set, exact branch/conditional-peer probability, reward timing, model/round identity and policy version. For action-level evaluation, distinguish branch propensity from the probability of choosing a specific peer. V1/V2 logs offer selected-action outcomes but no observed alternative outcomes and deterministic zero action support outside their gate; they are not a ready-made unbiased training/evaluation dataset for arbitrary learned decisions.

Keep learned-policy training/evaluation separation at whole-run/seed/trajectory level rather than randomly splitting correlated client-round rows. Compare against fixed rules and the same-architecture data-free/random or constant-action control. Log model updates/weights and seed streams for serial/MPI reproducibility. Nonstationarity and network interference must remain explicit; consider a frozen learned policy evaluated on fresh online trajectories before claiming an improvement. Preserve V1/V2 code, semantics and raw results throughout.

## Unresolved questions and limits

Which objective should be protected: local specialization, a broader task or a weighted tradeoff? Does immediate reward predict longer-horizon effect? Is available candidate information worth its discovery/evaluation cost? Are there enough independent trajectories to learn a robust action rule rather than fit three seeds? What does the learned policy do when no outside pool exists or observations are unfamiliar? These decisions precede meaningful learned-selector implementation.

No run artifacts beyond the saved Round 2 summaries were reanalyzed into new empirical claims. Browsing successfully retrieved the two original methodological papers; their contexts/guarantees differ from this evolving decentralized learner. This review recommends staged validation, not a claim that learning a controller cannot work or that any calibration will improve outcomes.
