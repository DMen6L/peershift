# First non-IID increment: controlled label allocation

Review date: 2026-11-29. Scope: advisory choice of the next data-partition feature on the current serial/MPI learning baseline. No training, downloads, application edits or experiment-result analysis were performed.

## Recommendation

Implement fixed-size controlled label skew on a separate feature branch based on the verified current MPI work, for example `feat/non-iid-partitions`. Merge/stabilize prerequisite MPI changes first, or explicitly branch from that dependency and retarget after merge. This changes which examples each client sees; it reuses the current models, four selection policies, averaging, MPI transport, diagnostics and CLI. It is not an alternative to MPI and does not need a new distributed technology.

Keep IID as the default and its exact existing assignment unchanged. First add one understandable label-skew method with fixed per-client training and validation counts. Defer Dirichlet allocation to a later, separately specified increment.

## Two inspected primary sources

1. [McMahan et al., AISTATS 2017](https://proceedings.mlr.press/v54/mcmahan17a/mcmahan17a.pdf), section 3 MNIST setup: the authors sort examples by label, split 60,000 examples into 200 shards of 300 and assign two shards to each of 100 clients. Client sizes are equal; most clients see roughly two digits. This motivates a simple stress-test allocation, but does not mean every arbitrary shard boundary produces exactly two labels or that this centralized-FedAvg result predicts PeerShift gossip behavior.
2. [Zhang et al., ICML 2022](https://proceedings.mlr.press/v162/zhang22p/zhang22p.pdf), section 5.1: contrasts label-sorted shard allocation with distribution-based allocation of each class among clients using a Dirichlet vector. The latter can give majority, minority and missing classes. Their experiments span multiple image datasets and repeat five seeds. Their methodological definitions support distinguishing label support and proportions; reported algorithm improvements are not evidence about PeerShift.

## Choice and tradeoffs

**Controlled shards or explicit two-label supports:** easy to inspect, deterministic and suitable for preserving fixed sample budgets. Classical sorted shards can cross class boundaries; call them shards rather than guaranteeing exactly two labels. An explicit two-label quota mode can guarantee a selected support, but is an intentional adapted method with per-class capacity checks, not an exact reproduction of the canonical shard benchmark. Prefer the explicit fixed-quota mode if exactly two classes and matching validation support are desired.

**Dirichlet label skew:** supports a graded family of mixtures, but ordinary per-class sampling does not guarantee equal client sizes or positive examples from every class. Maintaining fixed train_per_client and validation_per_client requires an explicitly balanced/conditioned allocation algorithm, capacity handling and rounding rules. These affect the realized distributions. Do not hide post-hoc truncation/duplication or claim a vanilla draw preserves counts. Small concentration parameters tend to concentrate draws; large ones do not guarantee exactly IID finite datasets, and individual draws need not become monotonically more heterogeneous as the parameter changes.

## Local facts and minimum interface change

The shared helper is currently `training.training_partitions(config, train_size, test_size)`, called by both serial training and rank-zero MPI setup. It accepts sizes only, so cannot assign by class. Extend its contract with training labels (optional for the existing IID path) or a shared label-aware wrapper; validate label length/type and explicit class vocabulary. Access labels without stochastic image transforms where possible. The current MNIST provider exposes labels, while fixture datasets need a compatible label source.

MPI already broadcasts the root-prepared partition manifest. Allocate once from the same seed, save exact indices, and give every rank the same manifest; each rank still builds only its own training/validation loaders. No transport payload or collaborator semantics need change.

## Allocation and evaluation guardrails

- Keep fixed train_per_client and validation_per_client. Allocate without replacement across all clients and splits, with separate seed streams for assignment and within-class sampling. Preserve the existing official-test subset logic and seed unchanged.
- Use class-stratified local train/validation quotas from the same declared client mixture. Rounding may prevent identical proportions, so save realized counts; require sufficient train and validation examples for each supported class if claiming matched support. Small split sizes must fail clearly or use a documented weaker claim.
- Validate both total capacity and summed demand per class. Class exhaustion must produce an actionable error, not repeated samples, silent changed supports or an unbounded retry loop. Missing classes at a client are expected; missing requested labels or infeasible quotas are input errors.
- Save per-client label support, train/validation histograms, allocation method/parameters, seed, indices and globally represented classes. A three-client fixture with two classes each cannot cover all ten MNIST labels; do not silently claim complete training coverage. Keep the common ten-class test set unchanged and disclose coverage when interpreting accuracy.
- Local validation measures usefulness for the receiver's own distribution. Shared held-out test accuracy measures broader performance; these can disagree. Neither one short run nor low entropy alone proves harmful collapse. Controller design remains future work.
- Paired policy comparisons need the same allocation, initialization, batch schedules, local steps and collaborator count. Closest may use m peers while legacy policies use one: use m=1 for matched-budget comparisons unless evaluating that difference explicitly. Retain discovery accounting separately even where payloads are identical across policies.

## Ranked next steps and acceptance gates

1. Add the single fixed-quota label-skew allocator and manifest histograms. Benefit: an inspectable heterogeneous case without quantity-skew confounding; effort: modest shared data-preparation/configuration changes. Test deterministic exact counts, disjoint indices, realized label supports and capacity failures.
2. Verify every existing policy on serial and MPI with the same saved partition; inspect consumed batches and compare deterministic diagnostics/final models under existing tolerances. Preserve legacy IID outputs. Use fixture tests first and small real-data smoke runs separately; failure tests must terminate MPI jobs without hangs.
3. Only after allocation correctness, plan repeated paired IID-versus-label-skew experiments. A pilot estimates cost; final horizons/seeds and validation-only tuning rules should be recorded in advance. Dirichlet can later test whether conclusions extend beyond the initial support-restricted case.

No assigned run artifacts were supplied, so this review makes no measured claims about current learning behavior or policy superiority. Confidence is high in inspected API and source definitions; the chosen allocator's feasibility and effects require implementation/tests and subsequent experiments.
