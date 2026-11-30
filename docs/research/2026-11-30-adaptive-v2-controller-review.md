# Adaptive V2: trigger-margin episode sizing review

Date: 2026-11-30. Scope: bounded static design review of a separately selectable adaptive_v2 policy. Inspected README.md, PROJECT_PLAN.md, adaptive.py, serial/MPI integration points and ADAPTIVE_EXPLORATION.md. No experiments, application/test/configuration edits or empirical performance comparisons were performed.

## Verdict and evidence boundary

The proposed V2 is a reasonable small research variant: retain V1's joint local-history trigger and state machine, but choose bounded exploration probability/duration once at intervention start. It remains a hand-written rule, not a learned controller or scientifically validated estimate of collapse severity. Existing V1 documentation already states that concentration can be natural and insufficient progress can include convergence, noise or worsening; adjusting intervention magnitude does not resolve those ambiguities.

No new external research is necessary to define the software contract. The prior [peer-similarity evidence review](2026-11-01-peer-similarity-evidence.md) motivates investigation, but supplies no validated mapping from entropy/loss warnings to probability or duration. Any claim that the settings are more realistic or superior requires controlled experiments.

## Observed V1 contracts to preserve

AdaptiveController consumes only completed peer choices and post-aggregation local validation losses; initial evaluation and current pre-aggregation/test values do not enter trigger decisions. Its full windows, fresh-observation warmup and conjunction patience gate intervention. Normal/Cooldown choose Top-K with zero exploration. Exploration uses the same existing fixed-exploration sampler and independent RNG streams. When exploration ends, controller-only windows reset and refill during cooldown; no new warning can trigger until sufficient fresh baseline observations exist. Outside-pool absence suppresses intervention. These are mechanical controls V2 should share, not tune incidentally.

V1 currently accepts finite thresholds in 0..1, including zero. Its actual fixed probability/duration, logs and seeded trajectories must remain unchanged when policy=adaptive. A shared refactor is acceptable only with explicit regression verification. Baseline policies must likewise preserve behavior.

## Recommended mapping and numerical edge cases

Let H be ready controller entropy, H_t the concentration threshold, I the current relative-improvement statistic, and I_t its insufficient-improvement threshold. Evaluate severity from the observations on the actual triggering round (the warning completing patience), not the maximum/average of earlier warnings. Both signals must already satisfy V1's trigger.

Use clipped trigger margins:

- concentration margin `C = clip((H_t - H) / max(H_t, 0.01), 0, 1)`;
- progress margin `P = clip((I_t - I) / max(I_t, 0.01), 0, 1)`;
- combined `S = (C + P)/2`.

The 0.01 denominators are fixed, disclosed numerical/scaling floors, not validated thresholds. They avoid epsilon-scale amplification for configured thresholds close to zero. At exact thresholds both margins are zero and the minimum episode still runs. At H_t=H=0, concentration margin is zero by this margin definition even though absolute concentration is maximal: there is no measured distance beyond a zero threshold. This is a coherent documented convention, not an absolute risk score. An alternative special-case absolute concentration interpretation would be a different mapping and must not remain implicit.

For I_t=.01, a flat trace I=0 already saturates P at one; worsening often saturates too. Therefore the proposed mapping does not finely distinguish stagnation from worsening at default settings. At I_t=0 the scale floor allows gradual negative-improvement margins instead of an immediate epsilon-induced jump to one. Reject non-finite observations/statistics rather than coercing them into severity; retain V1's finite-observation behavior. Keep input settings finite and bounds valid.

Map to an episode:

`p = 0.25 + 0.50*S`

`duration = 2 + floor(3*S + 0.5)`

Clamp the computed S and resulting bounds for roundoff; define duration rounding explicitly rather than using language-default bankers' rounding. Representative points: S=0 gives p=.25/duration2; S=.5 gives p=.5/duration4; S=1 gives p=.75/duration5. If bounds become configuration, require positive bounded probabilities, finite ordered endpoints and positive ordered integer durations. Equal endpoints may intentionally reduce V2 to a constant episode.

Freeze S, p and duration for the complete episode, including its trigger-round selection. Do not rescore during Exploring, reward successful exchanges, extend on worsening, or exit early after improvement in V2. Such changes would confound this bounded variant.

## Episode observations and accounting

Existing controller records should add V2-specific episode ID, trigger round, individual/combined margins, scale conventions, chosen probability/duration and remaining selections. Keep actual outside-pool choices distinct from Exploring occupancy: the coin need not explore during every episode selection.

An optional episode outcome can reuse existing validation observations: save the trigger's preceding recent-half mean, completed Exploring losses, final Exploring loss, and a fixed cooldown observation summary. Name actual round intervals and sample counts. These are descriptive trajectories under different time horizons, not causal estimates of exploration benefit; do not reuse the existing immediate pre/post-aggregation benefit name. No additional evaluations or held-out-test feedback are needed.

If a run ends during Exploring/Cooldown, mark the episode incomplete/truncated with observed counts. Do not fabricate its missing endpoint or include it as a fully completed recovery. All diagnostic outcomes remain excluded from future episode sizing; baseline windows still reset on exploration completion exactly as V1.

Each round still uses one selected contribution, existing local training steps and dense MPI snapshot discovery. V2 changes intervention frequency/duration and may affect timing/log size, but does not add training steps, candidate probes or model-payload exchanges. Compare total matched-run budgets rather than assuming episodes themselves have equal exploration dose.

## Three ranked recommendations

1. **Add only selectable trigger-time sizing.** Benefit: isolates the proposed mechanism; effort: small controller/settings integration. Validate endpoints, near-zero thresholds, exact-threshold warnings, half-step duration boundaries, invalid values, unavailable pools and fixed episode parameters. Check earliest triggering and cooldown/fresh-window timing against V1.
2. **Preserve fair trajectories and auditable episodes.** Benefit: makes software differences interpretable; effort: moderate serial/MPI logging and regression coverage. Verify V1 records/choices unchanged, V2 serial/MPI equality for IID/label-skew fixtures, one-peer counts and held-out-test perturbation independence. Do not permit different datasets/seeds/budgets behind named comparison presets.
3. **Evaluate the added complexity before claiming improvement.** Benefit: tests whether sizing adds value beyond a fixed V1 intervention; effort: subsequent bounded paired experiments. Freeze mapping/settings using validation-only pilot decisions, then compare Top-K, fixed exploration, V1 and V2 across matched paired seeds. Report accuracy/loss, distribution of immediate benefits, trigger rates, episode lengths and actual outside-pool choices, including null/adverse outcomes. A probability-only or duration-only ablation can later distinguish the two coupled changes.

## Remaining uncertainty

It is unknown whether trigger margins predict useful exploration dose, whether varying probability and duration jointly helps, and whether local validation specialization aligns with shared held-out performance under label skew. Severe concentration may be appropriate and a zero-loss plateau may need no intervention. Neither this review nor passing controller tests establishes that V2 improves learning or detects harmful collapse.
