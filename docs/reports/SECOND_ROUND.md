# Second Round — differentiating client count and Top-K size

Date: 2026-11-30T15:29:51Z. **Controller-exposure diagnostic; no threshold tuning or held-out-accuracy ranking.**

## Summary

- **207/207 real MPI jobs completed**, using the unchanged First Round learning engine and controller defaults. No application/algorithm update was needed for these settings.
- All three datasets were examined under label-skew with fresh seeds **[101, 202, 303]**. Cases: **[(4, 1), (4, 2), (4, 3), (6, 1), (6, 2), (6, 3), (6, 5)]** (N/K). Top-K, V1 and V2 ran in every case; one random reference ran per dataset/seed/N and is reused across K comparisons.
- V1 activated in **32/63** jobs and V2 in **32/63**. Actual exploration-branch peer selections totalled **232** and **395**, respectively.
- All **36** full-pool negative controls passed: V1/V2 made no intervention and matched Top-K's selected peers, validation trajectory and final model tensors exactly.
- This diagnostic tests which settings expose the implemented warning conditions. It supplies **no ground-truth harmful-collapse labels** and does not establish a best controller.

## What the results mean

The differentiating test worked: K=2 produced concentration warnings in **4.5–7.8%** of ready Top-K shadow checks with four clients, versus **90.1–98.7%** with six, across the three datasets. Both controllers activated in all nine N6/K2 jobs. A fixed entropy threshold therefore has substantial sensitivity to the eligible peer population and pool geometry. These observations do not establish that the extra warnings are correct harmful-collapse detections.

Learning outcomes changed with the pool. At **N6/K1**, both adaptive variants had lower mean final local validation loss than Top-K on all three datasets, with mixed seed-level KMNIST outcomes. At **N6/K2**, both had higher mean loss on all three datasets. With four clients/K1, Fashion-MNIST and KMNIST also show that concentrated collaboration can outperform the tested exploration. Concentration plus a short progress warning is therefore insufficient to guarantee a useful intervention.

V2 selected outside the pool **395** times versus V1's **232**, but showed no consistent validation advantage. Keep both variants available; these data do not justify promoting V2 as an improvement. Some triggered episodes made no outside selection before the run ended or their random exploration draw chose the normal branch, so activation and actual intervention must remain distinct.

![Validation comparison](second_round/validation_effects.png)

The immediate outcome is a working differentiating diagnostic rather than an algorithm change. A useful next experiment would branch from the **same pre-trigger model/data/RNG checkpoint**, compare intervention against continuing Top-K for a fixed horizon, and record validation gain or harm. That would test whether a warning identifies a useful action. A separate, preregistered entropy-calibration comparison could test topology sensitivity while preserving V1/V2 and keeping held-out outcomes out of tuning. More independent seeds are needed before any broad performance claim.

## What changed, and what stayed fixed

Only client count and Top-K pool size vary within this round. The three seeds are new relative to First Round; all cases within a seed/N use identical initial weights, train/controller-validation/test indices and minibatch generators. Within N, all policy/K cells use the same pooled samples. N=6 adds clients and therefore increases total training data, work, label mix and peer information; cross-N quality changes are **not** a pure network-size causal effect.

The unchanged profile is 60 rounds, 2 local steps/client/round, batch16, hidden32 MLP, lr0.05, train128/validation64 per client, one actual collaborator, uniform self-plus-peer averaging and summed tensor-L2 similarity. Label-skew assigns four labels/client. Full-model discovery is dense. No training, detector or V2 bounds were adjusted after observing results. The six-rank timing pilot is excluded from all tables.

Source fingerprint: `dddcde44386389c0cabeb09279e4ae876856e55c78d222fb5f4012b4f844f9ab` (same as First Round). Both drivers and every submitted config were hashed before execution. Raw dataset SHA256s were checked before and after the matrix. Software verification and analysis audits are described below.

Three seeds are diagnostic replications, not a powered learning trial. Clients and rolling windows are correlated observations. Rates below describe recorded exposure; their many windows are not independent statistical replications.

## Fixed-pool reference versus observed signals

For a **fixed** uniformly sampled K-peer pool, population normalized entropy is `log(K)/log(N−1)`. This is **not expected finite-window entropy**, and dynamic Top-K membership can expose more peers than K over time. The observed shadow history always uses the actual last ten choices.

At K=2 the reference changes from **0.631 (N4)** to **0.431 (N6)**, crossing the unchanged concentration threshold of 0.5. The table quantifies that structural sensitivity without calling either topology harmful.

![Signal exposure](second_round/signal_exposure.png)

The following are **non-intervening shadow diagnostics on actual Top-K trajectories**: at round t, only completed selections/losses through t−1 enter ten-choice/six-loss windows. Initial round−1 loss is excluded. No shadow interventions, cooldown or window resets occur. A qualifying joint-warning streak is counted once when length first reaches patience3; it is an opportunity in this fixed trajectory, **not a prediction of the adaptive policy's later trajectory**. Unavailable outside pools cannot produce eligible opportunities.

| Dataset | N/K | Fixed-pool H | Ready checks (3 seeds) | Concentrated | Progress warning | Joint | Eligible streak onsets | V1 jobs active | V2 jobs active | V1/V2 outside choices |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mnist | 4/1 | 0.000 | 600 | 99.0% | 15.0% | 14.0% | 11 | 1/3 | 1/3 | 4/17 |
| mnist | 4/2 | 0.631 | 600 | 4.5% | 26.8% | 2.2% | 1 | 1/3 | 1/3 | 2/2 |
| mnist | 4/3 | 1.000 | 600 | 0.0% | 21.8% | 0.0% | 0 | 0/3 | 0/3 | 0/0 |
| mnist | 6/1 | 0.000 | 900 | 100.0% | 30.1% | 30.1% | 29 | 3/3 | 3/3 | 16/19 |
| mnist | 6/2 | 0.431 | 900 | 92.0% | 17.9% | 15.7% | 24 | 3/3 | 3/3 | 34/48 |
| mnist | 6/3 | 0.683 | 900 | 6.3% | 28.4% | 1.7% | 2 | 2/3 | 2/3 | 0/0 |
| mnist | 6/5 | 1.000 | 900 | 0.0% | 27.4% | 0.0% | 0 | 0/3 | 0/3 | 0/0 |
| fashion_mnist | 4/1 | 0.000 | 600 | 99.2% | 23.2% | 23.2% | 26 | 3/3 | 3/3 | 19/41 |
| fashion_mnist | 4/2 | 0.631 | 600 | 7.8% | 36.8% | 2.7% | 2 | 2/3 | 2/3 | 2/3 |
| fashion_mnist | 4/3 | 1.000 | 600 | 0.3% | 34.0% | 0.0% | 0 | 0/3 | 0/3 | 0/0 |
| fashion_mnist | 6/1 | 0.000 | 900 | 100.0% | 41.2% | 41.2% | 64 | 3/3 | 3/3 | 41/79 |
| fashion_mnist | 6/2 | 0.431 | 900 | 98.7% | 29.4% | 29.2% | 51 | 3/3 | 3/3 | 45/57 |
| fashion_mnist | 6/3 | 0.683 | 900 | 5.8% | 38.6% | 2.7% | 2 | 1/3 | 1/3 | 1/1 |
| fashion_mnist | 6/5 | 1.000 | 900 | 0.0% | 37.3% | 0.0% | 0 | 0/3 | 0/3 | 0/0 |
| kmnist | 4/1 | 0.000 | 600 | 99.5% | 9.3% | 9.3% | 8 | 2/3 | 2/3 | 4/15 |
| kmnist | 4/2 | 0.631 | 600 | 5.8% | 36.3% | 2.2% | 1 | 1/3 | 1/3 | 2/3 |
| kmnist | 4/3 | 1.000 | 600 | 0.0% | 30.3% | 0.0% | 0 | 0/3 | 0/3 | 0/0 |
| kmnist | 6/1 | 0.000 | 900 | 98.7% | 33.6% | 33.6% | 29 | 3/3 | 3/3 | 22/41 |
| kmnist | 6/2 | 0.431 | 900 | 90.1% | 30.6% | 28.7% | 45 | 3/3 | 3/3 | 38/66 |
| kmnist | 6/3 | 0.683 | 900 | 6.3% | 33.7% | 2.0% | 1 | 1/3 | 1/3 | 2/3 |
| kmnist | 6/5 | 1.000 | 900 | 0.3% | 34.2% | 0.3% | 0 | 0/3 | 0/3 | 0/0 |

Ready shadow counts are 600 for each N4 case and 900 for each N6 case (three seeds × clients × 50 post-warmup decisions). Both signals are required; high concentration alone does not force exploration. Progress warning means relative validation improvement ≤1%, including worsening or zero-loss convergence; it is not proof of a harmful plateau. “Outside choices” counts the actual exploration branch, not merely the Exploring state. Random is not assigned this branch and its K is unused.

### Observed K=2 concentration-rate contrast

Values are **N6 minus N4 percentage points**, calculated within each fresh seed from shadow exposure, then averaged. This is a structural/operational contrast with data/work confounds, not a causal accuracy claim.

| Dataset | Seed 101 | Seed 202 | Seed 303 | Mean difference pp |
| --- | --- | --- | --- | --- |
| mnist | +80.67 | +92.50 | +89.33 | +87.50 |
| fashion_mnist | +90.17 | +87.50 | +94.83 | +90.83 |
| kmnist | +77.67 | +85.83 | +89.33 | +84.28 |

## Live controller behavior and exclusions

![Live activation](second_round/live_activation.png)

Live controller windows reset after Exploring and gather fresh observations during Cooldown, so their ready-check denominators differ from the non-intervening shadow. The table preserves all exclusions. Ready, unready-Normal and non-Normal counts sum to all client-rounds for each live policy/case. The four ready-state signal categories sum to Ready; a trigger requires three consecutive joint warnings and an available outside pool.

| Dataset | N/K | Policy | Ready Normal | Unready Normal | Non-Normal | Concentration only | Progress warning only | Joint | Neither | Triggers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mnist | 4/1 | adaptive | 576 | 130 | 14 | 555 | 0 | 21 | 0 | 2 |
| mnist | 4/1 | adaptive_v2 | 545 | 140 | 35 | 517 | 0 | 25 | 3 | 4 |
| mnist | 4/2 | adaptive | 598 | 120 | 2 | 14 | 148 | 11 | 425 | 1 |
| mnist | 4/2 | adaptive_v2 | 598 | 120 | 2 | 14 | 148 | 11 | 425 | 1 |
| mnist | 4/3 | adaptive | 600 | 120 | 0 | 0 | 131 | 0 | 469 | 0 |
| mnist | 4/3 | adaptive_v2 | 600 | 120 | 0 | 0 | 131 | 0 | 469 | 0 |
| mnist | 6/1 | adaptive | 767 | 235 | 78 | 712 | 0 | 55 | 0 | 12 |
| mnist | 6/1 | adaptive_v2 | 819 | 210 | 51 | 780 | 0 | 39 | 0 | 7 |
| mnist | 6/2 | adaptive | 630 | 281 | 169 | 439 | 19 | 112 | 60 | 28 |
| mnist | 6/2 | adaptive_v2 | 632 | 264 | 184 | 454 | 18 | 117 | 43 | 28 |
| mnist | 6/3 | adaptive | 887 | 185 | 8 | 42 | 235 | 15 | 595 | 2 |
| mnist | 6/3 | adaptive_v2 | 886 | 185 | 9 | 42 | 235 | 15 | 594 | 2 |
| mnist | 6/5 | adaptive | 900 | 180 | 0 | 0 | 247 | 0 | 653 | 0 |
| mnist | 6/5 | adaptive_v2 | 900 | 180 | 0 | 0 | 247 | 0 | 653 | 0 |
| fashion_mnist | 4/1 | adaptive | 469 | 169 | 82 | 374 | 0 | 90 | 5 | 15 |
| fashion_mnist | 4/1 | adaptive_v2 | 449 | 170 | 101 | 365 | 0 | 80 | 4 | 14 |
| fashion_mnist | 4/2 | adaptive | 586 | 125 | 9 | 29 | 201 | 14 | 342 | 2 |
| fashion_mnist | 4/2 | adaptive_v2 | 585 | 125 | 10 | 29 | 205 | 14 | 337 | 2 |
| fashion_mnist | 4/3 | adaptive | 600 | 120 | 0 | 2 | 204 | 0 | 394 | 0 |
| fashion_mnist | 4/3 | adaptive_v2 | 600 | 120 | 0 | 2 | 204 | 0 | 394 | 0 |
| fashion_mnist | 6/1 | adaptive | 619 | 285 | 176 | 472 | 8 | 134 | 5 | 31 |
| fashion_mnist | 6/1 | adaptive_v2 | 586 | 286 | 208 | 448 | 4 | 126 | 8 | 29 |
| fashion_mnist | 6/2 | adaptive | 576 | 302 | 202 | 366 | 24 | 158 | 28 | 33 |
| fashion_mnist | 6/2 | adaptive_v2 | 574 | 293 | 213 | 380 | 17 | 156 | 21 | 31 |
| fashion_mnist | 6/3 | adaptive | 876 | 190 | 14 | 22 | 314 | 21 | 519 | 2 |
| fashion_mnist | 6/3 | adaptive_v2 | 874 | 190 | 16 | 22 | 313 | 21 | 518 | 2 |
| fashion_mnist | 6/5 | adaptive | 900 | 180 | 0 | 0 | 336 | 0 | 564 | 0 |
| fashion_mnist | 6/5 | adaptive_v2 | 900 | 180 | 0 | 0 | 336 | 0 | 564 | 0 |
| kmnist | 4/1 | adaptive | 559 | 130 | 31 | 510 | 0 | 46 | 3 | 6 |
| kmnist | 4/1 | adaptive_v2 | 559 | 125 | 36 | 510 | 0 | 46 | 3 | 6 |
| kmnist | 4/2 | adaptive | 588 | 125 | 7 | 23 | 199 | 12 | 354 | 1 |
| kmnist | 4/2 | adaptive_v2 | 587 | 125 | 8 | 23 | 197 | 12 | 355 | 1 |
| kmnist | 4/3 | adaptive | 600 | 120 | 0 | 0 | 182 | 0 | 418 | 0 |
| kmnist | 4/3 | adaptive_v2 | 600 | 120 | 0 | 0 | 182 | 0 | 418 | 0 |
| kmnist | 6/1 | adaptive | 737 | 240 | 103 | 651 | 0 | 86 | 0 | 20 |
| kmnist | 6/1 | adaptive_v2 | 772 | 219 | 89 | 703 | 0 | 69 | 0 | 15 |
| kmnist | 6/2 | adaptive | 603 | 296 | 181 | 371 | 32 | 122 | 78 | 28 |
| kmnist | 6/2 | adaptive_v2 | 535 | 303 | 242 | 312 | 24 | 133 | 66 | 34 |
| kmnist | 6/3 | adaptive | 888 | 185 | 7 | 33 | 282 | 15 | 558 | 1 |
| kmnist | 6/3 | adaptive_v2 | 887 | 185 | 8 | 33 | 281 | 15 | 558 | 1 |
| kmnist | 6/5 | adaptive | 900 | 180 | 0 | 0 | 305 | 3 | 592 | 0 |
| kmnist | 6/5 | adaptive_v2 | 900 | 180 | 0 | 0 | 305 | 3 | 592 | 0 |

State classification here uses `state_before`: the trigger selection begins in Normal and switches to Exploring before peer selection. Exploring/Cooldown occupancy and frozen V2 episodes remain available in [controller transitions](second_round/live_transitions.json) and raw traces. Baselines have no live controller records; their zero counters mean “not running,” not evidence of a negative detection.

## Validation outcomes, not held-out model selection

The existing engine still writes test metrics for reproducibility, but **this analysis does not access or summarize test accuracy/loss**. The table uses only local controller-validation losses. Lower loss is better; a negative difference favours the displayed policy for this observed local validation metric. Within N/K, paired differences compare identical data and budgets. Across N, class mix and information differ. These observations are not estimates of causal collapse recovery.

Each delta is **mean ± sample SD across three seeds**, followed by the three individual seed differences in ascending seed order. No significance tests or confidence claims are made. The same random reference is reused across K within N; repeated appearances are not additional independent random runs.

| Dataset | N/K | Top-K mean loss | V1 − Top-K | V2 − Top-K | Random − Top-K (reused) |
| --- | --- | --- | --- | --- | --- |
| mnist | 4/1 | 0.8063 | -0.2843 ± 0.4925 (+0.0000, -0.8530, +0.0000) | -0.2536 ± 0.4392 (+0.0000, -0.7608, +0.0000) | -0.0270 ± 0.5545 (+0.3321, -0.6655, +0.2525) |
| mnist | 4/2 | 0.8912 | +0.0063 ± 0.0110 (+0.0000, +0.0190, +0.0000) | +0.0063 ± 0.0110 (+0.0000, +0.0190, +0.0000) | -0.1119 ± 0.0693 (-0.0934, -0.0537, -0.1886) |
| mnist | 4/3 | 0.8407 | +0.0000 ± 0.0000 (+0.0000, +0.0000, +0.0000) | +0.0000 ± 0.0000 (+0.0000, +0.0000, +0.0000) | -0.0614 ± 0.0551 (-0.0060, -0.0618, -0.1163) |
| mnist | 6/1 | 1.1455 | -0.5479 ± 0.1480 (-0.6540, -0.6108, -0.3788) | -0.5965 ± 0.0991 (-0.6886, -0.6091, -0.4916) | -0.3046 ± 0.0154 (-0.3185, -0.3072, -0.2881) |
| mnist | 6/2 | 0.6072 | +0.1749 ± 0.0195 (+0.1526, +0.1833, +0.1888) | +0.1995 ± 0.1168 (+0.1072, +0.3309, +0.1604) | +0.2337 ± 0.0356 (+0.1949, +0.2650, +0.2411) |
| mnist | 6/3 | 1.0061 | +0.0000 ± 0.0000 (+0.0000, +0.0000, +0.0000) | +0.0000 ± 0.0000 (+0.0000, +0.0000, +0.0000) | -0.1652 ± 0.1642 (-0.0083, -0.3358, -0.1513) |
| mnist | 6/5 | 0.8189 | +0.0000 ± 0.0000 (+0.0000, +0.0000, +0.0000) | +0.0000 ± 0.0000 (+0.0000, +0.0000, +0.0000) | +0.0220 ± 0.0161 (+0.0311, +0.0034, +0.0314) |
| fashion_mnist | 4/1 | 0.5556 | +0.2607 ± 0.1761 (+0.0761, +0.2791, +0.4268) | +0.3419 ± 0.2775 (+0.0714, +0.3282, +0.6260) | +0.2317 ± 0.0965 (+0.3401, +0.1550, +0.2001) |
| fashion_mnist | 4/2 | 0.9012 | +0.0131 ± 0.0227 (+0.0000, +0.0393, +0.0000) | +0.0162 ± 0.0205 (+0.0093, +0.0393, +0.0000) | -0.1139 ± 0.1797 (+0.0031, -0.3207, -0.0241) |
| fashion_mnist | 4/3 | 0.8229 | +0.0000 ± 0.0000 (+0.0000, +0.0000, +0.0000) | +0.0000 ± 0.0000 (+0.0000, +0.0000, +0.0000) | -0.0356 ± 0.0495 (+0.0163, -0.0822, -0.0410) |
| fashion_mnist | 6/1 | 1.1602 | -0.4213 ± 0.0302 (-0.3897, -0.4242, -0.4498) | -0.3871 ± 0.0939 (-0.3336, -0.3322, -0.4955) | -0.2969 ± 0.0618 (-0.2559, -0.2668, -0.3679) |
| fashion_mnist | 6/2 | 0.6360 | +0.1244 ± 0.0575 (+0.1815, +0.1253, +0.0664) | +0.0983 ± 0.0513 (+0.1573, +0.0730, +0.0646) | +0.2273 ± 0.0355 (+0.2430, +0.2522, +0.1867) |
| fashion_mnist | 6/3 | 0.8874 | -0.0062 ± 0.0108 (+0.0000, +0.0000, -0.0187) | -0.0062 ± 0.0108 (+0.0000, +0.0000, -0.0187) | -0.0241 ± 0.0595 (+0.0066, -0.0927, +0.0138) |
| fashion_mnist | 6/5 | 0.8337 | +0.0000 ± 0.0000 (+0.0000, +0.0000, +0.0000) | +0.0000 ± 0.0000 (+0.0000, +0.0000, +0.0000) | +0.0296 ± 0.0283 (+0.0198, +0.0075, +0.0614) |
| kmnist | 4/1 | 0.7500 | +0.0420 ± 0.0572 (+0.0000, +0.1071, +0.0188) | +0.6000 ± 0.5213 (+0.0000, +0.9412, +0.8589) | +0.3188 ± 0.0691 (+0.3977, +0.2901, +0.2687) |
| kmnist | 4/2 | 1.0908 | -0.0003 ± 0.0005 (+0.0000, -0.0008, +0.0000) | -0.0003 ± 0.0005 (+0.0000, -0.0008, +0.0000) | -0.0220 ± 0.0865 (-0.1212, +0.0172, +0.0380) |
| kmnist | 4/3 | 1.1042 | +0.0000 ± 0.0000 (+0.0000, +0.0000, +0.0000) | +0.0000 ± 0.0000 (+0.0000, +0.0000, +0.0000) | -0.0354 ± 0.0307 (-0.0104, -0.0260, -0.0697) |
| kmnist | 6/1 | 1.1972 | -0.3197 ± 0.3132 (-0.5642, +0.0333, -0.4281) | -0.0666 ± 0.4528 (-0.5894, +0.1914, +0.1983) | -0.1053 ± 0.2233 (-0.2549, +0.1514, -0.2125) |
| kmnist | 6/2 | 0.9149 | +0.0386 ± 0.0772 (-0.0473, +0.0608, +0.1024) | +0.1486 ± 0.0689 (+0.1079, +0.1097, +0.2281) | +0.1769 ± 0.0855 (+0.1515, +0.1070, +0.2722) |
| kmnist | 6/3 | 1.2122 | -0.0192 ± 0.0332 (+0.0000, -0.0575, +0.0000) | -0.0193 ± 0.0335 (+0.0000, -0.0580, +0.0000) | -0.1204 ± 0.1754 (-0.0794, -0.3126, +0.0309) |
| kmnist | 6/5 | 1.0577 | +0.0000 ± 0.0000 (+0.0000, +0.0000, +0.0000) | +0.0000 ± 0.0000 (+0.0000, +0.0000, +0.0000) | +0.0341 ± 0.0281 (+0.0093, +0.0284, +0.0647) |

## Controls, costs and interpretation limits

- K=N−1 full-pool cases cannot explore outside the pool. 36 exact V1/V2 controls passed, including final model-tensor equality; random has the same marginal uniform distribution there but different candidate ordering can give different seeded choices.
- Every N4 job used 480 local steps, 240 model contributions and 720 discovery sends; N6 used 720 steps, 360 contributions and 1,800 sends. Model payload retransmissions were zero. Policy comparisons within N match work; N4 and N6 totals do not.
- The sum of observed MPI launcher durations was **717.7 seconds (11.96 minutes)**. Startup/cache/OS effects remain; this is single-host MPI and does not measure network wire overhead or multi-host behavior.
- Label-skew pooled class frequencies and image assignments change with N. Top-K candidate membership also changes during learning. The fixed-pool reference alone therefore cannot determine measured gate exposure or validation outcomes.
- Warning exposure is not detector accuracy. A plateau may reflect convergence, model/data limits or validation noise; concentration may be useful specialization. No real precision/recall is claimed.

## Verification

Independent tester checks before the matrix passed: **287 backend tests** in the standard suite and **287 in the strict learning/MPI suite (no skips)**, plus **14 frontend Node tests**. A fresh selection-simulator CLI run and a second process produced the same 1,000 eligible selections. Five focused diagnostic regression tests cover entropy geometry, historical-only validation windows, warning streaks/unavailable pools and frozen-config tamper rejection. The final results audit checks all 207 complete jobs, within-N data/initialization pairing, validation trajectories and 36 exact full-pool controls. No controller, learning or frontend code was changed for Second Round.

The main agent completed a separate raw-data recomputation: 2,637 artifact digests, 63,720 selections, 16,200 shadow decisions, 38,880 live controller records, 189 paired differences, 69 aggregate cells and 36 exact full-pool controls passed. First-trigger timings also match the paired Top-K shadow before interventions change trajectories; see [main-agent provenance](second_round/verification.json). After the earlier usage-limit interruption, the **independent tester also completed the final numeric audit: PASS**, including all 207 validation means, 69 aggregates, 189 differences, shadow/live cross-tabs, 36 exact controls, 18 pairing groups and the archive checksum. See [independent verification](second_round/verification_independent.json). Separately, all 2,400 First Round artifact hashes and its driver hash still match.

```sh
uv run --project backend pytest backend/tests
uv run --project backend --extra learning --extra mpi pytest backend/tests --require-learning
uv run --project backend peershift simulate --config backend/configs/default.toml --output /tmp/peershift-fresh-output
```

## Artifacts and reproduction

- [Frozen protocol](second_round/protocol.json), [audit and checksums](second_round/audit.json), [per-run metrics](second_round/per_run.csv), [aggregate means/SDs](second_round/aggregate.csv).
- [Top-K shadow summaries](second_round/baseline_shadow.csv), [every shadow decision](second_round/shadow_rounds.csv), [paired validation differences](second_round/validation_deltas.csv), [full-pool exact controls](second_round/full_pool_controls.csv), [validation curves](second_round/validation_curves.json).
- Raw results: [`backend/runs/second-round-2026-11-30/`](../../backend/runs/second-round-2026-11-30/), including all configs, traces, summaries, models, sources and process records. This root is ignored by Git; retain/share it separately.
- Portable raw archive: [`second-round-2026-11-30.tar.gz`](../../backend/runs/second-round-2026-11-30.tar.gz), 125,642,295 bytes; SHA256 `ede0428d00f74371f534d055f6c7fd2d21518921d8f224bdae88faf0b291cd5e`. The adjacent `.sha256` file records the digest. Dataset caches are separate. The archive is also ignored by Git.
- [Protocol review](../research/2026-11-30-differentiating-round-protocol.md), [independent results interpretation](../research/2026-11-30-differentiating-round-results.md). First Round files remain intact.

```sh
uv run --project backend --extra learning --extra mpi python scripts/second_round.py prepare --output backend/runs/second-round-reproduction
uv run --project backend --extra learning --extra mpi python scripts/second_round.py pilot --output backend/runs/second-round-reproduction
uv run --project backend --extra learning --extra mpi python scripts/second_round.py run --output backend/runs/second-round-reproduction
uv run --project backend --extra learning --extra mpi --with matplotlib python scripts/analyze_second_round.py --input backend/runs/second-round-reproduction --output docs/reports/second_round_reproduction
```

Use the existing cached datasets or prepare them using the [dataset instructions](../../frontend/README.md#additional-datasets). Existing runs are protected and hash mismatches stop execution. The raw First Round protocol is a dependency for preparing this exact follow-up; the frozen study intentionally keeps that comparison's engine/data/profile identity.
