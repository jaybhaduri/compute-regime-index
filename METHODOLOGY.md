# Methodology

## Data

| Source | Used for | From | Terms |
|---|---|---|---|
| [gpurentalprices.com](https://gpurentalprices.com/data) | On-demand prices by provider | Jul 2026 | CC BY 4.0 |
| [SkyPilot catalog](https://github.com/skypilot-org/skypilot-catalog) git history | On-demand prices (Lambda, RunPod, Nebius, FluidStack, Vast, Verda) and AWS/GCP spot prices | Dec 2022 | The catalog repo states no licence; the main SkyPilot project is Apache-2.0 |

**Not used:** Ornn. Its terms bar using its data, including the free API, to calculate, validate or benchmark another index. Silicon Data and Platts are licensed products. No Capa.Cloud price is an input.

Chips: A100 80 GB, H100, H200, B200. Prices are US dollars per GPU-hour, reduced to one reading per series per week (weeks end on Sunday; the current week updates daily).

## Signals

1. **Rent:** log price change of the same product at the same provider, averaged within a provider, then equally across providers. AWS, Azure, GCP and Oracle are excluded because their list prices are administered. Shadeform is excluded as a reseller. A price with no new reading counts as unchanged for up to 13 weeks, then leaves. Single moves above 0.70 in logs are counted in weekly instalments of at most 0.70. Until 29 December 2026 they were dropped, which let a provider raise its price in steps, return in one jump and leave the rises in the index. No rental price had ever triggered that rule, so no past value changes.
2. **Spot:** the same calculation on AWS and GCP interruptible prices, matched region by region across US regions. Here moves above 0.70 are still dropped as relistings.

Where both sources cover a provider's GPU, the newer source takes over from its first reading.

**Dollar levels** are chain-linked. Each chip was anchored once, on the week ending 27 Dec 2026, to the mean of the middle half of provider prices, averaged over 13 weeks. After that only matched price changes move it.

## Model

A three-state hidden Markov model with Gaussian signals. The signals are 4-week log changes. A diagonal covariance is estimated separately for each state.

- Estimation is MAP-EM (Baum-Welch with priors). Priors on 4-week moves: rent −3%, 0, +3%; spot −5%, 0, +5%; states lasting about 26 weeks. The prior counts as 6 observations for means, 12 for variances and 13 for transitions.
- Weekly values come from four interleaved non-overlapping 4-week histories, each weighted a quarter in estimation, so overlapping data is not counted four times.
- Only **filtered** probabilities (data up to that week) are published. Every historical week re-estimates the model on data up to that week. The first 52 weeks are not reported.
- Score = 100 × P(scarcity) + 50 × P(balanced).
- Expected duration = 4 weeks ÷ (1 − p_kk).
- The forward integrates over all regime paths exactly: Σ_k [π Pʰ]_k · E[S | state k at the horizon].
- Volatility is the annualised standard deviation of the next 4-week rent move, including uncertainty about the state.
- The score range is the lowest and highest result across four alternative priors and leaving out each provider in turn. It is a sensitivity range, not a statistical confidence interval.

## Residual bands

Simulated rent paths, less running costs, discounted. Assumptions are in `cri/config.py` (`RESIDUAL`). They are placeholders to be replaced with lender or resale data.

## What was left out, and why

| A fuller design would use | Here | Why |
|---|---|---|
| Daily changes | 4-week changes, updated daily | Posted prices move in occasional jumps; one-week moves flagged single price changes as regimes |
| Spot-to-12-month term spread | Not included | No free history of term prices |
| Utilisation and time-to-fill | Not included | No free history. Counts of rentable offers were tested: too noisy, and no change to the score |
| Cross-chip spread | Shown as separate chip indices, not a signal | Too few providers before July 2026 |
| Outside drivers (DRAM, hashprice) | Not included | Free sources restrict reuse or do not add enough history |
| A test against a market forward curve | Tested against "no change" and "average trend" | Curve history is licensed |

## Known limits

- The priors were set by someone who knew how 2024–2026 turned out, and the 4-week step was chosen after seeing weekly results. The reconstructed history is therefore not a true out-of-sample test. The clean record starts with the first row of `data/published.csv`.
- Before July 2026 rent rests on at most five providers, and in late 2023 on none, so one company can hold more than 25% of the vote. Now each of about 20 has about 5%.
- There is one full cycle in the data. Transition probabilities depend heavily on the priors.
- Past forecasts have been too low on average at every horizon.
- A provider could still raise its price, vanish for more than 13 weeks and return lower. The rise would stay in the index.
- Posted prices are quotes, the second-lowest rung of the usual input hierarchy.
- This is a prototype. It has no independent administrator, calculation agent or assurance, and should not be used for settlement.
