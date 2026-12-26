# The index in plain English

## What it is

A weather report for the GPU rental market. Other indices tell you the temperature: "an H100 costs $3 an hour today". This one tells you the season, and how sure we are of it.

There are three seasons:

| State | What is happening | Score |
|---|---|---|
| **Glut** | More GPUs than renters. Rents fall | near 0 |
| **Balanced** | Supply and demand match. Rents hold steady | near 50 |
| **Scarcity** | More renters than GPUs. Rents rise | near 100 |

## How it works

1. **Collect prices.** Every day it reads the posted rental prices of about 20 specialist GPU clouds for four chips: A100, H100, H200 and B200. It also reads what AWS and Google charge for spare capacity, which moves quickly when GPUs get tight.
2. **Compare like with like.** It only measures a change when the same company changes the price of the same chip. A cheap newcomer cannot fake a price drop. Each company gets one vote.
3. **Ask which season fits.** It looks at price moves four weeks at a time and works out which state best explains them, given what came before. One odd month does not flip the answer; a run of them does.
4. **Publish.** The three chances add up to 100% and are blended into one score. A published value is never changed.

## What you get

- **The score and the three chances**, for example "96% scarcity, 4% balanced".
- **How long a state tends to last**, and the chance of leaving it next month.
- **Rent forecasts** for 1, 3, 6 and 12 months, averaged across the three states.
- **A volatility figure**: how bumpy rents are likely to be.
- **Loan-end value ranges**: roughly what a GPU could be worth if a loan ends in a glut, a balanced market or scarcity.
- **A scoreboard** showing how wrong past forecasts were, next to two simple guesses.

## Why a lender would care

A loan backed by GPUs is safe or risky depending on the market when the renter's contract ends. A price tells you about today. The chance of each state, and what a GPU is worth in each, tells you about that day.

## What it cannot do yet

- It sees **posted prices, not signed deals**. Large private contracts are invisible to it.
- History is **short**: about three and a half years, with fewer than six companies before July 2026.
- It has **not shown that it beats a market forward curve**, because no free one exists. See the scoreboard for how it does against simple guesses. At 12 months it currently does worse than assuming no change.
- Loan-end values rest on **assumptions**, not on resale prices.
