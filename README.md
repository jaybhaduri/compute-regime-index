# Compute Regime Index

A daily 0–100 score for the GPU rental market: is it in **glut** (0), **balanced** (50) or **scarcity** (100), and how likely is each?

- **See it:** download the repo and open [`docs/index.html`](docs/index.html) in a browser.
- **Plain-English explanation:** [`OUTLINE.md`](OUTLINE.md)
- **Paper:** [`paper/main.pdf`](paper/main.pdf). `python paper/experiments.py` reproduces every table from the frozen data in `paper/`
- **Exact method, limits and sources:** [`METHODOLOGY.md`](METHODOLOGY.md)

It uses free data only. No accounts or keys are needed.

## Run it

```
pip install -r requirements.txt
python -m cri update      # read today's prices and publish today's value
python -m cri build       # recompute from stored data, without publishing
python -m cri backfill    # rebuild all price history from the public archives (slow)
python -m unittest discover -s tests
```

GitHub runs `update` every day at 15:30 UTC (`.github/workflows/daily.yml`) and commits the result.

## Files

| File | What it holds |
|---|---|
| `data/published.csv` | The official record. One row per day, never rewritten |
| `data/latest.json` | Everything about the newest value: probabilities, forwards, volatility, residual bands, scoreboard |
| `data/history.csv` | Weekly history, rebuilt after the fact using only data up to each week |
| `data/observations.csv` | The weekly price readings behind it all |
| `data/anchor.json` | The dollar level each GPU index was fixed at on the base date |

## Credits

GPU rental price data by [gpurentalprices.com](https://gpurentalprices.com), CC BY 4.0, reduced to weekly provider prices. Earlier history and cloud spot prices from the [SkyPilot catalog](https://github.com/skypilot-org/skypilot-catalog).

H100 comparison data in `paper/` by [Compute Screener](https://github.com/renshuBTC/compute-screener), CC BY 4.0.

## Licence

The code is under the [MIT licence](LICENSE). Price data keeps the terms of its sources, listed above and in `METHODOLOGY.md`.

## Disclosure

The author runs Capa.Cloud, a GPU cloud provider that may benefit from higher rents. No Capa.Cloud price is an input. This is a prototype, not a benchmark for settling contracts, and not investment advice.
