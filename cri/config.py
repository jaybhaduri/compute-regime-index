"""Every number a person chose, in one place."""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DOCS = ROOT / "docs"
CACHE = ROOT / ".cache"

SKYPILOT_GIT = "https://github.com/skypilot-org/skypilot-catalog"
SKYPILOT_RAW = "https://raw.githubusercontent.com/skypilot-org/skypilot-catalog/master/catalogs/v8/{}/vms.csv"
GRP_URL = "https://gpurentalprices.com/api/price-index.json"  # CC BY 4.0
SCREENER_URL = ("https://raw.githubusercontent.com/renshuBTC/compute-screener/"
                "main/data/gpu_index_daily.csv")  # CC BY 4.0, comparison only

# SkyPilot catalogs used, and the tier each belongs to.
HYPERSCALERS = ("aws", "gcp")
NEOCLOUDS = ("lambda", "runpod", "nebius", "fluidstack", "vast", "verda")
STOCK_LISTS = ("shadeform", "fluidstack", "vast")  # these list only what can be rented now
SKYPILOT_PROVIDERS = tuple(dict.fromkeys(HYPERSCALERS + NEOCLOUDS + STOCK_LISTS))
# Same company under two names in the two sources.
ALIASES = {"datacrunch": "verda"}
# Large hyperscalers in the gpurentalprices feed: administered prices, kept out of the rental index.
ADMINISTERED = {"aws", "gcp", "azure", "oracle"}

SKUS = ("A100", "H100", "H200", "B200")
MAX_GAP_WEEKS = 13      # a price unseen for longer than this breaks the chain
MAX_WEEKLY_MOVE = 0.70  # largest weekly log move: bigger spot moves are dropped, bigger rental moves are spread over weeks

MODEL_START = "2023-07-30"  # first week with an open-market H100 price
BURN_IN_WEEKS = 52          # no score is reported before the model has seen a year of data
HORIZONS = {"1 month": 1, "3 months": 3, "6 months": 6, "12 months": 13}  # in 4-week steps

# Residual-value illustration. These are assumptions, not measurements.
RESIDUAL = dict(opex_share=0.25,        # running cost as a share of today's rent
                ageing_per_year=0.20,   # rent lost each year as newer chips arrive, on top of the index
                discount_rate=0.15,
                earning_years=3.0)      # useful earning life still left on the valuation date
