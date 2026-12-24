import glob
import re
from pathlib import Path

# Load base defaults first, then user override if it exists (mirrors pypsa-eur pattern).
# To customise a run: copy config/config.default.yaml → config/config.yaml and edit.
configfile: "config/config.default.yaml"

if Path("config/config.yaml").exists():
    configfile: "config/config.yaml"


# ---------------------------------------------------------------------------
# Hybrid naming:
#   RUN_DIR  = {run_name}                          — top-level output folder
#   NETWORK  = {prefix}CO2_{co2}_{target}_..._{run_name}  — file names inside
#
# The folder is kept short (just the run_name) to stay within Windows'
# 260-character path limit.  File names inside carry the full configuration
# detail so different years / modes / targets are distinguishable at a glance.
# The full configuration is also preserved in networks/config_run.yaml.
#
# build_network_name() mirrors file_name_network() in scripts/helpers.py
# but reads purely from config so the full path is known before any rule runs.
# ---------------------------------------------------------------------------

def run_name_of(cfg) -> str:
    """run.name if set, else run_name (kept for older config files)."""
    return (cfg.get("run") or {}).get("name") or cfg["run_name"]


RUN_DIR = run_name_of(config)   # output folder: outputs/single_analysis/{run_name}/

def resolution_label(resolution) -> str:
    """Canonical label for the model time step: '15min', '1h', '3h'. Empty/None/False -> '1h'.
    NOTE: keep identical copy in Snakefile and scripts/helpers.py. defined twice
    as to avoid importing the helpers script."""
    if not resolution:
        return "1h"
    m = re.fullmatch(r"\s*(\d+)\s*(min|h)\s*", str(resolution))
    if not m:
        raise ValueError(f"Invalid resolution {resolution!r}: use e.g. '15min', '1h', '3h'.")
    minutes = int(m[1]) * (60 if m[2] == "h" else 1)
    return f"{minutes // 60}h" if minutes % 60 == 0 else f"{minutes}min"

def build_network_name(cfg):
    nf = cfg["n_flags"]
    flag_map = [
        ("biogas",       "B_"),
        ("central_heat", "H_"),
        ("renewables",   "RE_"),
        ("electrolysis", "H2_"),
        ("meoh",         "MEOH_"),
        ("methanation",  "METH_"),
        ("symbiosis",    "SN_"),
        ("storage",      "ST_"),
    ]
    prefix = "".join(sfx for key, sfx in flag_map if nf.get(key, False))

    co2    = int(cfg["CO2_cost"])
    driver = cfg["targets"]["driver"]
    target = "tD" if driver == "demand" else "tP"

    if driver == "demand":
        H2   = int(cfg["targets"]["demand_H2"])   // 1000
        MeOH = int(cfg["targets"]["demand_meoh"]) // 1000
        CH4  = int(cfg["targets"]["demand_CH4"])  // 1000
    else:
        H2   = int(cfg["targets"]["price_H2"])
        MeOH = int(cfg["targets"]["price_meoh"])
        CH4  = cfg["targets"]["price_CH4"]
        CH4  = int(CH4) if isinstance(CH4, (int, float)) else 0

    year = cfg["En_price_year"]
    el   = cfg["max_RE_to_grid"]
    stch = "STC" if cfg["stochastic"]["stochastic"] else "DET"
    run  = run_name_of(cfg)

    resolution = (cfg.get("clustering") or {}).get("temporal", {}).get("resolution", False)
    tr = resolution_label(resolution)

    return f"{prefix}CO2_{co2}_{target}_H2_{H2}_MeOH_{MeOH}_CH4_{CH4}_{year}_El_{el}_{stch}_{tr}_{run}"


NETWORK          = build_network_name(config)
NETWORK_PATTERN  = re.escape(NETWORK)   # literal regex for wildcard_constraints
YEAR_INVESTMENT  = config["year_investment"]
YEAR             = config["En_price_year"]
TECH_DATA_YEARS  = [2020, 2025, 2030, 2035, 2040, 2045, 2050]
OUTDIR          = config["outputs_folder"]

# Years that need preprocessed inputs: always the main year + all scenario years if stochastic
_stoch_cfg = config["stochastic"]
if _stoch_cfg["stochastic"]:
    _scen = _stoch_cfg["scenarios"]
    if _scen == "pypsa_eur_link":            # planning horizons of the soft-linked project
        import sys as _sys0
        _sys0.path.insert(0, ".")
        from scripts.pypsa_eur_link import scenario_weights
        _scen = scenario_weights(str((config.get("run") or {}).get("prefix") or ""), config.get("discount_rate"))
    PREPROCESS_YEARS = sorted(set(
        [str(YEAR)] + [str(y) for y in _scen.keys()]
    ))
else:
    PREPROCESS_YEARS = [str(YEAR)]


_rh_cfg    = config.get("rolling_horizon", {}) or {}
RH_ENABLED = bool(_rh_cfg.get("enabled", False))
_rh_year_raw = _rh_cfg.get("rh_year", None)
RH_YEAR    = int(_rh_year_raw) if _rh_year_raw not in (None, "", "null") else YEAR

if RH_ENABLED:
    NETWORK         = NETWORK + "_RH"
    NETWORK_PATTERN = re.escape(NETWORK)

if RH_ENABLED and RH_YEAR != YEAR:
    PREPROCESS_YEARS = sorted(set(list(PREPROCESS_YEARS) + [str(RH_YEAR)]))

# Preprocessed market data live in a folder that depends on the site's bidding zone
# (data/Inputs_{year} for DK_1, data/{zone}/Inputs_{year} otherwise). The marker file
# sits in that folder, so moving the site to another zone triggers preprocessing.
import sys as _sys
_sys.path.insert(0, ".")
from scripts import parameters as _params


def preprocessed_marker(year):
    year = int(year)
    return f"{_params.input_data_folder(year, _params.market_zone(year))}/.preprocessed"

onstart:
    # Check whether any technology-data CSV has changed since the last download.
    # If the git blob SHA differs from the cached value, delete the local file so
    # Snakemake sees a missing output and re-runs retrieve_tech_data automatically.
    import sys as _sys
    import os as _os
    _sys.path.insert(0, ".")
    from scripts.retrieve import fetch_remote_sha, get_cached_sha
    from scripts import parameters as _p

    for _yr in TECH_DATA_YEARS:
        _csv = f"data/technology-data/outputs/costs_{_yr}.csv"
        _fname = _os.path.basename(_csv)
        _remote = fetch_remote_sha(_p.technology_data_url, _fname)
        _cached = get_cached_sha(_csv)

        if _remote is None:
            print(f"[onstart] Could not reach GitHub API — skipping staleness check for {_fname}.")
        elif _remote != _cached:
            short_old = _cached[:8] if _cached else "none"
            print(f"[onstart] {_fname} changed on remote (SHA {short_old}... → {_remote[:8]}...). Removing local copy to force re-download.")
            if _os.path.exists(_csv):
                _os.remove(_csv)
            _sha_file = _csv + ".sha"
            if _os.path.exists(_sha_file):
                _os.remove(_sha_file)
        else:
            print(f"[onstart] {_fname} is up-to-date (SHA {_remote[:8]}...).")


include: "rules/retrieve.smk"
include: "rules/build.smk"
include: "rules/solve.smk"
include: "rules/plot.smk"
include: "rules/rolling_horizon.smk"
include: "rules/pypsa_eur.smk"


rule all:
    input:
        f"{OUTDIR}/{RUN_DIR}/plots_rh/{NETWORK}.done"
        if RH_ENABLED else
        f"{OUTDIR}/{RUN_DIR}/plots/{NETWORK}.done",
    default_target: True
