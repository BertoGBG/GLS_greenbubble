# SPDX-License-Identifier: MIT
"""Configuration loader: reads config files at import time.

Loading order (mirrors pypsa-eur):
  1. config/config.default.yaml          — committed base defaults
  2. config/config.yaml                  — user overrides (if present, gitignored)
  3. config/n_config.default.yaml        — network component defaults (includes options: section)
  4. config/n_config.yaml                — network overrides (if present, gitignored)
  5. config/plots_config.default.yaml    — plot defaults

All optimisation settings, technology flags, stochastic scenario definitions
and demand targets are exposed as module-level variables so that any script
can do::

    from scripts import config as c
    c.n_flags        # dict of active technology flags
    c.stochastic     # stochastic scenario config block
    c.optimization   # solver and profile settings

.. note::
   Modifying this module's variables at runtime (e.g., in Snakemake wrappers)
   affects all subsequent imports within the same process, which is the
   intended behaviour for EVPI wait-and-see runs.
"""

# LOGIC for results structure

# results_folder = network(s) filename
# inside results_folder:
# - networks: dir
# - plots : dir
# network(s) filename  is defined a combination of :
# 1) n_flags, CO2_cost, demand_H2, demand_CH4, demand_meoh, max_RE_to_grid, stochastic, En_price_year (automatic)
# 2) run_name  (set by the user)

# ------------------------------------
import pandas as pd
import yaml
from pathlib import Path

_CFG_DIR = Path(__file__).resolve().parent.parent / "config"



# Keys replaced wholesale on override rather than merged key-by-key: these
# represent a coherent, internally-consistent set keyed by scenario year
# (probabilities must sum to 1, and years must match across all three dicts).
# Deep-merging them would silently mix leftover default years into the
# user's override.
# shared_capacity: a user file replaces the default groups ({} switches the feature off)
_REPLACE_WHOLESALE_KEYS = {"scenarios", "CO2_cost_s", "CO2_cost_ref_year_s", "shared_capacity"}


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base in-place and return base."""
    for k, v in override.items():
        if k in _REPLACE_WHOLESALE_KEYS:
            base[k] = v
        elif k in base and isinstance(base[k], dict) and isinstance(v, dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v
    return base


def _load_with_override(default_path: Path, user_path: Path) -> dict:
    """Load default YAML and deep-merge user override on top if it exists."""
    with default_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if user_path.exists():
        with user_path.open("r", encoding="utf-8") as f:
            _deep_merge(data, yaml.safe_load(f) or {})
    return data


# --- main run config ---
_cfg = _load_with_override(
    _CFG_DIR / "config.default.yaml",
    _CFG_DIR / "config.yaml",
)

# --- network component config (options: subsection holds former n_options.yaml) ---
_n_raw = _load_with_override(
    _CFG_DIR / "n_config.default.yaml",
    _CFG_DIR / "n_config.yaml",
)
_n_raw.pop("base", None)
_n_opt = _n_raw.pop("options", {})
_n_opt.pop("base", None)
n_config = pd.DataFrame.from_dict(_n_raw, orient="index").sort_index()
n_options = pd.DataFrame.from_dict(_n_opt, orient="index").sort_index()

# --- process config (stream state: fluid / T / P / LHV) ---
# p_config holds the PHYSICAL state of every stream; magnitudes (duties, costs,
# efficiencies) stay in technology-data / tech_inputs. See config/p_config.default.yaml.
_p_raw = _load_with_override(
    _CFG_DIR / "p_config.default.yaml",
    _CFG_DIR / "p_config.yaml",
)
p_globals = _p_raw.get("globals", {})


def _p_derive_lhv_biogas(g: dict) -> float:
    """Mass-weighted CH4 LHV of the biogas mixture.

    Derived, not configured: it follows from globals.mixtures.biogas and the
    CoolProp molar masses, so it must never be typed into the YAML where it
    could drift from the composition it is supposed to describe.
    """
    import CoolProp.CoolProp as CP
    mix = g["mixtures"]["biogas"]
    M = {sp: CP.PropsSI("M", "T", 300, "P", 1e5, sp) for sp in mix}
    M_mix = sum(mix[sp] * M[sp] for sp in mix)
    w_CH4 = mix["Methane"] * M["Methane"] / M_mix
    return g["lhv"]["ch4"] * w_CH4


def _p_resolve(value, ns: dict):
    """Resolve "${a.b}" references against the flattened globals namespace."""
    if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
        key = value[2:-1]
        if key not in ns:
            raise KeyError(f"p_config: unknown reference '${{{key}}}'")
        return ns[key]
    return value


def _p_flatten_blocks(entry: dict, skip_buses: bool = False) -> dict:
    """Collapse state/energy/model blocks into one flat field dict."""
    row = {}
    for blk in ("state", "energy", "model"):
        for k, v in (entry.get(blk) or {}).items():
            if skip_buses and k == "buses":
                continue
            row[k] = v
    return row


def _p_tsat(P_bar: float) -> float:
    """Saturation temperature of water [C] at P [bar(a)]."""
    import CoolProp.CoolProp as CP
    return CP.PropsSI("T", "P", P_bar * 1e5, "Q", 0, "Water") - 273.15


def _p_expand_circuits(raw: dict, g: dict) -> dict:
    """Expand `circuits:` into the flat "<name> min" / "<name> max" streams.

    Pressure is the input. A circuit must stay LIQUID at its operating top with
    margin -- water sitting exactly at P_sat is at its boiling point, which is not
    how a pumped loop runs. `T_max: saturation` opts into T_sat(P) instead, for the
    steam circuits to come, which do run at saturation.

    Floors must descend with at least dT_min between consecutive circuits.
    """
    margin = float(g.get("liquid_margin_K", 5.0))
    dT = float(g.get("dT_min", 10.0))
    circuits = raw.get("circuits") or {}
    out, floors = {}, []

    for name, c in circuits.items():
        P = float(c["P"])
        fluid, carrier = c.get("fluid", "Water"), c.get("carrier", "Heat")
        T_min = float(c["T_min"])
        tmax_raw = c.get("T_max")
        if tmax_raw is None:
            T_max = None
        elif isinstance(tmax_raw, str) and tmax_raw.strip().lower() == "saturation":
            T_max = _p_tsat(P)
        else:
            T_max = float(tmax_raw)

        if fluid == "Water":
            tsat = _p_tsat(P)
            top = T_max if T_max is not None else T_min
            saturated = isinstance(tmax_raw, str)
            if not saturated and top > tsat - margin:
                raise ValueError(
                    f"p_config circuit {name!r}: top temperature {top} C at {P} bar is within "
                    f"{margin} K of saturation ({tsat:.1f} C) -- the circuit would flash. "
                    f"Raise P, lower T, or declare `T_max: saturation` if it is meant to boil."
                )

        out[f"{name} min"] = {"fluid": fluid, "T": T_min, "P": P,
                              "carrier": carrier, "buses": list(c.get("buses", []))}
        if T_max is not None:
            out[f"{name} max"] = {"fluid": fluid, "T": T_max, "P": P, "carrier": carrier}
        floors.append((name, T_min))

    for (n_hi, t_hi), (n_lo, t_lo) in zip(floors, floors[1:]):
        if t_hi - t_lo < dT:
            raise ValueError(
                f"p_config: circuits {n_hi!r} ({t_hi} C) and {n_lo!r} ({t_lo} C) are closer than "
                f"dT_min ({dT} K); cascading circuits need at least that separation."
            )
    return out


def _p_build_streams(raw: dict, g: dict) -> pd.DataFrame:
    """Build the flat stream frame from `shared:` states and `processes:` ports.

    Ports inherit from a shared state via `from: "shared:<name>"` and override only
    what their unit operation changes -- normally just T and P downstream of a
    compressor. `from` deliberately does NOT inherit `buses`: a bus carries exactly
    one thermodynamic state, so inheriting bus lists is precisely how two processes
    would end up claiming the same bus with different conditions.

    Absent fields stay absent (NaN in the frame) rather than being defaulted -- the
    legacy table was heterogeneous and reproducing it exactly is what lets the
    migration be verified field-for-field.
    """
    ns = {"T_max_comp": g["T_max_comp"], "T_ambient": g["T_ambient"]}
    ns.update({f"lhv.{k}": v for k, v in g["lhv"].items()})
    ns["lhv.biogas"] = _p_derive_lhv_biogas(g)

    shared = raw.get("shared") or {}
    flat = {name: _p_flatten_blocks(e) for name, e in shared.items()}
    # heat circuits are declared by pressure and expanded into flat streams
    flat.update(_p_expand_circuits(raw, g))

    for proc, ports in (raw.get("processes") or {}).items():
        for role, spec in ports.items():
            name = spec.get("stream") or f"{proc}:{role}"
            row = {}
            parent = spec.get("from")
            if parent:
                if not parent.startswith("shared:"):
                    raise ValueError(f"p_config: {proc}.{role} `from` must be 'shared:<name>', got {parent!r}")
                key = parent.split(":", 1)[1]
                if key not in shared:
                    raise KeyError(f"p_config: {proc}.{role} inherits unknown shared state {key!r}")
                row.update(_p_flatten_blocks(shared[key], skip_buses=True))
            row.update(_p_flatten_blocks(spec))
            flat[name] = row

    frame = pd.DataFrame.from_dict(flat, orient="index")
    return frame.map(lambda v: _p_resolve(v, ns))


def _p_check_one_state_per_bus(raw: dict, frame: pd.DataFrame) -> None:
    """A bus carries exactly one thermodynamic state.

    Two processes may target the same bus only if the state they declare agrees --
    which is automatic when both inherit the same shared state. A genuine
    disagreement is not a config conflict to be resolved by ordering: it means a
    unit operation (compressor, cooler) is missing between the process and the bus,
    and the model already represents those as separate buses.
    """
    owners: dict = {}
    for name in frame.index:
        buses = frame.at[name, "buses"] if "buses" in frame.columns else None
        for b in buses if isinstance(buses, list) else []:
            prev = owners.get(b)
            if prev is None:
                owners[b] = name
                continue
            fields = ["fluid", "T", "P", "carrier"]
            a = {f: frame.at[prev, f] for f in fields if f in frame.columns}
            c_ = {f: frame.at[name, f] for f in fields if f in frame.columns}
            if str(a) != str(c_):
                raise ValueError(
                    f"p_config: bus {b!r} is claimed by {prev!r} and {name!r} with different "
                    f"states ({a} vs {c_}). A bus holds one state -- if these really differ, "
                    f"the model needs a unit operation between them and two separate buses."
                )


p_streams = _p_build_streams(_p_raw, p_globals)
_p_check_one_state_per_bus(_p_raw, p_streams)
p_mixtures = p_globals.get("mixtures", {})
# Declared-but-unconsumed heat-integration hooks; see p_config.default.yaml.
p_process_streams = _p_raw.get("process_streams") or {}
# Minimum approach temperature [K] for heat exchange. Declared for the pinch/HEN
# work; nothing consumes it yet. Shifted temperatures use p_dT_min / 2.
p_dT_min = float(p_globals.get("dT_min", 10.0))

# --- plots ---
plt_config = _load_with_override(
    _CFG_DIR / "plots_config.default.yaml",
    _CFG_DIR / "plots_config.yaml",
)

# ------  Expose optimization variables with the same name in the model (retro-compatibility)
run                      = dict(_cfg.get("run") or {})
run.setdefault("prefix", ""); run.setdefault("name", "")
# run.name takes precedence; run_name stays for older config files
run_name                 = run["name"] or _cfg["run_name"]
CO2_cost                 = _cfg["CO2_cost"]

# Targets
targets_dict              = dict(_cfg["targets"])
_shed = targets_dict.get("load_shedding_cost", 1e4)
targets_dict["load_shedding_cost"] = None if _shed in (None, "", "null") else float(_shed)

max_RE_to_grid           = _cfg["max_RE_to_grid"]
En_price_year            = _cfg["En_price_year"]

latitude                 = _cfg["latitude"]
longitude                = _cfg["longitude"]
bidding_zone             = _cfg.get("bidding_zone", "auto")

n_flags                  = dict(_cfg["n_flags"])
n_flags_opt              = dict(_cfg["n_flags_opt"])
outputs_folder           = _cfg["outputs_folder"]

CO2_cost_ref_year        = _cfg["CO2_cost_ref_year"]

rfnbos_dict              = dict(_cfg["rfnbos_dict"])
pypsa_eur_link           = dict(_cfg.get("pypsa_eur_link") or {})
def _shared_group(spec):
    """A shared_capacity group: a list of modes, or {modes: [...], k: {mode: value}}."""
    if isinstance(spec, dict):
        return {"modes": list(spec["modes"]), "k": {m: float(v) for m, v in (spec.get("k") or {}).items()}}
    return {"modes": list(spec), "k": {}}
shared_capacity          = {g: _shared_group(s) for g, s in (_cfg.get("shared_capacity") or {}).items()}

year_investment          = _cfg["year_investment"]
_ap_raw                  = _cfg.get("amortization_period", None)
amortization_period      = None if (_ap_raw is None or str(_ap_raw).lower() in {"null", "none", ""}) else float(_ap_raw)
USD_to_EUR               = _cfg["USD_to_EUR"]
EUR_to_DKK                 = _cfg["EUR_to_DKK"]
discount_rate            = _cfg["discount_rate"]

stochastic               = dict(_cfg["stochastic"])
stochastic.setdefault("VSS", False)
if stochastic.get("scenarios") == "pypsa_eur_link":
    # planning horizons of the soft-linked PyPSA-Eur project, with their weights
    from scripts.pypsa_eur_link import scenario_weights as _scenario_weights
    stochastic["scenarios"] = _scenario_weights(str((_cfg.get("run") or {}).get("prefix") or ""), discount_rate)
    # CO2 prices come from each horizon's extracted data (pypsa_eur_link.overrides.CO2_cost)
    stochastic["CO2_cost_s"] = {y: 0.0 for y in stochastic["scenarios"]}
    stochastic["CO2_cost_ref_year_s"] = {y: 0.0 for y in stochastic["scenarios"]}
if not stochastic['stochastic']:
    stochastic['EVPI'] = False
    stochastic['VSS'] = False

tariffs_dict             = dict(_cfg["tariffs_dict"])

# ---------------- Optimization config ----------------

_opt = _cfg.get("optimization", {}) or {}

optimization = {
    "solver": _opt.get("solver", None),
    "solver_profile": _opt.get("solver_profile", None),
    "overrides": _opt.get("overrides", None),
    "mip_gap": _opt.get("mip_gap", 0.005),
    "mip_time_limit": _opt.get("mip_time_limit", 3600),
    "collect_all_duals": bool(_opt.get("collect_all_duals", False)),
    "return_model": bool(_opt.get("return_model", False)),
    "zero_threshold_MW": float(_opt.get("zero_threshold_MW", 0.0)),
}

# Normalize common YAML -> Python edge cases
if isinstance(optimization["overrides"], str) and optimization["overrides"].lower() in {"none", "null", ""}:
    optimization["overrides"] = None

if isinstance(optimization["solver_profile"], str) and optimization["solver_profile"].strip() == "":
    optimization["solver_profile"] = None

# ---------------- Temporal clustering config ----------------

_cl = _cfg.get("clustering", {}) or {}
_cl_t = _cl.get("temporal", {}) or {}
clustering = {
    "temporal": {
        "resolution": _cl_t.get("resolution", False),
    }
}

# ---------------- Rolling horizon config ----------------

_rh = _cfg.get("rolling_horizon", {}) or {}
_rh_year_raw = _rh.get("rh_year", None)
rolling_horizon = {
    "enabled":      bool(_rh.get("enabled", False)),
    "horizon":      int(_rh.get("horizon", 168)),
    "overlap":      int(_rh.get("overlap", 24)),
    "network_path": _rh.get("network_path", None),
    "rh_year":      int(_rh_year_raw) if _rh_year_raw not in (None, "", "null") else None,
    "delivery_target": _rh.get("delivery_target", "pro_rata"),
    # rolling_horizon.unmet_cost is the former name of targets.load_shedding_cost;
    # windows always get the backstop, so an unset cost falls back to 1e4
    "unmet_cost":   float(_rh.get("unmet_cost") or targets_dict["load_shedding_cost"] or 1e4),
}

if rolling_horizon["enabled"] and not rolling_horizon["network_path"]:
    raise ValueError("rolling_horizon.network_path must be set when rolling_horizon.enabled is true.")

# ---------------- Plotting/Export config ----------------

plot_cfg = plt_config["plotting"]
items = plot_cfg["capacity_items"]
bus_list_mp = plot_cfg["bus_list_mp"]
capacity_threshold_default = float(plot_cfg.get("capacity_threshold_default", 1e-3))
carrier_colors = dict(plt_config.get("carrier_colors", {}))

