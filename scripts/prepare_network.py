# SPDX-License-Identifier: MIT
"""PyPSA network construction for the GreenBubble industrial cluster.

This module is the core network builder.  It contains:

* :func:`network_dependencies` — resolves implicit technology flag
  dependencies so that enabling one technology automatically enables its
  prerequisites (e.g. enabling ``MEOH`` also enables ``H2``).
* :func:`build_network` — constructs the full PyPSA network with all
  active technologies (buses, carriers, generators, links, stores and loads),
  controlled by the ``n_flags`` dict from ``config.yaml``.

The network is built once per run and saved as a NetCDF file
(``{network}_PRE.nc``) before the optimisation step.

.. note::
   In stochastic mode, :func:`scripts.create_stoch_scenarios.create_scenarios`
   couples multiple annual networks into a single LP after this module runs.
"""

from sys import prefix

import numpy as np
import pypsa
import pandas as pd
import hashlib
import re
from scripts.parameters import loop_tol
from scripts.helpers import (en_market_prices_w_CO2, add_el_grid_import_RFNBOs,
                             ensure_bus, ensure_carrier, annuity, read_costs_at_year,
                             set_snapshot_weightings, scale_ramp_limits)
from scripts.config import (n_options,
                            n_config,
                            rfnbos_dict,
                            run_name,
                            targets_dict,
                            discount_rate,
                            year_investment,
                            amortization_period,
                            clustering,
                            rolling_horizon,
                            shared_capacity)
import warnings as _warnings
from scripts.technology_inputs import symbiosis_n, mixture_database
from scripts.delivery_targets import add_unmet_generators
import CoolProp.CoolProp as CP
from scripts.preprocessing import _load_native

# ---- EXI_ capital-cost context (set by build_network before plant functions run) ----
_COSTS_DIR: str | None = None
_USD_TO_EUR: float = 0.85
_TECH_INPUTS: dict | None = None


def _unit_commitment(n_config, tech):
    """``committable`` and ``p_min_pu`` of a link from its n_config row.

    ``min load`` only applies with unit commitment: a committable link runs at
    or above it while on and may switch off, also when it is extendable (PyPSA
    >= 1.1, big-M). Without unit commitment p_min_pu would force the plant to
    run at min load in every snapshot, so it stays 0.
    """
    committable = bool(n_config.at[tech, "committable"] == True)
    min_load = n_config.at[tech, "min load"]
    return dict(committable=committable,
                p_min_pu=float(min_load) if committable and min_load == min_load else 0.0)


def _n_config_val(key: str, param: str, default):
    """Safely read a value from the n_config DataFrame; return default if missing/NaN."""
    if key not in n_config.index:
        return default
    val = n_config.at[key, param]
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return default
    return val


def _exi_capital_cost(tech_name: str, config_key: str, tech_costs: pd.DataFrame,
                       pre_annualized_cc: float | None = None) -> float:
    """Annualised capital charge [EUR/MW/year] for an ``EXI_`` (brownfield) component.

    Parameters
    ----------
    tech_name : str
        Key into *tech_costs* (the resolved technology name, e.g. ``"electrolysis"``).
    config_key : str
        Key into ``n_config`` for reading ``construction_year`` and
        ``remaining_investment_fraction`` (e.g. ``"electrolysis"`` or a carrier name).
    tech_costs : pd.DataFrame
        Main cost table at *year_investment*.
    pre_annualized_cc : float | None
        If provided (e.g. compressors whose cost is from ``tech_inputs`` rather than
        the technology-data CSV), this is the base annualised cost at *year_investment*.
        Construction-year interpolation is skipped; only the amortization-period
        adjustment is applied.

    Returns
    -------
    float
    """
    rif = float(_n_config_val(config_key, "remaining_investment_fraction", 0.0))
    if rif == 0.0:
        return 0.0

    cy_raw = _n_config_val(config_key, "construction_year", None)
    cy = int(cy_raw) if cy_raw is not None else (year_investment - 10)
    cy = max(cy, 2020)

    lifetime = float(tech_costs.at[tech_name, "lifetime"]) if tech_name in tech_costs.index else 25.0
    eff_period = float(amortization_period) if amortization_period is not None else lifetime
    remaining_lifetime = cy + lifetime - year_investment

    if remaining_lifetime < eff_period:
        _warnings.warn(
            f"EXI_ '{tech_name}' (built {cy}): remaining lifetime {remaining_lifetime:.0f}y "
            f"< amortization period {eff_period:.0f}y — re-investment may be needed "
            "within the planning horizon.",
            UserWarning, stacklevel=3,
        )

    if pre_annualized_cc is not None:
        # Pre-computed annualised cost: re-scale for effective amortization period.
        ann_lifetime = annuity(lifetime, discount_rate)
        ann_eff = annuity(eff_period, discount_rate)
        inv_approx = pre_annualized_cc / ann_lifetime if ann_lifetime > 0 else pre_annualized_cc
        return rif * inv_approx * ann_eff

    # Standard case: look up investment at construction year.
    if _COSTS_DIR is not None:
        costs_cy = read_costs_at_year(cy, _COSTS_DIR, _TECH_INPUTS, _USD_TO_EUR, discount_rate)
        inv_cy = float(costs_cy.at[tech_name, "investment"]) if tech_name in costs_cy.index else 0.0
    else:
        inv_cy = float(tech_costs.at[tech_name, "investment"]) if tech_name in tech_costs.index else 0.0

    return rif * inv_cy * annuity(eff_period, discount_rate)


# ---- Component → tech_costs key mapping helpers ----
# Maps carrier names that differ from their tech_costs index entry.
_CARRIER_TO_TECH: dict[str, str] = {
    "wind":            "onwind",
    "grid connection": "distribution grid reinforcement",
}
# Maps component names (including EXI_ variants) that differ from their tech_costs entry.
_NAME_TO_TECH: dict[str, str] = {
    "onshorewind":      "onwind",
    "EXI_onshorewind":  "onwind",
    # 'meoh split' intermediate tank. Its component name is not a tech_costs row and
    # its carrier is 'crude MeOH', so neither the base-name nor the carrier rule
    # matches -- without this it stays unmapped and its CAPEX/FOM drop out of the
    # payback, LCOP and full-component exports.
    "crude MeOH store":     "methanol storage",
    "EXI_crude MeOH store": "methanol storage",
    "El3_to_DK1":       "distribution grid reinforcement",
    "EXI_El3_to_DK1":   "distribution grid reinforcement",
}
# Electrolysis techs are looked up in tech_costs with a size suffix
# ("AEC large"/"AEC small") that isn't part of the component name.
_ELECTROLYSIS_TECHS = {"AEC", "PEMEC", "SOEC"}

# ---- Shared-infrastructure naming-convention rules ----
# add_local_el_connections(), add_local_heat_connections() and
# add_compressor_and_storage() are called identically by every technology
# (present and future) and generate component names by a fixed convention
# regardless of the caller. Their tech_costs key can therefore be recovered
# by pattern alone — a technology reusing these builders gets its shared
# infrastructure resolved for free, with nothing to add here. This is what
# lets a handful of rules stand in for a per-technology alias list that would
# otherwise need updating every time a new tech is added.
_FLUID_COMPRESSOR_TECH = {
    "H2": "hydrogen storage compressor",
    "CO2": "CO2 industrial compressor",
    "CH4": "CH4 (g) fill compressor station",
    "biogas": "CH4 (g) fill compressor station",
}
_FLUID_HP_STORAGE_TECH = {
    "H2": "hydrogen storage tank type 1",
    "CO2": "CO2 storage cylinders",
}
_INFRA_NAME_PATTERNS = [
    # add_local_el_connections(): link name "DK1_to_{local_EL_bus}"
    (re.compile(r"^DK1_to_El_.+$"), "distribution grid reinforcement"),
    # add_local_heat_connections(): link name "{heat_bus}_{plant_name}_to_symb" / "_from_symb"
    (re.compile(r"^.+_(?:to|from)_symb$"), "DH heat exchanger"),
]
_FLUID_TOKEN_RE = "|".join(_FLUID_COMPRESSOR_TECH)
# add_compressor_and_storage(): "{plant_name} {fluid} compressor"
_COMPRESSOR_NAME_RE = re.compile(rf"\b(?:{_FLUID_TOKEN_RE})\s+compressor$")
# add_compressor_and_storage() / add_HP_storage_aux():
# "{plant_name} {fluid} HP storage" / "{fluid} storage send comp" / "{fluid} storage return"
_HP_STORAGE_NAME_RE = re.compile(rf"\b(?:{_FLUID_TOKEN_RE})\s+(?:HP storage|storage send comp|storage return)$")
_FLUID_CAPTURE_RE = re.compile(rf"\b({_FLUID_TOKEN_RE})\b")


def _infra_pattern_tech(base_name: str) -> str | None:
    """Resolve a shared-infrastructure component name to its tech_costs key
    by naming convention. Returns None if no pattern matches.
    """
    for pattern, tech in _INFRA_NAME_PATTERNS:
        if pattern.match(base_name):
            return tech
    if _COMPRESSOR_NAME_RE.search(base_name):
        fluid = _FLUID_CAPTURE_RE.search(base_name).group(1)
        return _FLUID_COMPRESSOR_TECH[fluid]
    if _HP_STORAGE_NAME_RE.search(base_name):
        fluid = _FLUID_CAPTURE_RE.search(base_name).group(1)
        return _FLUID_HP_STORAGE_TECH.get(fluid)
    return None


def _build_comp_tech_map(network, tech_costs_index: set) -> dict[str, str]:
    """Build component-name → tech_costs-index mapping after the network is assembled.

    Matching priority (first match wins):
      1. Known name alias  (_NAME_TO_TECH)
      2. Base name (strip 'EXI_') exact match in tech_costs
      3. Electrolysis size-suffix variant (_ELECTROLYSIS_TECHS)
      4. Shared-infrastructure naming convention (_infra_pattern_tech) —
         covers grid-connection/heat-exchanger/compressor/HP-storage links for
         ANY technology, present or future, without per-tech maintenance.
      5. Known carrier alias (_CARRIER_TO_TECH)
      6. Carrier exact match in tech_costs
    Only maps components with capital_cost > 0 (non-costed helpers are skipped).
    """
    mapping: dict[str, str] = {}
    for comp_attr in ("generators", "links", "stores", "storage_units"):
        df = getattr(network, comp_attr, None)
        if df is None or df.empty:
            continue
        cc_col  = "capital_cost"
        car_col = "carrier"
        for name, row in df.iterrows():
            cc = float(row.get(cc_col, 0.0) or 0.0)
            if cc <= 0:
                continue
            carrier = str(row.get(car_col, "") or "")
            base    = str(name).removeprefix("EXI_").strip()
            infra_tech = _infra_pattern_tech(base)

            if name in _NAME_TO_TECH:
                mapping[name] = _NAME_TO_TECH[name]
            elif base in tech_costs_index:
                mapping[name] = base
            elif base in _ELECTROLYSIS_TECHS:
                # size-suffixed variant — try large, then small
                for suffix in (" large", " small"):
                    if f"{base}{suffix}" in tech_costs_index:
                        mapping[name] = f"{base}{suffix}"
                        break
            elif infra_tech is not None:
                mapping[name] = infra_tech
            elif carrier in _CARRIER_TO_TECH:
                mapping[name] = _CARRIER_TO_TECH[carrier]
            elif carrier in tech_costs_index:
                mapping[name] = carrier
            # else: unmatched → leave out (Cost input will be blank)
    return mapping


# ------- BUILD PYPSA NETWORK HANDLING FUNCTIONS-------------
def network_dependencies(n_flags, ):
    """Check if all required dependencies are satisfied when building the network based on n_flags dictionary in main,
    modifies n_flag dict """
    n_flags_OK = n_flags.copy()

    # SkiveBiogas : NO dependencies
    n_flags_OK['biogas'] = n_flags['biogas']

    # renewables : Needs Users (avoids unbounded sales)
    users = [n_flags.get("electrolysis", False), n_flags.get("biogas", False), n_flags.get("meoh", False),
                    n_flags.get("methanation", False)]

    if (n_flags.get("renewables", False) and n_flags.get("symbiosis", False) and any(users)):
        n_flags_OK['renewables'] = True
    else:
        n_flags_OK['renewables'] = False

    # H2 production Dependencies
    cond1 = n_flags['electrolysis'] and rfnbos_dict['limit'] != 'disconnected'
    cond2 = n_flags['electrolysis'] and n_flags['renewables']
    cond3 = n_flags['electrolysis'] and rfnbos_dict['limit'] in {'unlimited'}
    price_case  = (cond1 or cond2) and targets_dict['driver'] == 'price'
    demand_case = (cond2 or cond3) and targets_dict['driver'] == 'demand'

    if price_case or demand_case:
        n_flags_OK['electrolysis'] = True
    else:
        n_flags_OK['electrolysis'] = False

    # MeOH production Dependencies
    if n_flags['meoh'] and n_flags['electrolysis'] and n_flags['biogas'] and n_flags[
        'symbiosis']:
        n_flags_OK['meoh'] = True
    else:
        n_flags_OK['meoh'] = False

    # Methanation production Dependencies
    if n_flags['methanation'] and n_flags['electrolysis'] and n_flags['biogas'] and n_flags['symbiosis']:
        n_flags_OK['methanation'] = True
    else:
        n_flags_OK['methanation'] = False

    # Symbiosis net : NO Dependencies (but layout depends on the other n_flags_OK)
    n_flags_OK['symbiosis'] = n_flags['symbiosis']

    # Central heating Dependencies
    if n_flags['central_heat'] and n_flags['symbiosis']:
        n_flags_OK['central_heat'] = True
    else:
        n_flags_OK['central_heat'] = False

    print('n_flags_OK', n_flags_OK)

    return n_flags_OK


def stream_for_bus(bus_name, symbiosis_n=None):
    """Which p_config stream describes this bus?

    Exact bus name first, then a declared `model.bus_suffix` (plant-local buses are
    created with a runtime prefix, so the config cannot enumerate them).

    This is the single place that answers "what state is on this bus". The mapping
    lives here, in the code that invents the bus names -- p_config only catalogues
    the states themselves.
    """
    if symbiosis_n is None:
        from scripts.technology_inputs import symbiosis_n as _s
        symbiosis_n = _s
    if bus_name is None or not isinstance(bus_name, str):
        return None
    if "buses" in symbiosis_n.columns:
        for prop_name, buses in symbiosis_n["buses"].items():
            if isinstance(buses, list) and bus_name in buses:
                return prop_name
    if "bus_suffix" in symbiosis_n.columns:
        for prop_name, sfx in symbiosis_n["bus_suffix"].items():
            if isinstance(sfx, str) and sfx and bus_name.endswith(sfx):
                return prop_name
    return None


def add_requirements_buses(n, bus_dict, symbiosis_n=None):
    """
    Ensure carriers exist, then add any missing buses with the specified attributes.
    If symbiosis_n is provided, assign each bus a 'properties' value equal to the
    index of symbiosis_n where it appears in the 'buses' column.

    Special case:
      - If bus name ends with 'CO2 HP storage' or 'H2 HP storage',
        match using only that suffix, regardless of any prefix (e.g. 'PlantA H2 HP storage').
    """
    if n.buses.index.has_duplicates:
        d = n.buses.index[n.buses.index.duplicated(keep=False)]
        raise ValueError(f"[add_requirements_buses] n.buses already has duplicates (examples): {sorted(set(d))[:30]}")

    valid_entries = [i for i, b in enumerate(bus_dict["bus_list"]) if pd.notna(b)]
    bus_list = [bus_dict["bus_list"][i] for i in valid_entries]
    bus_list = list(pd.Index(bus_list).dropna().unique()) # guard for bus list with duplicate names
    carrier_list = [bus_dict["carrier_list"][i] for i in valid_entries]
    unit_list = [bus_dict.get("unit_list", [""] * len(bus_dict["bus_list"]))[i] for i in valid_entries]

    # Ensure carriers exist
    needed_carriers = {c for c in carrier_list if c}
    #missing_carriers = [c for c in needed_carriers if c not in n.carriers.index]
    for c in needed_carriers:
        ensure_carrier(n, c)

    # Add missing buses
    to_add = [b for b in bus_list if b not in n.buses.index]
    if to_add:
        idx = [bus_list.index(b) for b in to_add]
        n.add(
            "Bus",
            to_add,
            carrier=[carrier_list[i] for i in idx],
            unit=[unit_list[i] for i in idx],
        )

    # Assign properties from symbiosis_n
    if symbiosis_n is not None:
        # Ensure 'properties' column exists
        if "properties" not in n.buses.columns:
            n.buses["properties"] = None

        # Precompute mapping: bus_name -> symbiosis index
        bus_to_property = {}
        for prop_name, row in symbiosis_n.iterrows():
            buses = row.get("buses", [])
            if isinstance(buses, list):
                for b in buses:
                    if b not in bus_to_property:
                        bus_to_property[b] = prop_name
                    else:
                        print(f"⚠️ Warning: Bus '{b}' appears in multiple symbiosis_n rows: "
                              f"{bus_to_property[b]} and {prop_name}")

        # Suffix rules come from p_config (`model.bus_suffix`), not from hardcoded
        # names here. Plant-local buses are created with a prefix at runtime --
        # 'meoh H2 HP storage', 'methanation H2 HP storage' -- so the config cannot
        # enumerate them; it declares the suffix and this matches on it.
        suffix_to_property = {}
        if "bus_suffix" in symbiosis_n.columns:
            for prop_name, sfx in symbiosis_n["bus_suffix"].items():
                if isinstance(sfx, str) and sfx:
                    suffix_to_property[sfx] = prop_name

        def resolve_property_name(bus_name):
            hit = bus_to_property.get(bus_name)
            if hit is not None:
                return hit
            for sfx, prop_name in suffix_to_property.items():
                if bus_name.endswith(sfx):
                    return prop_name
            return None

        # Assign properties
        for b in bus_list:
            if b in n.buses.index:
                prop_value = resolve_property_name(b)
                if prop_value:
                    current = n.buses.at[b, "properties"]
                    if pd.isna(current) or current is None:
                        n.buses.at[b, "properties"] = prop_value

    return n


def get_network_status(n):
    """Return a snapshot of current component names in the network."""
    def safe_index(table):
        return list(table.index) if table is not None else []

    return {
        'links': safe_index(n.links),
        'generators': safe_index(n.generators),
        'loads': safe_index(n.loads),
        'stores': safe_index(n.stores),
        'buses': safe_index(n.buses),
    }


def tech_to_add(techs, n0_dict):
    # functions that compared n_config and network status to decide what technolgies should be installed as initial cpacities or expansion capacities
    # Inputs:
    # techs : list  e.g.     tech = ['CO2 compressor', 'Biogas']
    # n0_dict = get_network_status(n)

    # compute once for all uses
    all_components = {x for k in ('links', 'generators', 'stores') for x in n0_dict.get(k, [])}

    cap = [n_config.at[t,'initial capacity'] for t in techs]  # existing initial capacity for each tech
    exp = [n_config.at[t, 'expansion'] for t in techs]   # capacity expansion for each tech

    # Bolean mask
    cap_missing = ['EXI_' + t not in all_components for t in techs]
    exp_missing = [t not in all_components for t in techs]

    cap_to_add = [t for t, c, m in zip(techs, cap, cap_missing) if m and (c is not None) and (c > 0)] # Initial capacities to be added
    exp_to_add = [t for t, c, m in zip(techs, exp, exp_missing) if m and (c is not None) and (c > 0)] # capacity expansion to be added

    return cap_to_add, exp_to_add


def log_new_components(n, n0_dict):
    """
    Compare the network before/after adding components and log new items.
    Safe for uninitialized component tables (which are None in PyPSA >1.0).
    """
    new_components = {}
    for comp in ["links", "generators", "loads", "stores", "buses", "storage_units"]:
        before = set(n0_dict.get(comp, []))

        table = getattr(n, comp, None)
        if table is not None:
            after = set(table.index)
        else:
            after = set()

        new_components[comp] = list(after - before)
    return new_components


# ------- Unique Links or Stores ----------------

def _is_timeseries_like(v) -> bool:
    # treat these as profiles you will set later -> ignore in signature
    return isinstance(v, (pd.Series, pd.DataFrame, np.ndarray, list, tuple, dict))


def _canon_scalar(v, nd=10):
    # canonicalize only scalar-ish values
    if v is None:
        return None
    if isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, (float, np.floating)):
        return round(float(v), nd)
    if isinstance(v, (np.integer,)):
        return int(v)
    # anything else (objects) -> ignore by returning a marker (or raise)
    return ("_obj_", type(v).__name__)


def _ensure_registry(n):
    if getattr(n, "meta", None) is None:
        n.meta = {}
    # main registry: maps signature-hash -> component name
    n.meta.setdefault("component_registry", {})
    # optional reverse lookup (purely informative, JSON-safe)
    n.meta.setdefault("component_signatures", {})
    return n.meta["component_registry"]


# ---------- signature field selection ----------

def _sorted_port_keys(keys, base):
    # e.g. bus0, bus1, p_min_pu0, ramp_limit_up0 ...
    def portnum(k):
        m = re.match(rf"^{re.escape(base)}(\d+)$", k)
        return int(m.group(1)) if m else 10**9
    return sorted([k for k in keys if re.match(rf"^{re.escape(base)}\d+$", k)], key=portnum)


def link_signature(kwargs: dict, nd=10):
    keys = set(kwargs.keys())

    # variable number of buses + efficiencies
    bus_keys = _sorted_port_keys(keys, "bus")
    eff_keys = ["efficiency"] + _sorted_port_keys(keys, "efficiency")  # efficiency, efficiency2...
    eff_keys = [k for k in eff_keys if k in keys]

    # include port-dependent constraints/costs if they are scalars
    port_patterns = [
        "p_min_pu", "p_max_pu",
        "ramp_limit_up", "ramp_limit_down",
        "ramp_limit_start_up", "ramp_limit_shut_down",
        "marginal_cost",
    ]
    port_keys = []
    for base in port_patterns:
        port_keys += [k for k in ([base] + _sorted_port_keys(keys, base)) if k in keys]

    # common scalar fields (only if present)
    common = [
        "p_nom_extendable", "p_nom_min", "p_nom_max",
        "capital_cost",
        "committable",
        "start_up_cost", "shut_down_cost",
        "min_up_time", "min_down_time",
    ]
    common = [k for k in common if k in keys]

    sig_items = []

    for k in common + bus_keys + eff_keys + port_keys:
        v = kwargs.get(k)
        if _is_timeseries_like(v):
            continue  # ignore profiles
        sig_items.append((k, _canon_scalar(v, nd=nd)))

    return ("Link", tuple(sig_items))


def store_signature(kwargs: dict, nd=10):
    keys = set(kwargs.keys())

    common = [
        "bus",
        "e_nom_extendable", "e_nom_min", "e_nom_max",
        "e_cyclic", "e_initial",
        "standing_loss",
        "capital_cost", "marginal_cost",
    ]
    common = [k for k in common if k in keys]

    sig_items = []
    for k in common:
        v = kwargs.get(k)
        if _is_timeseries_like(v):
            continue  # ignore profiles
        sig_items.append((k, _canon_scalar(v, nd=nd)))

    return ("Store", tuple(sig_items))


# ---------- generic "add if new" ----------


def add_component_if_new(n, component: str, name_prefix: str, kwargs: dict, nd=10):
    reg = _ensure_registry(n)

    if component == "Link":
        sig = link_signature(kwargs, nd=nd)
        table = n.links
    elif component == "Store":
        sig = store_signature(kwargs, nd=nd)
        table = n.stores
    else:
        raise ValueError("Only 'Link' and 'Store' supported.")

    # make JSON-safe registry key
    sig_hash = hashlib.sha1(repr(sig).encode("utf-8")).hexdigest()  # long, stable
    reg_key = f"{component}:{sig_hash}"                              # str key -> JSON ok

    if reg_key in reg:
        return n, reg[reg_key], False

    # deterministic name from same signature
    name = f"{name_prefix}_{sig_hash[:10]}"

    if name in table.index:
        i = 1
        while f"{name}_{i}" in table.index:
            i += 1
        name = f"{name}_{i}"

    n.add(component, name, **kwargs)
    reg[reg_key] = name
    return n, name, True


# convenience wrappers

def add_link_if_new(n, name_prefix: str, link_kwargs: dict, nd=10):
    """
    Add a Link only if an identical one (by signature) is not already present.
    - Keeps human-readable names
    - Uses a hidden hash-based registry to avoid duplicates
    """
    reg = _ensure_registry(n)

    # build signature (ignoring time-series-like parameters)
    sig = link_signature(link_kwargs, nd=nd)

    # make a JSON-safe registry key from the signature
    sig_hash = hashlib.sha1(repr(sig).encode("utf-8")).hexdigest()
    reg_key = f"Link:{sig_hash}"

    # --- If identical link already exists, reuse it ---
    if reg_key in reg:
        return n, reg[reg_key], False

    # --- Create clean, human-readable name ---
    base = name_prefix.strip()
    name = base

    # avoid collision with existing names
    if name in n.links.index:
        i = 2
        while f"{base}_{i}" in n.links.index:
            i += 1
        name = f"{base}_{i}"

    # actually add the link
    n.add("Link", name, **link_kwargs)

    # store in registry (JSON-safe)
    reg[reg_key] = name
    n.meta["component_signatures"][name] = sig_hash  # optional bookkeeping

    return n, name, True


def add_store_if_new(n, name_prefix: str, store_kwargs: dict, nd=10):
    reg = _ensure_registry(n)

    sig = store_signature(store_kwargs, nd=nd)
    sig_hash = hashlib.sha1(repr(sig).encode("utf-8")).hexdigest()
    reg_key = f"Store:{sig_hash}"

    if reg_key in reg:
        return n, reg[reg_key], False

    base = name_prefix.strip()
    name = base

    if name in n.stores.index:
        i = 2
        while f"{base}_{i}" in n.stores.index:
            i += 1
        name = f"{base}_{i}"

    n.add("Store", name, **store_kwargs)

    reg[reg_key] = name
    n.meta["component_signatures"][name] = sig_hash

    return n, name, True


# ------- BUILD PYPSA NETWORK AUXILIARY FUNCTIONS-------------

#  -------COMMON FUNCTIONS -----------
def add_grid_connection_cap_exp(n, name, capital_cost, capacity, expansion, carrier, en_market_prices, tech_costs):
    """Reusable grid selling connection from El3 to DK1. Uses add_link_if_new to avoid duplicates.
    Moved out of add_renewables function to allow for biogas_engine electricity output.
    """
    ensure_carrier(n, carrier)
    bus_dict = {'bus_list': ['El3', 'ElDK1 sell bus'],
                'carrier_list': ['El', 'El'],
                'unit_list': ['MW', 'MW']}
    n = add_requirements_buses(n, bus_dict, symbiosis_n)  # module-level global

    if 'Grid RE sell' not in n.stores.index:
        n.add("Store",
              'Grid RE sell',
              bus='ElDK1 sell bus',
              e_nom_extendable=True,
              e_cyclic=False,
              e_nom_max=float('inf'),
              )

    link_kwargs = dict(
        carrier=carrier,
        bus0="El3",
        bus1='ElDK1 sell bus',
        efficiency=1,
        p_nom_extendable=expansion,
        p_nom=capacity,
        p_nom_max=n_config.at['grid connection', 'max capacity'],  # module-level global
        capital_cost=capital_cost,
        lifetime=tech_costs.at["distribution grid reinforcement", "lifetime"],
        marginal_cost=en_market_prices["el_grid_sell_price"],
    )

    n, link_name, added = add_link_if_new(n, name, link_kwargs)
    return n

def add_local_heat_connections(n, heat_bus_dict, plant_name, n_flags, tech_costs, n_config=None):
    """
    Create plant-local heat buses, a rejection link to 'Heat amb',
    and (optionally) connections to the symbiosis heat grid.

    heat_bus_dict = {'Heat MT' : -1,
                    'Heat DH' : -1,
                    'Heat LT' : -1}

    # heat_bus_list can be only ['Heat MT', 'Heat DH', 'Heat LT']
    # symbiosis_dir =  -1  the plant is receiving from the symbiosis network
    # symbiosis_dir =  1  the plant is supplying heat to the symbiosis network
    # symbiosis_dir =  0  the plant can supply and receive heat (bidirectional)
    #
    # The one-way links (+1, -1) carry the heat-exchanger efficiency. The bidirectional
    # link (0) is LOSSLESS (efficiency 1), an approximation: a link with p_min_pu=-1 and
    # efficiency < 1 turns the loss into a gain on reverse flow, because PyPSA applies
    # p1 = -efficiency * p0 in both directions. Two one-way links would avoid that but
    # need an extra constraint to share one capacity.


    """

    # --- Ensure required carrier(s) exist ---
    ensure_carrier(n, "Heat")

    new_buses = []

    for b in heat_bus_dict.keys():
        # 1) Local bus at the plant (for local boilers etc.)
        local_bus = f"{b}_{plant_name}"

        # direction of the heat flow with respect to the main plant
        symbiosis_dir = heat_bus_dict[b]

        # ensure local_bus
        ensure_bus(n, local_bus, carrier="Heat", unit="MW")
        # A plant-local heat bus is the same physical state as the shared tier it
        # hangs off -- 'Heat MT_methanolisation' IS 'Heat MT min'. p_config cannot
        # name these (they are generated per plant at runtime), so the mapping is
        # made here, where the name is invented.
        _tier_stream = stream_for_bus(b)
        if _tier_stream is not None:
            if "properties" not in n.buses.columns:
                n.buses["properties"] = None
            n.buses.at[local_bus, "properties"] = _tier_stream
        new_buses.append(local_bus)

        if n_flags.get("symbiosis", False):
            ensure_carrier(n, "symbiosys net")

            # ensure bus
            if b not in n.buses.index:
                ensure_bus(n, b, carrier="Heat", unit="MW")

            # (link name, bus0, bus1, efficiency, p_min_pu)
            hx_eff = tech_costs.at["DH heat exchanger", "efficiency"]
            if symbiosis_dir > 0:
                # heat rejection to the symbiosis net
                sym = (f"{b}_{plant_name}_to_symb", local_bus, b, hx_eff, 0)
            elif symbiosis_dir < 0:
                # heat supplied by the symbiosis net
                sym = (f"{b}_{plant_name}_from_symb", b, local_bus, hx_eff, 0)
            else:
                # both directions on one link, lossless (see docstring)
                sym = (f"{b}_{plant_name}_to_symb", local_bus, b, 1.0, -1)

            sym_link, bus0, bus1, eff, p_min_pu = sym
            if sym_link not in n.links.index:
                n.add(
                    "Link",
                    sym_link,
                    carrier = 'symbiosys net',
                    bus0=bus0,
                    bus1=bus1,
                    efficiency=eff,
                    p_min_pu=p_min_pu,
                    p_nom_extendable=True,
                    marginal_cost=loop_tol,
                    capital_cost=tech_costs.at["DH heat exchanger", "fixed"]
                                 * n_config.at["DH heat exchanger", "cost factor"],
                )

        else:
            # --- Ensure the ambient heat sink bus exists ---
            if "Heat amb" not in n.buses.index:
                n.add("Bus", "Heat amb", carrier="Heat", unit="MW")  #

            # 1) Heat rejection to ambient (one-way)
            amb_link = f"{b}_{plant_name}_amb"
            if amb_link not in n.links.index:
                n.add(
                    "Link",
                    amb_link,
                    bus0=local_bus,
                    bus1="Heat amb",
                    efficiency=1.0,
                    p_nom_extendable=True,
                    marginal_cost=0.0,
                )

    return n, new_buses

def add_local_el_connections(n, local_EL_bus, inputs_dict, n_flags, tech_costs, n_config, n_options):
    """Add electricity connections for a plant:
       - connection to the DK1 grid
       - optional connection to El2 bus (symbiosis network)
    """

    # --- get energy prices from external markets
    en_market_prices = en_market_prices_w_CO2(inputs_dict, tech_costs, n_options)
    en_market_prices = {k: v.reindex(n.snapshots).ffill() for k, v in en_market_prices.items()}

    # --- Ensure carrier exists ---
    ensure_carrier(n, "El")

    # --- Local electricity bus ---
    ensure_bus(n, local_EL_bus, carrier="El", unit="MW")

    # --- Shared, capital-costed import connection (ElDK1 bus -> ElDK1 buy bus) ---
    # Every agent's branch link below draws from this one bus/link instead of each
    # independently paying its own "distribution grid reinforcement" capex -- see
    # build_network()'s grid-connection consolidation step and
    # add_grid_connection_shared_capacity_constraint (helpers.py), which ties this
    # link's p_nom to the export link's (El3_to_DK1) p_nom so only one physical
    # connection capacity is ever paid for, whenever both sides exist for a given
    # n_flags configuration.
    shared_import_bus = "ElDK1 buy bus"
    shared_import_link = "DK1_to_ElDK1_buy"
    ensure_bus(n, shared_import_bus, carrier="El", unit="MW")
    if shared_import_link not in n.links.index:
        shared_cap_cost = tech_costs.at["distribution grid reinforcement", "fixed"]
        if n_config is not None:
            shared_cap_cost *= n_config.at["grid connection", "cost factor"]

        n.add(
            "Link",
            shared_import_link,
            bus0="ElDK1 bus",
            bus1=shared_import_bus,
            efficiency=1.0,
            capital_cost=float(shared_cap_cost),
            p_nom_extendable=True,
            lifetime=tech_costs.at["distribution grid reinforcement", "lifetime"],
        )

    # --- Per-agent branch (ElDK1 buy bus -> local bus) ---
    # capital_cost=loop_tol (not literally 0): the shared link above is now the
    # only thing that pays real grid-connection capex, but a genuinely free
    # extendable p_nom is a degenerate variable to an interior-point solver --
    # with nothing to minimise, it can park p_nom_opt at an arbitrary, huge
    # value (observed: ~3e6 MW on a real solve) since dispatch is bounded
    # elsewhere anyway and cost is unaffected either way. loop_tol is the same
    # trick already used a few lines below for the symbiosis link, for exactly
    # this reason ("tiny cost prevents IPM assigning spurious capacity") --
    # economically negligible, just enough to keep p_nom_opt meaningful when
    # reported. Each branch still gets its own marginal_cost below, so
    # per-agent purchase-cost (VOM) reporting is completely unaffected.
    link_name1 = f"DK1_to_{local_EL_bus}"
    if link_name1 not in n.links.index:
        n.add(
            "Link",
            link_name1,
            bus0=shared_import_bus,
            bus1=local_EL_bus,
            efficiency=1.0,
            capital_cost=loop_tol,
            p_nom_extendable=True,
            lifetime = tech_costs.at["distribution grid reinforcement", "lifetime"],
        )

    # --- Assign time-dependent marginal cost  ---
    if "el_grid_price" in en_market_prices:
        mc_series = en_market_prices["el_grid_price"]
        n.links_t.marginal_cost[link_name1] = mc_series

    # --- Optional internal connection to symbiosis network ---
    biogas_engine_active = (
        n_config.at['biogas engine', 'initial capacity'] > 0 or
        n_config.at['biogas engine', 'expansion'] == True
    )
    if (n_flags.get('renewables', False) or biogas_engine_active) and n_flags.get('symbiosis', False):
        el_bus_symbiosis = "El3" #"El3 bus"

        if el_bus_symbiosis not in n.buses.index:
            n.add("Bus", el_bus_symbiosis, carrier="El", unit="MW")

        link_name2 = f"{el_bus_symbiosis}_to_{local_EL_bus}"
        if link_name2 not in n.links.index:
            ensure_carrier(n, "symbiosys net")

            n.add(
                "Link",
                link_name2,
                carrier='symbiosys net',
                bus0=el_bus_symbiosis,
                bus1=local_EL_bus,
                efficiency=1.0,
                p_nom_extendable=True,
                marginal_cost=loop_tol,  # tiny cost prevents IPM assigning spurious capacity
            )

    return n


def add_local_boilers(n, local_EL_bus, local_heat_bus, name,
                      heat_efficiency_plant, tech_costs,
                      inputs_dict, capacity, expansion, carrier,
                      capital_cost, n_config, n_options):
    """
    Add local NG and electric boilers for a reference plant requiring heating
    but not connected to the symbiosis network.
    """

    # --- get energy prices from external markets
    en_market_prices = en_market_prices_w_CO2(inputs_dict, tech_costs, n_options)
    en_market_prices = {k: v.reindex(n.snapshots).ffill() for k, v in en_market_prices.items()}

    # --- Derived parameters ---
    η_ng = tech_costs.at['gas boiler steam', 'efficiency']
    η_el = tech_costs.at['electric boiler steam', 'efficiency']
    VOM_ng = tech_costs.at['gas boiler steam', 'VOM']
    VOM_el = tech_costs.at['electric boiler steam', 'VOM']
    mc_NG = en_market_prices['NG_grid_price'] + VOM_ng

    # --- Reference plant efficiencies and capacities ---
    η_ref = abs(n.links.at[name, heat_efficiency_plant])
    #η_ref3 = abs(n.links.at[name, 'efficiency3'])

    capacity_boiler = capacity * η_ref
    p_nom_max_boiler = n_config.at[name, 'max capacity'] * η_ref

    # --- Natural gas boiler ---
    n.add("Link",
          f"{name}_NG boiler",
          carrier = carrier,
          bus0="NG",
          bus1=local_heat_bus,
          efficiency=η_ng,
          p_nom_extendable=expansion,
          p_nom=capacity_boiler / η_ng * 1.005,
          p_nom_max=p_nom_max_boiler / η_ng * 1.005,
          lifetime = tech_costs.at['gas boiler steam', 'lifetime'],
          capital_cost=tech_costs.at['gas boiler steam', 'fixed']
                       * n_config.at['NG boiler', 'cost factor']
                       * int(capital_cost > 0) + tech_costs.at['NG grid connection', 'fixed'],
          marginal_cost = mc_NG,
          )


    # --- Electric boiler ---
    n.add("Link",
          f"{name}_El boiler",
          carrier=carrier,
          bus0=local_EL_bus,
          bus1=local_heat_bus,
          efficiency=η_el,
          p_nom_extendable=expansion,
          p_nom=capacity_boiler / η_el * 1.005,
          p_nom_max=p_nom_max_boiler / η_el * 1.005,
          lifetime = tech_costs.at['electric boiler steam', 'lifetime'],
          capital_cost=tech_costs.at['electric boiler steam', 'fixed']
                       * n_config.at['El boiler', 'cost factor']
                       * int(capital_cost > 0),
          marginal_cost=VOM_el,
          )

    return n

def add_external_grids(network, inputs_dict, n_options):
    """
    Build external grids and loads according to configuration flags.
    No capital or marginal costs are assigned here.
    """

    # --- store current network state ---
    n0_dict = get_network_status(network)

    # --- electricity demand & supply (DK1) ---
    bus_dict = {
        "bus_list": ["ElDK1 bus"],
        "carrier_list": ["El"],
        "unit_list": [ "MW"],
    }
    network = add_requirements_buses(network, bus_dict, symbiosis_n)
    ensure_carrier(network, 'Grid')

    network.add("Generator",
                "Grid gen",
                carrier="Grid",
                bus="ElDK1 bus",
                p_nom_extendable=True)

    # --- ambient heat sink store ---
    if "Heat amb" not in network.stores.index:
        bus_dict = {
            "bus_list": ["Heat amb"],
            "carrier_list": ["Heat"],
            "unit_list": ["MW"],
        }
        network = add_requirements_buses(network, bus_dict, symbiosis_n)

        network.add("Store",
                    "Heat amb",
                    bus="Heat amb",
                    e_nom_extendable=True,
                    e_nom_max=float("inf"),
                    e_cyclic=False)

    # --- natural gas grid generator ---
    if "NG grid" not in network.generators.index:
        bus_dict = {
            "bus_list": ["NG"],
            "carrier_list": ["gas"],
            "unit_list": ["MW"],
        }
        network = add_requirements_buses(network, bus_dict, symbiosis_n)

        network.add("Generator",
                    "NG grid",
                    bus="NG",
                    carrier="gas",
                    p_nom_extendable=True)

    # --- optional district heating grid ---
    if n_options.at["DH", "enable"]:
        bus_dict = {
            "bus_list": ["DH grid"],
            "carrier_list": ["Heat"],
            "unit_list": ["MW"],
        }
        network = add_requirements_buses(network, bus_dict,symbiosis_n)

        dh = (
            inputs_dict["DH_external_demand"]["DH demand MWh"]
            .astype(float)
            .interpolate("linear")
            .reindex(network.snapshots)
            .ffill()
        )

        # No mandatory Load: DH is an optional, price-taking sale opportunity,
        # not a must-serve obligation — if it isn't profitable to supply at some
        # hour, the assumption is someone outside this optimization does instead,
        # at no cost/benefit to this objective function. This Store just caps
        # the *cumulative* annual quantity sellable at the real total DH demand;
        # the hourly envelope is enforced separately on "DH_to_DH_grid"'s
        # p_max_pu (see add_symbiosis).
        if "DH grid sell" not in network.stores.index:
            network.add("Store",
                        "DH grid sell",
                        bus="DH grid",
                        e_nom_extendable=True,
                        # MWh per year: weight each snapshot by its duration
                        e_nom_max=float((dh * network.snapshot_weightings["stores"]).sum()),
                        e_cyclic=False)

    # --- record newly added components ---
    new_components = log_new_components(network, n0_dict)
    return network, new_components

def mass_energy_balance_drying(initial_moisture: float = symbiosis_n.at['chips','moisture'],
                               final_moisture: float = symbiosis_n.at['pellets','moisture'], heat_drying: float = 1,
                               el_drying: float = 0.025):
    """Water removed and heat demand of a biomass drying process, given the initial and final moisture.

    ::

        inputs: - initial moisture (kg_H2O/kg_tot)
                - final moisture (kg_H2O/kg_tot)
                - heat for drying including, heat recovery and losses (MWh/tH2O)
                - el for drying including fans
        outputs:
                - moisture evaporated : # t H2O removed / t DM
            - heat-input : # MW_th/ tDM
            - electricity-input : # MW_e/ tDM

    """
    water_removed = (initial_moisture / (1 - initial_moisture) - final_moisture / (
            1 - final_moisture))  # t H2O remove / t DM
    heat_input = water_removed * heat_drying  # MW_th/ tDM
    el_input = water_removed * el_drying  # MW_e/ tDM

    drying = {'moisture removed': water_removed,
              'heat-input': heat_input,
              'electricity-input': el_input}

    return drying

# ------- SUPPORT FUNCTIONS
def set_plant_connection(n, buses, tech, inputs_dict, n_flags, tech_costs):
    # ----------------------------------------------------------------------
    # creates buses for a specific plant or technology.
    # Input:
    #   - buses : df (index = local bus names, cols = technology/plant name, data=bus names in network )
    # ----------------------------------------------------------------------
    # check that buses exists, if it does avoid installing '' buses
    def _is_blank(x):
        return (x is None) or (isinstance(x, float) and np.isnan(x)) or (isinstance(x, str) and x.strip() == "")

    # Build tuples and filter blanks
    rows = []
    for b, c, u in zip(
        buses.loc[:, tech].iloc[1:],
        buses.loc[:, "carrier"].iloc[1:],
        buses.loc[:, "unit"].iloc[1:],
    ):
        if _is_blank(b):
            continue
        rows.append((b, c, u))

    bus_dict = {
        "bus_list":   [r[0] for r in rows],
        "carrier_list":[r[1] for r in rows],
        "unit_list":  [r[2] for r in rows],
    }
    n = add_requirements_buses(n, bus_dict, symbiosis_n)

    # add El connections to El_meoh bus
    local_EL_bus = buses.at["local EL bus", tech]
    n = add_local_el_connections(n, local_EL_bus, inputs_dict, n_flags, tech_costs, n_config, n_options)

    return n, buses

def add_biomass_drying(
    n,
    tech_costs,
    n_flags,
    n_config,
    final_moisture=None,
    initial_moisture=None,
    local_EL_bus="El_central_heat"
):
    """
    Add a biomass belt dryer and auxiliary processes:
    - dewatering (for digestate fibers)
    - pelletization (for digestate fibers or wood chips)
    """

    # --- moisture defaults ---
    if final_moisture is None:
        final_moisture = symbiosis_n.at['pellets','moisture']
    if initial_moisture is None:
        initial_moisture = symbiosis_n.at['chips','moisture']

    # --- allocation logic ---
    allocation = n_flags.get("central_heat", False)
    dependencies = n_flags.get("symbiosis", False)

    if not (allocation and dependencies):
        return n  # nothing to add

    # --- store current network state ---
    n0_dict = get_network_status(n)

    def add_biomass_belt_dryer_cap_exp(n, prefix, capital_cost, capacity, expansion):
        # required buses
        bus_dict = {
            "bus_list": ["moist biomass", "Heat MT", "pellets"],
            "carrier_list": ["moist biomass", "Heat", "El", "pellets"],
            "unit_list": ["t/h DM", "MW", "MW", "MW"],
        }

        n = add_requirements_buses(n, bus_dict, symbiosis_n)

        # energy and mass balance of drying process
        heat_drying = tech_costs.at["biomass belt dryer", "heat-input"]  # MW/tH2O
        el_drying = tech_costs.at["biomass belt dryer", "electricity-input"]  # MW/tH2O

        dryer_dict = mass_energy_balance_drying(
            initial_moisture=initial_moisture,
            final_moisture=final_moisture,
            heat_drying=heat_drying,
            el_drying=el_drying,
        )

        n.add(
            "Link",
            prefix + "biomass belt dryer",
            bus0="moist biomass",
            bus1="pellets",
            bus2="Heat MT",
            bus3=local_EL_bus,
            efficiency=symbiosis_n.at['pellets','LHV'] / (1 - symbiosis_n.at['pellets','moisture']),
            efficiency2=-dryer_dict["heat-input"],
            efficiency3=-dryer_dict["electricity-input"],
            p_nom_extendable=expansion,
            p_nom=capacity,
            p_nom_max=n_config.at["biomass belt dryer", "max capacity"],
            lifetime = tech_costs.at['biomass belt dryer', 'lifetime'],
            capital_cost=capital_cost,
        )

        if "pellets store" not in n.stores.index:
            n.add(
                "Store",
                "pellets store",
                bus="pellets",
                e_nom_extendable=True,
                e_nom_max=float("inf"),
                capital_cost = loop_tol,
                e_cyclic=True,
            )

        return n

    # --- expansion logic ---
    techs = ["biomass belt dryer"]
    cap_to_add, exp_to_add = tech_to_add(techs, n0_dict)
    t = techs[0]

    if t in cap_to_add:
        capacity = n_config.at["biomass belt dryer", "initial capacity"]
        _exi_cc = _exi_capital_cost("biomass belt dryer", t, tech_costs)
        n = add_biomass_belt_dryer_cap_exp(n, prefix="EXI_", capital_cost=_exi_cc, capacity=capacity, expansion=False)

    if t in exp_to_add:
        capital_cost = tech_costs.at["biomass belt dryer", "fixed"] * n_config.at["biomass belt dryer", "cost factor"]
        n = add_biomass_belt_dryer_cap_exp(n, prefix="", capital_cost=capital_cost, capacity=0, expansion=True)

    return n

def add_CO2_liquefaction(n, n_flags, inputs_dict, tech_costs, n_config, n_options):
    """
    Add CO₂ liquefaction and storage modules.
    Includes optional sequestration and CO₂ credits.
    """

    # --- activation conditions ---
    allocation = n_flags.get("storage", False)
    dependencies = [n_flags.get("symbiosis", False), n_flags.get("biogas", False)]

    if not (allocation and all(dependencies)):
        return n

    # --- snapshot network state ---
    n0_dict = get_network_status(n)

    # === Helper functions ===
    def add_CO2_liquid_sequestration(n, inputs_dict, n_options, co2_liq_bus):
        if n_options.at['CO2 Liq credits','enable']:
            bus_seq = 'CO2 Liq sequestration'
            bus_dict = {
                "bus_list": [bus_seq, co2_liq_bus],
                "carrier_list": ["CO2 Liq"]*2,
                "unit_list": ["t/h"]*2,
            }

            n = add_requirements_buses(n, bus_dict, symbiosis_n)

            # CO2 credits for sequestration of liquefied CO2. marginal_cost acts on p0
            # (liquid CO2 leaving the site), so the credit is scaled by the efficiency
            # to pay only for the share that is actually sequestered.
            seq_eff = float(n_options.at['CO2 Liq credits','efficiency'])
            co2_credits = seq_eff * pd.Series(float(inputs_dict["CO2 cost"]), index=n.snapshots)
            c = 'CO2 Liq'
            ensure_carrier(n, c)

            n.add('Link',
                  'CO2 Liq seq',
                  carrier=c,
                  bus0=co2_liq_bus,
                  bus1=bus_seq,
                  efficiency=seq_eff,
                  p_nom_extendable=True,
                  marginal_cost= -1 *  co2_credits,
                  )

            n.add("Store",
                  'CO2 Liq sequestration',
                  bus=bus_seq,
                  e_nom_extendable=True,
                  e_cyclic=False)
        else:
            return n
        return n

    def add_CO2_Liq_storage_cap_exp(n, prefix, capital_cost, capacity, expansion, carrier):
        # --- add local buses ---
        co2_bus = "CO2 distribution"
        bust_st = "CO2 Liq storage"

        bus_dict = {
            "bus_list": [co2_bus, bust_st],
            "carrier_list": ["CO2 Liq", "CO2"],
            "unit_list": ["t/h", "t/h"],
        }

        n = add_requirements_buses(n, bus_dict, symbiosis_n)

        # --- add local electricity connection ---
        local_EL_bus = "El_CO2_liq"
        n = add_local_el_connections(n, local_EL_bus, inputs_dict, n_flags, tech_costs, n_config, n_options)

        n.add("Store",
              prefix + "CO2 Liq storage",
              carrier = carrier,
              bus= bust_st,
              e_nom_extendable=expansion,
              e_nom=capacity,
              e_nom_max=n_config.at["CO2 Liq storage", "max capacity"],
              capital_cost=capital_cost,
              marginal_cost=tech_costs.at["CO2 storage tank", "VOM"],
              lifetime = tech_costs.at["CO2 storage tank", "lifetime"],
              e_cyclic=True)

        n.add("Link",
              prefix + "CO2 liquefaction return",
              bus0=bust_st,
              bus1=co2_bus,
              efficiency=1,
              marginal_cost=loop_tol,
              p_nom_extendable=expansion,
              p_nom = capacity,
              p_nom_max=n_config.at["CO2 Liq storage", "max capacity"])

        n.add("Link",
              prefix + "CO2 liquefaction",
              carrier = carrier,
              bus0=co2_bus,
              bus1=bust_st,
              bus2=local_EL_bus,
              efficiency=1,
              efficiency2= -1 * tech_costs.at["CO2 liquefaction small", "electricity-input"],
              capital_cost=int(capital_cost>0) * tech_costs.at["CO2 liquefaction small", "fixed"],
              p_nom_extendable=expansion,
              marginal_cost=loop_tol,
              lifetime = tech_costs.at["CO2 liquefaction small", 'lifetime'],
              p_nom=capacity, 
              p_nom_max=n_config.at["CO2 Liq storage", "max capacity"])

        add_CO2_liquid_sequestration(n, inputs_dict, n_options, bust_st )

        return n

    # --- determine capacity additions ---
    techs = ["CO2 Liq storage"]
    cap_to_add, exp_to_add = tech_to_add(techs, n0_dict)

    # === Main additions ===
    t = "CO2 Liq storage"
    ensure_carrier(n, name=t)

    if t in cap_to_add:
        capacity = n_config.at[t, "initial capacity"]
        _exi_cc = _exi_capital_cost("CO2 storage tank small", t, tech_costs)
        n = add_CO2_Liq_storage_cap_exp(n, prefix="EXI_", capital_cost=_exi_cc, capacity=capacity, expansion=False, carrier= t)

    if t in exp_to_add:
        capital_cost = tech_costs.at["CO2 storage tank small", "fixed"] * n_config.at[t, "cost factor"]
        n = add_CO2_Liq_storage_cap_exp(n, prefix="", capital_cost=capital_cost, capacity=0, expansion=True, carrier = t)

    return n


def add_compressor_and_storage(n, n_flags, tech_costs, n_config, comp_dict):
    """
    Add general compression and gas storage (cylinders/vessels/baloon) systems.
    Includes heat integration to LT/DH heat networks and auxiliary electric buses.



    return n and comp_dict (updated)
    """

    #comp_dict = {'plant' : plant_name, # ----> '' for centralized H2 compressor
    #            'local EL bus': local_EL_bus,
    #            'Heat DH bus' :local_heat_buses [0],
    #            'Heat LT bus' :local_heat_buses [1],
    #            'in bus' : 'H2 production', # look up in n_symbiosis
    #            'out bus' : 'H2 to MeOH',  # look up in n_symbiosis
    #            'storage bus' : 'H2 storage', # look up in n_symbiosis
    #            'compressor capacity' :   0, # from plant call: compressor initial capacity
    #            'storage capacity' : 0, # from plant call:  storage initial capacity
    #            'compressor expansion' :   0, # from plant call: compressor expansion
    #            'storage expansion' : 0, #H2 from plant call: storage expansion
    #            'cost multiplier' : 1.0, # optional CAPEX scaling, see below
    # }


    # --- Snapshot network state ---
    n0_dict = get_network_status(n)

    # Optional per-call CAPEX multiplier. Defaults to 1.0, so every existing caller is
    # unaffected. Used by 'methanol from biogas' to cover the OXYGEN store and its
    # compressor without modelling an O2 bus: at 150 bar O2 is 210 kg/m3 against H2's
    # 11.4, so although the ATR needs 5.8x the MASS of O2 per MWh_H2 it occupies only
    # 0.31x the VOLUME; and compression work per kg scales with 1/M, giving 0.36x the
    # duty. Vessel factor 1.31, compressor factor 1.36 -- ~1.35 covers both.
    # CAVEAT: CAPEX only. The O2 compressor's ELECTRICITY (~0.36x the H2 storage
    # compressor's) is NOT represented.
    _cost_mult = float(comp_dict.get('cost multiplier', 1.0))

    def _is_blank(x):
        return (x is None) or (isinstance(x, float) and np.isnan(x)) or (isinstance(x, str) and x.strip() == "")

    def _has_bus(n, bus_name):
        return (not _is_blank(bus_name)) and (bus_name in n.buses.index)

    def _warn_skip(msg):
        print(f"⚠️ [compressor/storage] {msg}")

    # ==========================================================
    # 1. CHECK AND ADD BUSES
    # ==========================================================
    def en_balance_comp_storage(n, comp_dict):
        # INPUTS:
        # comp_dict = {'plant' : 'methanation biogas', # ----> '' for centralized H2 compressor
        #           'local EL bus': methanation_buses.at['local EL bus', 'methanation biogas'],
        #           'Heat DH bus' :methanation_buses.at['Heat DH', 'methanation biogas'],
        #           'Heat LT bus' :methanation_buses.at['Heat LT', 'methanation biogas'],
        #           'IN bus' : methanation_buses.at['CO2 in bus', 'methanation'],
        #           'OUT bus' : methanation_buses.at['CO2 in bus', 'methanation biogas'],
        #           'ST bus' : '',
        # }
        from scripts.technology_inputs import symbiosis_n, compressor_calculation

        # Match inputs buses to streams in symbiosis_n
        comp_streams = {}
        if 'IN bus' in comp_dict and comp_dict['IN bus'] in n.buses.index:
            comp_streams['IN stream'] = n.buses.loc[comp_dict['IN bus'], 'properties']

        if 'OUT bus' in comp_dict and comp_dict['OUT bus'] in n.buses.index:
            comp_streams['OUT stream'] = n.buses.loc[comp_dict['OUT bus'], 'properties']

        if 'ST bus' in comp_dict and comp_dict['ST bus'] in n.buses.index:
            comp_streams['ST stream'] = n.buses.loc[comp_dict['ST bus'], 'properties']
            fluid = symbiosis_n.at[n.buses.loc[comp_dict['ST bus'], 'properties'], 'fluid']
            if 'CO2' in fluid:
                comp_streams['ST OUT stream'] = f'{fluid} from HP storage'

        # ------- calculate compressor energy demand --------
        compressor_data = compressor_calculation(comp_streams, symbiosis_n)
        return compressor_data
    # ==========================================================
    # 2. COMPRESSION LINK
    # ==========================================================

    def add_compressor_cap_exp(n, prefix, capital_cost, marginal_cost, lifetime, capacity, expansion, comp_dict, compressor_data):
        # Ensure all buses referenced by this link exist
        for k in ["IN bus", "OUT bus", "local EL bus", "Heat DH bus", "Heat LT bus"]:
            if not _has_bus(n, comp_dict.get(k)):
                _warn_skip(f"skip main compressor link because '{k}' bus is blank/missing")
                return n

        # Determine whether main compression is required
        main_el = None
        if compressor_data is not None and not compressor_data.empty:
            main_el = compressor_data.at["electricity-input", "main compression"]

        # Skip if compressor not needed / no data / zero work
        if main_el is None:
            return n
        try:
            main_el = float(main_el)
        except (TypeError, ValueError):
            return n
        if main_el <= 0.0:
            return n

        # Add compressor link
        link_kwargs = dict(
            bus0=comp_dict["IN bus"],
            bus1=comp_dict["OUT bus"],
            bus2=comp_dict["local EL bus"],
            bus3=comp_dict["Heat DH bus"],
            bus4=comp_dict["Heat LT bus"],
            carrier = 'compressors',
            efficiency=1.0,
            efficiency2=-main_el,
            efficiency3=float(compressor_data.at["heat-output DH", "main compression"]),
            efficiency4=float(compressor_data.at["heat-output LT", "main compression"]),
            p_nom_extendable=expansion,
            p_nom=capacity,
            p_nom_max=n_config.at[f"{fluid} compressor", "max capacity"],
            capital_cost=capital_cost,
            marginal_cost=marginal_cost,
            lifetime = lifetime,
        )

        name_prefix = prefix + f"{plant_name} {fluid} compressor"
        n, link_name, added = add_link_if_new(n, name_prefix, link_kwargs)
        if not added:
            print(f"{name_prefix} skipped because of an equal component present in the network")

        return n

    # ==========================================================
    # 2. HIGH-PRESSURE VESSELS / CYLINDERS STORAGE
    # ==========================================================
    def add_HP_storage_aux(n, comp_dict, compressor_data):

        # Need a valid storage bus to build storage send/return links
        if not _has_bus(n, comp_dict.get("ST bus")):
            _warn_skip(f"skip HP storage aux for plant='{comp_dict.get('plant')}' because ST bus is blank/missing")
            return n

        # check if storage compressor is requested
        if compressor_data.at["electricity-input", 'storage compression']:
            # --- Charging (compression to storage) ---
            capex_recomp = tech_costs.at["hydrogen storage compressor", "fixed"] * n_config.at["H2 compressor", "cost factor"]
            link_kwargs = dict(
                  bus0=comp_dict['OUT bus'],
                  bus1=comp_dict['ST bus'],
                  bus2=comp_dict['local EL bus'],
                  bus3=comp_dict['Heat DH bus'],
                  bus4=comp_dict['Heat LT bus'],
                  carrier = 'compressors',
                  efficiency=1,
                  efficiency2=-compressor_data.at["electricity-input", 'storage compression'],
                  efficiency3=compressor_data.at['heat-output DH', 'storage compression'],
                  efficiency4=compressor_data.at["heat-output LT", 'storage compression'],
                  p_nom_extendable=True,
                  capital_cost = capex_recomp
                  )

            name_prefix = f"{plant_name} {fluid} storage send comp"
            n, link_name, added = add_link_if_new(n, name_prefix, link_kwargs)
            if not added:
                print(f"{name_prefix} skipped because of an equal component present in the network")

            # --- Discharging (from storage to HP network) ---
            link_kwargs = dict(
                  bus0=comp_dict['ST bus'],
                  bus1=comp_dict['OUT bus'],
                  efficiency=1,
                  p_nom_extendable=True,
                  marginal_cost=loop_tol)

            name_prefix = f"{plant_name} {fluid} storage return"
            n, link_name, added = add_link_if_new(n, name_prefix, link_kwargs)
            if not added:
                print(f"{name_prefix} skipped because of an equal component present in the network")

        return n

    def add_HP_storage_cap_exp(n, prefix, capital_cost, lifetime, capacity, expansion, comp_dict):
        # Need a valid storage bus to build storage send/return links
        if not _has_bus(n, comp_dict.get("ST bus")):
            _warn_skip(f"skip HP storage aux for plant='{comp_dict.get('plant')}' because ST bus is blank/missing")
            return n

        link_kwargs = dict(
              bus=comp_dict['ST bus'],
              carrier= 'HP gas storage',
              e_nom_extendable=expansion,
              e_nom=capacity,
              e_nom_max=n_config.at[f"{fluid} HP storage", "max capacity"],
              capital_cost=capital_cost,
              lifetime=lifetime,
              e_cyclic=True)

        name_prefix = prefix + f"{plant_name} {fluid} HP storage"
        n, link_name, added = add_store_if_new(n, name_prefix, link_kwargs)
        if not added:
            print(f"{name_prefix} skipped because of an equal component present in the network")

        return n

    # ==========================================================
    # 4. CAPITAL AND MARGINAL COSTS FOR DIFFERENT FLUIDS
    # ==========================================================
    def get_cc_mc_compressor(fluid):
        # gets correct capital and marginal cost for the compressor depending on the fluid

        if fluid in ('Hydrogen', 'H2'):
            capital_cost = tech_costs.at["hydrogen storage compressor", "fixed"] * n_config.at['H2 HP storage', "cost factor"] * _cost_mult
            marginal_cost = tech_costs.at["hydrogen storage compressor", "VOM"] * n_config.at['H2 HP storage', "cost factor"]
            lifetime =  tech_costs.at["hydrogen storage compressor", "lifetime"]

        elif fluid in ('CarbonDioxide', 'CO2'):
            capital_cost = tech_costs.at["CO2 industrial compressor", "fixed"] * n_config.at[
                "CO2 compressor", "cost factor"]
            marginal_cost = tech_costs.at["CO2 industrial compressor", "VOM"] * n_config.at[
                "CO2 compressor", "cost factor"]
            lifetime = tech_costs.at["CO2 industrial compressor", "lifetime"]

        elif fluid in ('Methane', 'CH4', 'biogas', 'Biogas'):
            capital_cost = tech_costs.at['CH4 (g) fill compressor station', 'fixed'] * n_config.at[
                "CH4 compressor", "cost factor"]
            marginal_cost = tech_costs.at['CH4 (g) fill compressor station', "VOM"] * n_config.at[
                "CH4 compressor", "cost factor"]
            lifetime = tech_costs.at['CH4 (g) fill compressor station', "lifetime"]

        else:
            # Unknown fluid type → skip safely
            print(f"⚠️ Skipping {fluid} compressor: unsupported fluid '{fluid}'.")
            return None, None, None

        return capital_cost, marginal_cost, lifetime

    def get_cc_mc_hp_storage(fluid):
        """
        Return capital_cost and marginal_cost for HP storage, depending on the fluid.
        Returns (None, None) if the fluid is not recognized (e.g. CH4).
        """

        if fluid in ("Hydrogen", "H2"):
            capital_cost = (
                    tech_costs.at["hydrogen storage tank type 1", "fixed"]
                    * n_config.at["H2 HP storage", "cost factor"] * _cost_mult
            )
            marginal_cost = (
                    tech_costs.at["hydrogen storage tank type 1", "VOM"]
                    * n_config.at["H2 HP storage", "cost factor"]
            )
            lifetime =  tech_costs.at["hydrogen storage tank type 1", "lifetime"]


        elif fluid in ("CarbonDioxide", "CO2"):
            capital_cost = (
                    tech_costs.at["CO2 storage cylinders", "fixed"]
                    * n_config.at["CO2 HP storage", "cost factor"]
            )
            marginal_cost = (
                    tech_costs.at["CO2 storage cylinders", "VOM"]
                    * n_config.at["CO2 HP storage", "cost factor"]
            )
            lifetime =  tech_costs.at["CO2 storage cylinders", "lifetime"]

        else:
            # Unknown fluid type → skip safely
            print(f"⚠️ Skipping {fluid} HP storage: unsupported fluid '{fluid}'.")
            return None, None, None

        return capital_cost, marginal_cost, lifetime

    # ==========================================================
    # 4. Build components
    # ==========================================================
    # Required buses for ANY compressor/link to make sense
    req_keys = ["IN bus", "OUT bus", "local EL bus", "Heat DH bus", "Heat LT bus"]
    missing = [k for k in req_keys if not _has_bus(n, comp_dict.get(k))]
    if missing:
        _warn_skip(f"skip build for plant='{comp_dict.get('plant')}' missing/blank buses: {missing}")
        return n

    # add fluid that is compressed top components name
    fluid = symbiosis_n.at[n.buses.at[comp_dict['IN bus'],'properties'], 'fluid'] # note must be compatible with symbiosis_n and n_congif #TODO make it more general

    # dd carriers
    ensure_carrier(n, 'compressors')
    ensure_carrier(n,'HP gas storage')

    # --- Centralized {fluid} compressor and HP storage
    if not comp_dict['plant']:
        techs = [f"{fluid} compressor", f"{fluid} HP storage"]

        # check if tech exists already in the model (versus n_config.yaml settings)
        cap_to_add, exp_to_add = tech_to_add(techs, n0_dict)

        # sanity check : assign initial capacities for central plants only if they exist in n_config
        capacity = [
            n_config.at[f"{fluid} compressor", 'capacity']
            if (f"{fluid} compressor" in n_config.index and 'capacity' in n_config.columns)
            else 0,
            n_config.at[f"{fluid} HP storage", 'capacity']
            if (f"{fluid} storage" in n_config.index and 'capacity' in n_config.columns)
            else 0
        ]

    # --- Plant-specific components
    else:
        plant_name = comp_dict['plant']
        techs = [f"{plant_name} {fluid} compressor", f"{plant_name} {fluid} HP storage"]

        # check if any initial capacity is requested from the plant_function
        capacity = [comp_dict['compressor capacity'], comp_dict['storage capacity']]

        # check if expansion is requested from the plant_function and if it is allowed by n_config
        if fluid == 'biogas': # HP storage for biogas not available
            n_config.at[f"{fluid} HP storage", 'expansion'] = False

        expansion = [comp_dict['compressor expansion'] * n_config.at[f"{fluid} compressor", 'expansion'],
                     comp_dict['storage expansion'] * n_config.at[f"{fluid} HP storage", 'expansion']]

        # check if the components are already present in the network (sanity check)
        _existing = {x for k in ('links', 'stores') for x in n0_dict.get(k, [])}
        cap_missing = ['EXI_' + t not in _existing for t in techs]
        exp_missing = [t not in _existing for t in techs]

        # Add t if, it has a capacity to be installed from the plant call and if it is missing in the network
        cap_to_add = [t for t, b, m in zip(techs, capacity, cap_missing) if b and m] # Initial capacities to be added

        # Add t if, the capacity of the plant needs to be expanded and if it is allowed to expand the compont, and if it is missing in the network
        exp_to_add = [t for t, c, m in zip(techs, expansion, exp_missing) if
                      m and (c is not None) and (c > 0)]  # capacity expansion to be added

    # --- add compressor ---------------
    t = techs[0]

    # calculate compressor and storage energy balance
    if (t in cap_to_add) or (t in exp_to_add):
        compressor_data = en_balance_comp_storage(n, comp_dict)

    # add compressor
    capital_cost, marginal_cost, lifetime = get_cc_mc_compressor(fluid)

    if t in cap_to_add:
        _cf = n_config.at[f"{fluid} compressor", "cost factor"] if f"{fluid} compressor" in n_config.index else 1
        _base_cc = capital_cost / max(_cf, 1e-9) if capital_cost else 0
        _exi_cc = _exi_capital_cost(f"{fluid} compressor", f"{fluid} compressor", tech_costs,
                                     pre_annualized_cc=_base_cc)
        n = add_compressor_cap_exp(n = n, prefix=f"EXI_", capital_cost=_exi_cc, marginal_cost = marginal_cost, lifetime =lifetime, capacity=capacity[0], expansion=False, comp_dict = comp_dict, compressor_data = compressor_data)

    if t in exp_to_add:
        n = add_compressor_cap_exp(n = n, prefix="", capital_cost=capital_cost, marginal_cost=marginal_cost, lifetime =lifetime, capacity=0, expansion=True, comp_dict = comp_dict, compressor_data = compressor_data)

    # --- add HP Storage (only H2 and CO2) ---
    if n_flags["storage"]:
        t = techs[1]
        capital_cost, marginal_cost, lifetime = get_cc_mc_hp_storage(fluid)

        if (t in cap_to_add) or (t in exp_to_add):
            n = add_HP_storage_aux(n, comp_dict, compressor_data)

        if t in cap_to_add:
            _cf = n_config.at[f"{fluid} HP storage", "cost factor"] if f"{fluid} HP storage" in n_config.index else 1
            _base_cc = capital_cost / max(_cf, 1e-9) if capital_cost else 0
            _exi_cc = _exi_capital_cost(f"{fluid} HP storage", f"{fluid} HP storage", tech_costs,
                                         pre_annualized_cc=_base_cc)
            n = add_HP_storage_cap_exp(
                n, prefix="EXI_", capital_cost=_exi_cc, lifetime= lifetime, capacity=capacity[1], expansion=False, comp_dict = comp_dict)

        if t in exp_to_add:
            n = add_HP_storage_cap_exp(n, prefix="", capital_cost=capital_cost, lifetime= lifetime, capacity=0, expansion=True, comp_dict = comp_dict)

    return n


def add_battery_old(n, n_flags, inputs_dict, tech_costs, n_config):
    """
    Add a battery storage system connected to the main or renewable electricity bus.

    Includes inverter and optional capacity expansion.
    """

    # --- Allocation & Dependencies ---
    allocation = n_flags.get("storage", False)
    dependencies = [n_flags.get("renewables", False)]
    if not (allocation and any(dependencies)): # just one between symbiosis and renewable is necessary
        return n

    # --- Snapshot network state ---
    n0_dict = get_network_status(n)


    # ==========================================================
    # 1. ADD BATTERY (STORE + CHARGER/DISCHARGER)
    # ==========================================================
    def add_battery_cap_exp(n, prefix, capital_cost, capacity, expansion, carrier):
        """
        Add a battery system with inverter (AC/DC coupling).
        """
        st_bus = "battery"
        local_EL_bus = 'El3' #'El3 bus'

        # Ensure required buses exist
        bus_dict = {
            "bus_list": [st_bus, local_EL_bus],
            "carrier_list": ["El", 'El'],
            "unit_list": ["MW", 'MW']
        }
        n = add_requirements_buses(n, bus_dict, symbiosis_n)

        # Add electricity connection
        #local_EL_bus = 'El_battery'
        #n = add_local_el_connections(n, local_EL_bus, inputs_dict, n_flags, tech_costs, n_config, n_options)

        # --- Storage unit ---
        n.add("Store",
              prefix + "battery",
              carrier=carrier,
              bus=st_bus,
              e_cyclic=True,
              e_nom_extendable=expansion,
              e_nom=capacity,
              e_nom_max=n_config.at["battery", "max capacity"],
              lifetime = tech_costs.at["battery storage", 'lifetime'],
              capital_cost=capital_cost,
              marginal_cost= loop_tol)

        # --- Charging link (AC → DC) ---
        n.add("Link",
              prefix + "battery charger",
              carrier=carrier,
              bus0=local_EL_bus,
              bus1=st_bus,
              efficiency=tech_costs.at["battery inverter", "efficiency"],
              lifetime = tech_costs.at["battery inverter", "lifetime"],
              p_nom=capacity / n_config.at["battery", "max hours"],
              p_nom_extendable=expansion,
              capital_cost=(tech_costs.at["battery inverter", "fixed"]
                            * n_config.at["battery", "cost factor"]
                            * int(capital_cost > 0)),
              marginal_cost = loop_tol)

        # --- Discharging link (DC → AC) ---
        n.add("Link",
              prefix + "battery discharger",
              carrier = carrier,
              bus0=st_bus,
              bus1=local_EL_bus,
              efficiency=tech_costs.at["battery inverter", "efficiency"],
              p_nom=capacity * n_config.at["battery", "ramp limit down"],
              p_nom_extendable=expansion
              )  # inverter cost only on charger side

        return n

    # ==========================================================
    # 2. BUILD COMPONENTS
    # ==========================================================

    techs = ["battery"]
    cap_to_add, exp_to_add = tech_to_add(techs, n0_dict)

    t = "battery"
    if t in cap_to_add:
        capacity = n_config.at[t, "initial capacity"]
        _exi_cc = _exi_capital_cost("battery storage", t, tech_costs)
        n = add_battery_cap_exp(n=n, prefix="EXI_", capital_cost=_exi_cc, capacity=capacity, expansion=False,carrier = t)

    if t in exp_to_add:
        capital_cost = tech_costs.at["battery storage", "fixed"] * n_config.at[t, "cost factor"]
        n = add_battery_cap_exp(n=n, prefix="", capital_cost=capital_cost, capacity=0, expansion=True, carrier = t)

    return n


def add_battery(n, n_flags, inputs_dict, tech_costs, n_config):
    """
    Add a battery storage system connected to the main or renewable electricity bus.

    Includes inverter and optional capacity expansion.
    """

    # --- Allocation & Dependencies ---
    allocation = n_flags.get("storage", False)
    dependencies = [n_flags.get("renewables", False)]
    if not (allocation and any(dependencies)): # just one between symbiosis and renewable is necessary
        return n

    # --- Snapshot network state ---
    n0_dict = get_network_status(n)


    # ==========================================================
    # 1. ADD BATTERY (STORE + CHARGER/DISCHARGER)
    # ==========================================================
    def add_battery_cap_exp(n, prefix, capital_cost, capacity, expansion, carrier):
        """
        Add a battery system with inverter (AC/DC coupling).
        """
        local_EL_bus = 'El3' #'El3 bus'

        # Ensure required buses exist
        bus_dict = {
            "bus_list": [local_EL_bus],
            "carrier_list": ['El'],
            "unit_list": ['MW']
        }
        n = add_requirements_buses(n, bus_dict, symbiosis_n)

        # Add electricity connection

        # --- Storage unit ---
        n.add("StorageUnit",
              prefix + "battery",
              bus=local_EL_bus,
              carrier=carrier,
              max_hours=n_config.at["battery", "max hours"],
              efficiency_store=tech_costs.at["battery inverter", "efficiency"],
              efficiency_dispatch=tech_costs.at["battery inverter", "efficiency"],
              lifetime=tech_costs.at["battery storage", "lifetime"],
              p_nom_extendable=expansion,
              p_nom= capacity,
              p_nom_max= n_config.at["battery", "max capacity"],
              cyclic_state_of_charge=True,
              capital_cost=capital_cost)
        return n

    # ==========================================================
    # 2. BUILD COMPONENTS
    # ==========================================================

    techs = ["battery"]
    cap_to_add, exp_to_add = tech_to_add(techs, n0_dict)

    t = "battery"
    ensure_carrier(n, t)

    if t in cap_to_add:
        capacity = n_config.at[t, "initial capacity"]
        _exi_cc = (_exi_capital_cost("battery storage", t, tech_costs) / n_config.at["battery", "max hours"]
                   + _exi_capital_cost("battery inverter", t, tech_costs))
        n = add_battery_cap_exp(n=n, prefix="EXI_", capital_cost=_exi_cc, capacity=capacity, expansion=False,carrier = t)

    if t in exp_to_add:
        capital_cost = (tech_costs.at["battery storage", "fixed"]/n_config.at["battery", "max hours"] + tech_costs.at["battery inverter", "fixed"])  * n_config.at[t, "cost factor"]
        n = add_battery_cap_exp(n=n, prefix="", capital_cost=capital_cost, capacity=0, expansion=True, carrier = t)

    return n



def add_thermal_storage(n, n_flags, inputs_dict, tech_costs, n_config):
    """Thermal energy storage — all as Store + Links::

      TES DH         : Store + bidirectional HX Link  (Heat DH ↔ TES DH bus)
      TES concrete   : Store + bidirectional HX Link  (Heat MT ↔ TES concrete bus)
      TES concrete El: Store + electric charger Link  (El3 → TES concrete El bus)
                             + heat discharger Link   (TES concrete El bus → Heat MT)

    Power-to-energy ratios are enforced via min_max_hours constraints added in
    helpers.add_custom_constraints_stores (called from build_model_solve_network).

    Note: bidirectional links apply efficiency in the forward direction only
    (PyPSA convention: p1 = -eff * p0).  For DH and concrete HX efficiencies
    close to 1 the round-trip asymmetry is negligible; standing_loss in the
    Store captures the dominant thermal losses.
    """

    allocation = n_flags.get("storage", False)
    dependencies = [n_flags.get("symbiosis", False)]
    if not (allocation and all(dependencies)):
        return n

    n0_dict = get_network_status(n)
    techs = ["TES DH", "TES concrete", "TES concrete El"]
    cap_to_add, exp_to_add = tech_to_add(techs, n0_dict)

    def _mmh(tech_key, col):
        """Return min_max_hours value from n_config, or 0 if missing."""
        if col not in n_config.columns or tech_key not in n_config.index:
            return 0.0
        v = n_config.at[tech_key, col]
        return float(v) if v is not None and not pd.isna(v) else 0.0

    def _eff(tech_key, col, fallback):
        """Return efficiency from n_config if explicitly set, else fallback to tech_costs value."""
        if col in n_config.columns and tech_key in n_config.index:
            v = n_config.at[tech_key, col]
            if v is not None and not (isinstance(v, float) and pd.isna(v)):
                return float(v)
        return float(fallback)

    def _hx_eff(tech_key, col, fallback):
        """Efficiency of a bidirectional HX link. Must be 1: with p_min_pu=-1, a value
        below 1 becomes a gain on reverse flow. Model losses on the Store instead."""
        eff = _eff(tech_key, col, fallback)
        if not np.isclose(eff, 1.0):
            raise ValueError(f"{tech_key}: '{col}' = {eff}, but its HX link is bidirectional "
                             "and needs efficiency 1. Use 'standing loss' for storage losses.")
        return eff

    def _exi_link_cap(energy_mwh, mmh):
        """EXI link p_nom [MW] = initial store energy / min_max_hours."""
        return float(energy_mwh) / float(mmh) if mmh and mmh > 0 else 0.0

    # ==========================================================
    # 1. TES DH — Store + bidirectional HX Link (Heat DH)
    # ==========================================================
    def add_TES_DH(n, prefix, cap_store, cap_link, cc_store, cc_link, expansion, carrier):
        tes_bus  = "TES DH bus"
        heat_bus = "Heat DH"
        bus_dict = {
            "bus_list":    [heat_bus, tes_bus],
            "carrier_list": ["Heat",  carrier],
            "unit_list":    ["MW",    "MW"],
        }
        n = add_requirements_buses(n, bus_dict, symbiosis_n)

        n.add("Link",
              prefix + "TES DH HX",
              carrier=carrier,
              bus0=heat_bus,
              bus1=tes_bus,
              p_min_pu=-1,   # bidirectional; efficiency=1 avoids energy creation on reverse flow
              efficiency=_hx_eff("TES DH", "efficiency charge",
                                 tech_costs.at["central water tank charger", "efficiency"]),
              p_nom_extendable=expansion,
              p_nom=cap_link,
              p_nom_max=n_config.at["TES DH", "max capacity"],
              capital_cost=cc_link,
              lifetime=tech_costs.at["central water tank storage", "lifetime"])

        n.add("Store",
              prefix + "TES DH storage",
              carrier=carrier,
              bus=tes_bus,
              e_nom_extendable=expansion,
              e_nom=cap_store,
              e_cyclic=True,
              standing_loss=n_config.at["TES DH", "standing loss"],
              capital_cost=cc_store,
              lifetime=tech_costs.at["central water tank storage", "lifetime"])
        return n

    # ==========================================================
    # 2. TES concrete — Store + bidirectional HX Link (Heat MT)
    # ==========================================================
    def add_TES_concrete(n, prefix, cap_store, cap_link, cc_store, cc_link, expansion, carrier):
        tes_bus  = "TES concrete bus"
        heat_bus = "Heat MT"
        bus_dict = {
            "bus_list":    [heat_bus, tes_bus],
            "carrier_list": ["Heat",  carrier],
            "unit_list":    ["MW",    "MW"],
        }
        n = add_requirements_buses(n, bus_dict, symbiosis_n)

        n.add("Link",
              prefix + "TES concrete HX",
              carrier=carrier,
              bus0=heat_bus,
              bus1=tes_bus,
              p_min_pu=-1,   # bidirectional; efficiency=1 avoids energy creation on reverse flow
              efficiency=_hx_eff("TES concrete", "efficiency charge", 1.0),
              p_nom_extendable=expansion,
              p_nom=cap_link,
              p_nom_max=n_config.at["TES concrete", "max capacity"],
              capital_cost=cc_link,
              lifetime=tech_costs.at["Concrete-discharger", "lifetime"])

        n.add("Store",
              prefix + "TES concrete storage",
              carrier=carrier,
              bus=tes_bus,
              e_nom_extendable=expansion,
              e_nom=cap_store,
              e_cyclic=True,
              standing_loss=n_config.at["TES concrete", "standing loss"],
              capital_cost=cc_store,
              lifetime=tech_costs.at["Concrete-store", "lifetime"])
        return n

    # ==========================================================
    # 3. TES concrete El — Store + electric charger + heat discharger
    # ==========================================================
    def add_TES_concrete_El(n, prefix, cap_store, cap_charger, cap_discharger,
                             cc_store, cc_charger, cc_discharger, expansion, carrier):
        tes_bus     = "TES concrete El bus"
        heat_bus    = "Heat MT"
        local_el_bus = "El_TES_concrete_El"
        bus_dict = {
            "bus_list":    [heat_bus, tes_bus],
            "carrier_list": ["Heat",  carrier],
            "unit_list":    ["MW",    "MW"],
        }
        n = add_requirements_buses(n, bus_dict, symbiosis_n)
        n = add_local_el_connections(n, local_el_bus, inputs_dict, n_flags,
                                     tech_costs, n_config, n_options)

        # Charger: El3 → TES bus  (resistive high-temperature heating)
        n.add("Link",
              prefix + "TES concrete El charger",
              carrier=carrier,
              bus0=local_el_bus,
              bus1=tes_bus,
              efficiency=_eff("TES concrete El", "efficiency charge",
                              tech_costs.at["Concrete-charger", "efficiency"]),
              p_nom_extendable=expansion,
              p_nom=cap_charger,
              p_nom_max=n_config.at["TES concrete El", "max capacity"],
              capital_cost=cc_charger,
              lifetime=tech_costs.at["Concrete-charger", "lifetime"])

        # Discharger: TES bus → Heat MT
        n.add("Link",
              prefix + "TES concrete El discharger",
              carrier=carrier,
              bus0=tes_bus,
              bus1=heat_bus,
              efficiency=_eff("TES concrete El", "efficiency discharge",
                              tech_costs.at["Concrete-discharger", "efficiency"]),
              p_nom_extendable=expansion,
              p_nom=cap_discharger,
              p_nom_max=n_config.at["TES concrete El", "max capacity"],
              capital_cost=cc_discharger,
              lifetime=tech_costs.at["Concrete-discharger", "lifetime"])

        n.add("Store",
              prefix + "TES concrete El storage",
              carrier=carrier,
              bus=tes_bus,
              e_nom_extendable=expansion,
              e_nom=cap_store,
              e_cyclic=True,
              standing_loss=n_config.at["TES concrete El", "standing loss"],
              capital_cost=cc_store,
              lifetime=tech_costs.at["Concrete-store", "lifetime"])
        return n

    # ==========================================================
    # 4. BUILD COMPONENTS
    # ==========================================================
    cf = lambda t: n_config.at[t, "cost factor"]

    # --- TES DH ---
    t = "TES DH"
    ensure_carrier(n, t)
    if t in cap_to_add:
        e0  = n_config.at[t, "initial capacity"]          # MWh (store energy)
        mmh = _mmh(t, "min_max_hours")
        n = add_TES_DH(n, "EXI_",
                       cap_store=e0, cap_link=_exi_link_cap(e0, mmh),
                       cc_store=_exi_capital_cost("central water tank storage", t, tech_costs),
                       cc_link=0.0, expansion=False, carrier=t)
    if t in exp_to_add:
        n = add_TES_DH(n, "",
                       cap_store=0, cap_link=0,
                       cc_store=tech_costs.at["central water tank storage", "fixed"] * cf(t),
                       cc_link=0.0, expansion=True, carrier=t)

    # --- TES concrete ---
    t = "TES concrete"
    ensure_carrier(n, t)
    if t in cap_to_add:
        e0  = n_config.at[t, "initial capacity"]          # MWh (store energy)
        mmh = _mmh(t, "min_max_hours")
        n = add_TES_concrete(n, "EXI_",
                             cap_store=e0, cap_link=_exi_link_cap(e0, mmh),
                             cc_store=_exi_capital_cost("Concrete-store", t, tech_costs),
                             cc_link=_exi_capital_cost("Concrete-discharger", t, tech_costs),
                             expansion=False, carrier=t)
    if t in exp_to_add:
        n = add_TES_concrete(n, "",
                             cap_store=0, cap_link=0,
                             cc_store=tech_costs.at["Concrete-store", "fixed"] * cf(t),
                             cc_link=tech_costs.at["Concrete-discharger", "fixed"] * cf(t),
                             expansion=True, carrier=t)

    # --- TES concrete El ---
    t = "TES concrete El"
    ensure_carrier(n, t)
    if t in cap_to_add:
        e0      = n_config.at[t, "initial capacity"]      # MWh (store energy)
        mmh_c   = _mmh(t, "min_max_hours_charge")
        mmh_d   = _mmh(t, "min_max_hours_discharge")
        n = add_TES_concrete_El(n, "EXI_",
                                cap_store=e0,
                                cap_charger=_exi_link_cap(e0, mmh_c),
                                cap_discharger=_exi_link_cap(e0, mmh_d),
                                cc_store=_exi_capital_cost("Concrete-store", t, tech_costs),
                                cc_charger=_exi_capital_cost("Concrete-charger", t, tech_costs),
                                cc_discharger=_exi_capital_cost("Concrete-discharger", t, tech_costs),
                                expansion=False, carrier=t)
    if t in exp_to_add:
        n = add_TES_concrete_El(n, "",
                                cap_store=0, cap_charger=0, cap_discharger=0,
                                cc_store=tech_costs.at["Concrete-store", "fixed"] * cf(t),
                                cc_charger=tech_costs.at["Concrete-charger", "fixed"] * cf(t),
                                cc_discharger=tech_costs.at["Concrete-discharger", "fixed"] * cf(t),
                                expansion=True, carrier=t)

    return n


def add_heat_pump(n, n_flags, inputs_dict, tech_costs):
    """Add an industrial heat pump connecting LT and DH heat networks."""

    # Allocation (who can build it) and dependencies
    allocation = n_flags['symbiosis']
    dependencies = n_flags['symbiosis']

    if allocation and dependencies:

        def add_heat_pump_cap_exp(n, prefix, capital_cost, capacity, expansion, carrier):
            # Ensure buses exist
            bus_dict = {
                'bus_list': ['Heat DH', 'Heat LT'],
                'carrier_list': ['Heat', 'Heat'],
                'unit_list': ['MW', 'MW'],

            }
            n = add_requirements_buses(n, bus_dict, symbiosis_n)

            # Add electricity connection
            local_EL_bus = 'El_heat_pump'

            n = add_local_el_connections(n, local_EL_bus, inputs_dict, n_flags, tech_costs, n_config, n_options)

            # Add the heat pump link
            COP = tech_costs.at['industrial heat pump medium temperature', 'efficiency']

            n.add(
                'Link',
                prefix + 'heat pump',
                carrier = carrier,
                bus0=local_EL_bus,     # electricity input
                bus1='Heat DH',        # useful heat output
                bus2='Heat LT',        # low-temperature heat source
                efficiency=COP,        # output (DH)
                efficiency2=-(COP - 1),# input (LT), negative because it’s consumed
                capital_cost=capital_cost,
                marginal_cost=tech_costs.at['industrial heat pump medium temperature', 'VOM'],
                lifetime = tech_costs.at['industrial heat pump medium temperature', 'lifetime'],
                p_nom_extendable=expansion,
                p_nom=capacity,
                p_nom_max=n_config.at['heat pump', 'max capacity'],
            )
            return n

        # Snapshot of the current network (for tech_to_add)
        n0_dict = get_network_status(n)

        # Determine whether to add existing or expandable capacity
        techs = ['heat pump']
        cap_to_add, exp_to_add = tech_to_add(techs, n0_dict)

        t = 'heat pump'
        ensure_carrier(n,t)

        if t in cap_to_add:
            capacity = n_config.at[t, 'initial capacity']
            _exi_cc = _exi_capital_cost('industrial heat pump medium temperature', t, tech_costs)
            n = add_heat_pump_cap_exp(
                n=n, prefix='EXI_', capital_cost=_exi_cc, capacity=capacity, expansion=False, carrier =t)

        if t in exp_to_add:
            capital_cost = (
                tech_costs.at['industrial heat pump medium temperature', 'fixed']
                * n_config.at[t, 'cost factor']
            )
            n = add_heat_pump_cap_exp(n=n, prefix='', capital_cost=capital_cost, capacity=0, expansion=True, carrier = t)

    return n

# ------- BUILD PYPSA NETWORK MAIN FUNCTIONS-------------


def add_targets(n, plant, inputs_dict, tech_costs, n_options, targets_dict):
    """Add exogenous energy demands / selling links (CH4, H2, Methanol) and corresponding delivery/storage links.

    ::

        INPUTS
        plant : str  — matches the technology key used in the plant-adding section
        OUTPUTS
        product_bus : str  — the collection bus for this product; used as bus1 in plant multilinks
                             (plants inject directly into the collection bus)
    """

    # HELPERS
    def clean_series(df, network):
        # ---- Helper to process demand/price series safely (expects 1-col DataFrames) ----
        s = df.iloc[:, 0].astype(float)
        s.index = pd.DatetimeIndex(s.index).tz_localize(None)
        return s.reindex(network.snapshots).fillna(0.0)

    def build_bus_list_demand_or_price(driver, plant):
        """Return (bus_list, demand_ts, price_ts, e_product).

        bus_list always has two elements:
          [0] product collection bus   e.g. "CH4 collection"  ← tagged for discovery
          [1] delivery/demand bus      e.g. "CH4 delivery"

        All plants producing the same product inject directly into the shared [0]
        collection bus (bus1 of the plant multilink).  The collection-to-delivery
        link and the Store/Load at [1] are created only once per product.
        """
        bus_list = None
        demand_ts = None
        price_ts = None
        e_product = None

        if driver == "price":
            p_H2   = clean_series(inputs_dict["price_H2"], n)
            p_meoh = clean_series(inputs_dict["price_meoh"], n)

            if "price_CH4" in inputs_dict:
                p_CH4 = clean_series(inputs_dict["price_CH4"], n)
            else:
                en_market_prices = en_market_prices_w_CO2(inputs_dict, tech_costs, n_options)
                p_CH4 = en_market_prices["CH4_grid_sell_price"].reindex(n.snapshots).ffill()

            weights = n.snapshot_weightings["objective"]

            # Premiums as incentives for e/bio-methane
            premium_bioCH4 = float(inputs_dict.get('premium_bioCH4', 0.0))
            premium_eCH4   = float(inputs_dict.get('premium_eCH4', 0.0))

            if "biogas" in plant.lower():
                bus_list  = ["bioCH4 collection", "CH4 delivery"]
                demand_ts = clean_series(inputs_dict["CH4_demand"], n)
                e_product = float((demand_ts * weights).sum())
                price_ts  = p_CH4 - premium_bioCH4   # price_ts already negative

            if "methanation" in plant.lower():
                bus_list  = ["eCH4 collection", "CH4 delivery"]
                demand_ts = clean_series(inputs_dict["CH4_demand"], n)
                e_product = float((demand_ts * weights).sum())
                price_ts  = p_CH4 - premium_eCH4

            if any(k in plant.lower() for k in ["electrolysis", "aec", "pemec", "soec"]):
                bus_list  = ["H2 collection", "H2 delivery"]
                demand_ts = clean_series(inputs_dict["H2_input_demand"], n)
                e_product = float((demand_ts * weights).sum())
                price_ts  = p_H2

            if any(k in plant.lower() for k in ["Methanol", "methanolisation", "meoh"]):
                bus_list  = ["Methanol collection", "Methanol delivery"]
                demand_ts = clean_series(inputs_dict["Methanol_input_demand"], n)
                e_product = float((demand_ts * weights).sum())
                price_ts  = p_meoh

        elif driver == "demand":
            if "biogas" in plant.lower():
                bus_list  = ["bioCH4 collection", "CH4 delivery"]
                demand_ts = clean_series(inputs_dict["CH4_demand"], n)
            if "methanation" in plant.lower():
                bus_list  = ["eCH4 collection", "CH4 delivery"]
                demand_ts = clean_series(inputs_dict["CH4_demand"], n)
            if any(k in plant.lower() for k in ["electrolysis", "aec", "pemec", "soec"]):
                bus_list  = ["H2 collection", "H2 delivery"]
                demand_ts = clean_series(inputs_dict["H2_input_demand"], n)
            if any(k in plant.lower() for k in ["Methanol", "methanolisation", "meoh"]):
                bus_list  = ["Methanol collection", "Methanol delivery"]
                demand_ts = clean_series(inputs_dict["Methanol_input_demand"], n)

        else:
            raise ValueError("targets_dict['driver'] must be either 'price' or 'demand'.")

        return bus_list, demand_ts, price_ts, e_product

    def add_targets_per_product(n, driver, product, carrier, unit, bus_list, demand_ts, price_ts, e_product):
        """Wire the product collection topology (created once per product).

        bus_list = [collection bus, delivery/demand bus]

        Plants inject directly into bus_list[0] (collection bus) via their own
        multilink's bus1.  This function creates the shared infrastructure only:

        Collection-to-delivery link + Store/Load (created once across all plants):
          demand:  bus_list[0] → bus_list[1],  named "{product}_collection_to_demand"
          price:   bus_list[0] → bus_list[1],  named "{product}_collection_to_delivery"

        bus_list[0] (collection) is tagged so other modules can find it without
        hardcoded names.
        """
        bus_dict = {
            "bus_list": bus_list,
            "carrier_list": [carrier] * len(bus_list),
            "unit_list":    [unit]    * len(bus_list),
        }
        n = add_requirements_buses(n, bus_dict, symbiosis_n)
        ensure_carrier(n, product)

        # Tag the collection bus — discoverable by add_symbiosis and other modules.
        n.buses.loc[bus_list[0], "is_product_bus"] = True
        n.buses.loc[bus_list[0], "product"]        = product

        # ── Collection → delivery: created once regardless of how many plants ──
        if driver == "demand":
            lk_ext = f"{product}_collection_to_demand"
            if lk_ext not in n.links.index:
                n.add(
                    "Link",
                    lk_ext,
                    carrier=product,
                    bus0=bus_list[0],
                    bus1=bus_list[1],
                    efficiency=1.0,
                    p_nom_extendable=True,
                    marginal_cost=0.0,
                )

            load_name = bus_list[1] # create only one
            if load_name not in n.loads.index:
                n.add("Load", load_name, bus=bus_list[1], carrier=carrier)
                n.loads_t.p_set[load_name] = demand_ts.reindex(n.snapshots)

                # Delivery store: sized by inputs_dict; None or 0 => rigid demand (no store)
                product_key = bus_list[1].replace(" delivery", "")   # "CH4", "H2", "Methanol"
                _store_key = f"{product_key}_store_e_nom_max"
                store_e_nom_max = inputs_dict.get(_store_key, float("inf"))
                if store_e_nom_max is not None and store_e_nom_max > 0:
                    store_kwargs = dict(
                        bus              = bus_list[1],
                        e_nom_extendable = True,
                        e_cyclic         = True,
                    )
                    if store_e_nom_max != float("inf"):
                        store_kwargs["e_nom_max"] = store_e_nom_max
                    n.add("Store", f"{bus_list[1]} store", **store_kwargs)

        elif driver == "price":
            lk_ext = f"{product}_collection_to_delivery"
            if lk_ext not in n.links.index:
                n.add(
                    "Link",
                    lk_ext,
                    carrier=product,
                    bus0=bus_list[0],
                    bus1=bus_list[1],
                    efficiency=1.0,
                    p_nom_extendable=True,
                )
                n.links_t.marginal_cost[lk_ext] = price_ts.reindex(n.snapshots)

                n.links.loc[lk_ext, "is_product_sale"] = True
                n.links.loc[lk_ext, "product"]         = product

            # Create one single store for all CH4 products
            store_name = f"{bus_list[1]} store"
            if store_name not in n.stores.index:
                n.add(
                    "Store",
                    store_name,
                    bus=bus_list[1],
                    e_nom_extendable=True,
                    e_cyclic=False,
                    e_nom_max=e_product,
                )

        return n

    # ---- Driver-dependent settings ----
    driver = targets_dict["driver"]
    bus_list, demand_ts, price_ts, e_product = build_bus_list_demand_or_price(driver, plant)

    product_bus = bus_list[0]

    if bus_list is None:
        raise ValueError(f"Could not determine product for plant='{plant}' (driver={driver}).")
    # ==============================================================
    # 1. bioCH4 / eCH4
    # ==============================================================
    if "biogas" in plant.lower():
        n = add_targets_per_product(n, driver=driver, product='bioCH4', carrier='gas', unit='MW',
                                    bus_list=bus_list, demand_ts=demand_ts, price_ts=price_ts, e_product=e_product)

    elif "methanation" in plant.lower():
        n = add_targets_per_product(n, driver=driver, product='eCH4', carrier='gas', unit='MW',
                                    bus_list=bus_list, demand_ts=demand_ts, price_ts=price_ts, e_product=e_product)

    # ==============================================================
    # 2. HYDROGEN
    # ==============================================================
    elif any(k in plant.lower() for k in ["electrolysis", "aec", "pemec", "soec"]):
        n = add_targets_per_product(n, driver = driver, product = 'H2', carrier = 'H2', unit = 'MW', bus_list = bus_list, demand_ts = demand_ts, price_ts = price_ts, e_product = e_product)

    # ==============================================================
    # 3. METHANOL
    # ==============================================================
    elif any(k in plant.lower() for k in ["Methanol", "methanolisation", "meoh"]):
        n = add_targets_per_product(n, driver = driver, product = 'Methanol', carrier = 'H2', unit = 'MW', bus_list = bus_list, demand_ts = demand_ts, price_ts = price_ts, e_product = e_product)

    else:
        raise ValueError("Plant not associate with a valid product/target")

    return n, product_bus


# AGENTS
def add_biogas(n, n_flags, inputs_dict, tech_costs):
    """function that add the biogas plant to the network and all the dependecies if not preset in the network yet"""

    GL_eff = inputs_dict['GL_eff']
    en_market_prices = en_market_prices_w_CO2(inputs_dict, tech_costs, n_options)
    en_market_prices = {k: v.reindex(n.snapshots).ffill() for k, v in en_market_prices.items()}

    # take a status of the network before adding components
    n0_dict = get_network_status(n)

    if n_flags['biogas']:

        # ------- add EL connections------------
        local_EL_bus = 'El_biogas'
        n = add_local_el_connections(n, local_EL_bus, inputs_dict, n_flags, tech_costs, n_config, n_options)

        # -----add local heat connections
        plant_name = 'biogas'
        heat_bus_dict = {'Heat MT': 0,
                         'Heat LT': 1}
        n, new_heat_buses = add_local_heat_connections(n, heat_bus_dict, plant_name=plant_name, n_flags=n_flags,
                                                       tech_costs=tech_costs, n_config=n_config)

        # ------- adding functions ------------

        def add_biogas_aux(n):
            bus_dict = {'bus_list': ['Dig biomass', 'Digestate', 'biogas'],
                        'carrier_list': ['Dig biomass', 'Digestate', 'gas'],
                        'unit_list': ['t/h DM', 't/h DM', 'MW'],
                        }
            # add required buses if not in the network
            n = add_requirements_buses(n, bus_dict, symbiosis_n)

            # ------- Digestible biomass -------
            n.add(
                "Generator",
                "Dig biomass market",
                bus='Dig biomass',
                carrier='Dig biomass',
                p_nom_extendable=True,
                marginal_cost=n_options.at['Dig biomass' , 'price'] / GL_eff.loc["bioCH4", "SkiveBiogas"],
            )
            n.generators.loc["Dig biomass market", "e_sum_max"] = n_options.at['Dig biomass','max capacity']

            # ---- DM digestate  store
            n.add("Store",
                  "Digestate",
                  bus="Digestate",
                  e_nom_extendable=True,
                  e_nom_max=float("inf"),
                  e_cyclic=False)
            return n

        def add_biogas_cap_exp(n, prefix, capital_cost, capacity, expansion, carrier):
            bus_dict = {'bus_list': ['Dig biomass', 'Digestate', 'biogas'],
                        'carrier_list': ['Dig biomass', 'Digestate', 'gas'],
                        'unit_list': ['t/h', 't/h DM', 'MW'],
                        }

            # add required buses if not in the network
            n = add_requirements_buses(n, bus_dict, symbiosis_n)

            name = prefix + 'biogas'
            n.add("Link",
                  name = name,
                  carrier = carrier,
                  bus0="Dig biomass",
                  bus1="biogas",
                  bus2=new_heat_buses[1],  # "Heat LT",
                  bus3=local_EL_bus,  # 'El_biogas',
                  bus4='Digestate',
                  efficiency=GL_eff.loc["bioCH4", "SkiveBiogas"],
                  efficiency2=GL_eff.loc["Heat LT", "SkiveBiogas"],
                  efficiency3=GL_eff.loc["El2 bus", "SkiveBiogas"] * 0.5,
                  efficiency4=GL_eff.loc["DM digestate", "SkiveBiogas"],
                  lifetime = tech_costs.at['biogas','lifetime'],
                  p_nom_extendable = expansion,
                  p_nom = capacity,
                  p_nom_max = n_config.at['biogas', 'max capacity'],
                  capital_cost = capital_cost)
            return n

        def add_biogas_storage_cap_exp(n, prefix, capital_cost, capacity, expansion, carrier):
            bus_dict = {'bus_list': ['biogas'],
                        'carrier_list': ['gas'],
                        'unit_list': ['MW'],
                        }
            # add required buses if not in the network
            n = add_requirements_buses(n, bus_dict, symbiosis_n)

            n.add('Store',
                  name = prefix + 'biogas store',
                  carrier = carrier,
                  bus='biogas',
                  e_nom_extendable=expansion,
                  e_nom = capacity,
                  capital_cost=capital_cost,
                  e_nom_max=n_config.at['biogas storage','max capacity'],
                  e_cyclic=True,
                  lifetime = tech_costs.at["biogas storage", "lifetime"])
            return n

        def add_biogas_upgrading_aux (n):

            bus_dict = {'bus_list': ['CO2 sep', 'CO2 pure atm'],
                        'carrier_list': ['CO2', 'CO2'],
                        'unit_list': ['t/h', 't/h'],
                        }

            n = add_requirements_buses(n, bus_dict, symbiosis_n)

            # -----------infinite Store of biogenic CO2 (venting to ATM)
            n.add("Store",
                  "CO2 biogenic out",
                  bus="CO2 pure atm",
                  e_nom_extendable=True,
                  e_nom_max=float("inf"),
                  e_cyclic=False,
                  )

            n.add("Link",
                  "CO2 sep to atm",
                  bus0="CO2 sep",
                  bus1="CO2 pure atm",
                  efficiency=1,
                  p_nom_extendable=True)

            return n

        def add_biogas_upgrading_cap_exp(n, product_bus, prefix, capital_cost, capacity, expansion, carrier):
            """ product_bus: str # is the bus for deliver of bioCH4, set by the add_targets function"""

            bus_dict = {'bus_list': ['NG', 'CO2 sep', 'biogas'],
                        'carrier_list': ['gas', 'CO2', 'gas'],
                        'unit_list': ['MW', 't/h', 'MW'],
                        }
            # add required buses if not in the network
            n = add_requirements_buses(n, bus_dict, symbiosis_n)

            n.add("Link",
                  name =  prefix + 'biogas upgrading',
                  carrier = carrier,
                  bus0="biogas",
                  bus1= product_bus, #"bioCH4",
                  bus2="CO2 sep",
                  bus3=new_heat_buses[0],  # "Heat MT",
                  bus4=local_EL_bus,
                  efficiency=1,
                  efficiency2=GL_eff.loc["CO2 pure", "SkiveBiogas"] / GL_eff.loc["bioCH4", "SkiveBiogas"],
                  efficiency3=GL_eff.loc["Heat MT", "SkiveBiogas"] / GL_eff.loc["bioCH4", "SkiveBiogas"],
                  efficiency4=GL_eff.loc["El2 bus", "SkiveBiogas"] * 0.5 / GL_eff.loc["bioCH4", "SkiveBiogas"],
                  p_nom_extendable=expansion,
                  p_nom = capacity,
                  p_nom_max = n_config.at['biogas upgrading', 'max capacity'],
                  lifetime = tech_costs.at['biogas upgrading', 'lifetime'],
                  capital_cost= capital_cost,
                  marginal_cost=tech_costs.at['biogas upgrading', 'VOM']
                  )

            # existing or additional NG boiler
            capacity_boiler = np.abs(capacity * n.links.at[prefix + 'biogas upgrading', 'efficiency3'] / tech_costs.at['gas boiler steam', 'efficiency']) * 1.01 # lock the capacity to the biogas upgrading,
            p_nom_max_boiler = n_config.at['biogas upgrading', 'max capacity'] * np.abs(n.links.at[prefix + 'biogas upgrading', 'efficiency3']) / \
                        tech_costs.at['gas boiler steam', 'efficiency'] * 1.01  # lock the max capacity to the biogas upgrading

            name_lk = prefix + 'biogas upgrading' + '_' + "NG boiler"
            n.add("Link",
                  name = name_lk,
                  carrier = carrier,
                  bus0="NG",
                  bus1=new_heat_buses[0],
                  efficiency=tech_costs.at['gas boiler steam', 'efficiency'],
                  p_nom_extendable=expansion,
                  p_nom = capacity_boiler,
                  p_nom_max = p_nom_max_boiler,
                  # Not reversible. Boiler heat reaches the symbiosis net through the
                  # plant's Heat MT connection. A reverse flow would turn heat into NG.
                  p_min_pu = 0,
                  lifetime = tech_costs.at['gas boiler steam','lifetime'],
                  capital_cost= tech_costs.at['gas boiler steam', 'fixed'] * n_config.at['NG boiler','cost factor'] * int(capital_cost > 0),
                  )
            n.links_t.marginal_cost.loc[:, name_lk] = en_market_prices["NG_grid_price"]

            return n

        def add_dewatering_cap_exp(n, prefix, capital_cost, capacity, expansion, carrier):

            # Required buses
            bus_dict = {'bus_list': ['Digestate', 'moist biomass'],
                        'carrier_list': ['Digestate', 'moist biomass'],
                        'unit_list': ['t/h DM', 't/h DM'],
                        }

            # add required buses if not in the network
            n = add_requirements_buses(n, bus_dict, symbiosis_n)

            n.add('Link',
                  name =  prefix + 'dewatering',
                  carrier = carrier,
                  bus0='Digestate',
                  bus1='moist biomass',
                  bus2=local_EL_bus,
                  efficiency=tech_costs.at['centrifugal dewatering', 'DM separation'],  # tDM out /in
                  efficiency2=-1 * tech_costs.at['centrifugal dewatering', 'electricity-input'],  # MWel / tDM in
                  p_nom_extendable=expansion,
                  p_nom = capacity,
                  p_nom_max = n_config.at['dewatering', 'max capacity'],
                  capital_cost=capital_cost)
            return n
        
        def add_biogas_engine_cap_exp(n, prefix, capital_cost, capacity, expansion, carrier):
            """Add engine to burn biogas and produce electricity and heat.
            Coupled directly to renewable output. CO2 into CO2 sink.
            """

            name = prefix + "biogas engine"

            # ensure electricity bus exists
            n = add_requirements_buses(n, {
                'bus_list': ['El3'],
                'carrier_list': ['El'],
                'unit_list': ['MW']
            }, symbiosis_n)
            
            # biogas engine as link
            n.add("Link",
                name,
                carrier=carrier,
                bus0="biogas",
                bus1=new_heat_buses[0], # reused MT_biogas
                bus2="El3", # renewables electricity bus
                efficiency=tech_costs.at["biogas engine", "efficiency"] * tech_costs.at["biogas engine", "c_b"],
                efficiency2=tech_costs.at["biogas engine", "efficiency"],
                marginal_cost=tech_costs.at["biogas engine", "VOM"],
                lifetime=tech_costs.at["biogas engine", "lifetime"],
                **_unit_commitment(n_config, "biogas engine"),
                p_nom_extendable=expansion,
                p_nom=capacity,
                p_nom_max=n_config.at["biogas engine", "max capacity"],
                capital_cost=capital_cost,
            )

            return n

        # ------- Check techs to add ------------
        techs = ['biogas','biogas storage', 'biogas upgrading', 'dewatering', 'biogas engine']
        cap_to_add, exp_to_add = tech_to_add(techs, n0_dict)

        # add biogas plant
        t = 'biogas'
        ensure_carrier(n, t)

        if t in cap_to_add + exp_to_add:
            n = add_biogas_aux(n)

        if t in cap_to_add:
            capacity = n_config.at[t, 'initial capacity'] / GL_eff.loc["bioCH4", "SkiveBiogas"]
            _exi_cc = _exi_capital_cost('biogas', t, tech_costs) / GL_eff.loc["bioCH4", "SkiveBiogas"]
            n = add_biogas_cap_exp(n= n, prefix = 'EXI_', capital_cost = _exi_cc, capacity = capacity, expansion= False, carrier = t)

        if t in exp_to_add:
            capital_cost = tech_costs.at['biogas', 'fixed'] / GL_eff.loc["bioCH4", "SkiveBiogas"] * n_config.at[t,'cost factor']
            n = add_biogas_cap_exp(n=n, prefix = '', capital_cost=capital_cost, capacity = 0, expansion=True, carrier = t)

        # Add biogas storage
        t = 'biogas storage'
        ensure_carrier(n, t)

        if t in cap_to_add:
            capacity = n_config.at[t, 'initial capacity']
            _exi_cc = _exi_capital_cost('biogas storage', t, tech_costs)
            n = add_biogas_storage_cap_exp(n= n, prefix = 'EXI_', capital_cost = _exi_cc, capacity= capacity, expansion= False, carrier = t)

        if t in exp_to_add:
            capital_cost = tech_costs.at['biogas storage', 'fixed'] * n_config.at[t,'cost factor']
            n = add_biogas_storage_cap_exp(n=n, prefix = '', capital_cost=capital_cost, capacity=0, expansion=True, carrier = t)

        # Biogas upgrading
        t = 'biogas upgrading'
        ensure_carrier(n, t)
        n , product_bus  = add_targets(n, plant = t, inputs_dict = inputs_dict, tech_costs = tech_costs, n_options = n_options, targets_dict = targets_dict)

        if t in cap_to_add + exp_to_add:
            n = add_biogas_upgrading_aux(n)

        if t in cap_to_add:
            capacity = n_config.at[t,'initial capacity']
            _exi_cc = _exi_capital_cost('biogas upgrading', t, tech_costs)
            n = add_biogas_upgrading_cap_exp(n= n, product_bus = product_bus, prefix = 'EXI_', capital_cost = _exi_cc, capacity= capacity, expansion= False, carrier = t)

        if t in exp_to_add:
            capital_cost = tech_costs.at['biogas upgrading', 'fixed'] * n_config.at[t,'cost factor']
            n = add_biogas_upgrading_cap_exp(n=n, product_bus = product_bus, prefix = '', capital_cost=capital_cost, capacity=0, expansion=True, carrier = t)

        # dewatering of digestate fibers
        t = 'dewatering'
        ensure_carrier(n, t)

        if t in cap_to_add:
            capacity = n_config.at['dewatering', 'initial capacity']
            _exi_cc = _exi_capital_cost('centrifugal dewatering', t, tech_costs)
            n = add_dewatering_cap_exp(n=n, prefix='EXI_', capital_cost=_exi_cc, capacity=capacity, expansion=False, carrier = t)

        if t in exp_to_add:
            capital_cost = tech_costs.at['centrifugal dewatering', "fixed"] * n_config.at['dewatering', 'cost factor']
            n = add_dewatering_cap_exp(n=n, prefix='', capital_cost=capital_cost, capacity=0, expansion=True, carrier = t)

        # biogas engine
        t = 'biogas engine'
        ensure_carrier(n, t)
        # add exisitng capacity
        if t in cap_to_add:
            capacity = n_config.at[t, 'initial capacity']
            _exi_cc = _exi_capital_cost('biogas engine', t, tech_costs)
            n = add_biogas_engine_cap_exp(n, prefix='EXI_', capital_cost=_exi_cc, capacity=capacity, expansion=False, carrier=t)
        # add expandable engine
        if t in exp_to_add:
            capital_cost = tech_costs.at['biogas engine', 'fixed'] * n_config.at[t, 'cost factor']
            n = add_biogas_engine_cap_exp(n, prefix='', capital_cost=capital_cost, capacity=0, expansion=True, carrier=t)

        # add grid connections for both cases
        if t in cap_to_add + exp_to_add:
            # add connection to the external grid (based on "add_local_el_connections")
            gc_init = n_config.at['grid connection', 'initial capacity']
            if gc_init > 0:
                _exi_cc = _exi_capital_cost('distribution grid reinforcement', 'grid connection', tech_costs)
                n = add_grid_connection_cap_exp(
                    n, 'EXI_El3_to_DK1', _exi_cc, gc_init, False,
                    carrier='grid connection',
                    en_market_prices=en_market_prices,
                    tech_costs=tech_costs,
                )
            if n_config.at['grid connection', 'expansion']:
                cost = (tech_costs.at['distribution grid reinforcement', 'fixed']
                        * n_config.at['grid connection', 'cost factor'])
                n = add_grid_connection_cap_exp(
                    n, 'El3_to_DK1', cost, 0, True,
                    carrier='grid connection',
                    en_market_prices=en_market_prices,
                    tech_costs=tech_costs,
            )
        
        # log new components
        new_components = log_new_components(n, n0_dict)

    else:
        keylist = ['links', 'generators', 'loads', 'stores', 'buses']
        new_components = {key: [] for key in keylist}

    return n, new_components

def add_renewables(n, n_flags, inputs_dict, tech_costs):
    """Add renewable generation (wind and PV) and grid connection to the network."""

    # Retrieve time series and reindex to match network snapshots
    CF_wind = inputs_dict["CF_wind"].reindex(n.snapshots).astype(float)
    CF_solar = inputs_dict["CF_solar"].reindex(n.snapshots).astype(float)

    # Market prices (incl. CO2 adjustment)
    en_market_prices = en_market_prices_w_CO2(inputs_dict, tech_costs, n_options)
    en_market_prices = {k: v.reindex(n.snapshots).ffill() for k, v in en_market_prices.items()}

    # Snapshot of network before adding new components
    n0_dict = get_network_status(n)

    if not n_flags.get('renewables', False):
        empty = {k: [] for k in ['links', 'generators', 'loads', 'stores', 'buses']}
        return n, empty

    # ----------------------------------------------------------------------
    # Helper functions
    # ----------------------------------------------------------------------
    def add_onwind_cap_exp(n, prefix, capital_cost, capacity, expansion, carrier):
        n = add_requirements_buses(n, {
            'bus_list': ['El3'],
            'carrier_list': ['El'],
            'unit_list': ['MW']
        }, symbiosis_n)

        name = f"{prefix}onshorewind"
        n.add("Generator",
              name=name,
              bus="El3",
              carrier=carrier,
              p_nom_max=n_config.at['onwind', 'max capacity'],
              p_nom_extendable=expansion,
              p_nom=capacity,
              lifetime = tech_costs.at['onwind','lifetime'],
              capital_cost=capital_cost,
              marginal_cost=tech_costs.at['onwind', 'VOM'],
              p_max_pu=CF_wind["CF wind"])
        n.generators_t.p_max_pu[name] = CF_wind
        return n

    def add_solar_cap_exp(n, prefix, capital_cost, capacity, expansion, carrier):
        n = add_requirements_buses(n, {
            'bus_list': ['El3'],
            'carrier_list': ['El'],
            'unit_list': ['MW']
        }, symbiosis_n)

        name = f"{prefix}solar"
        n.add("Generator",
              name=name,
              bus="El3",
              carrier=carrier,
              p_nom_max=n_config.at['solar', 'max capacity'],
              lifetime=tech_costs.at['solar', 'lifetime'],
              p_nom_extendable=expansion,
              p_nom=capacity,
              capital_cost=capital_cost,
              marginal_cost=tech_costs.at['solar', 'VOM'])
        n.generators_t.p_max_pu[name] = CF_solar
        return n

    # ----------------------------------------------------------------------
    # Add technologies
    # ----------------------------------------------------------------------

    techs = ['onwind', 'solar', 'grid connection']
    cap_to_add, exp_to_add = tech_to_add(techs, n0_dict)

    # Onshore wind
    if 'onwind' in (cap_to_add or exp_to_add):
        t = 'wind'
        ensure_carrier(n, t)

    if 'onwind' in cap_to_add:
        cap = n_config.at['onwind', 'initial capacity']
        _exi_cc = _exi_capital_cost('onwind', 'onwind', tech_costs)
        n = add_onwind_cap_exp(n, 'EXI_', _exi_cc, cap, False, carrier = t)
    if 'onwind' in exp_to_add:
        cost = tech_costs.at['onwind', 'fixed'] * n_config.at['onwind', 'cost factor']
        n = add_onwind_cap_exp(n, '', cost, 0, True, carrier = t)

    # Solar PV
    if 'solar' in (cap_to_add or exp_to_add):
        t = 'solar'
        ensure_carrier(n, t)

    if 'solar' in cap_to_add:
        cap = n_config.at['solar', 'initial capacity']
        _exi_cc = _exi_capital_cost('solar', 'solar', tech_costs)
        n = add_solar_cap_exp(n, 'EXI_', _exi_cc, cap, False, carrier = t)
    if 'solar' in exp_to_add:
        cost = tech_costs.at['solar', 'fixed'] * n_config.at['solar', 'cost factor']
        n = add_solar_cap_exp(n, '', cost, 0, True, carrier = t)

    # Grid connection
    if 'grid connection' in (cap_to_add or exp_to_add):
        t = 'grid connection'
        ensure_carrier(n, t)

    if 'grid connection' in cap_to_add:
        cap = n_config.at['grid connection', 'initial capacity']
        _exi_cc = _exi_capital_cost('distribution grid reinforcement', 'grid connection', tech_costs)
        n = add_grid_connection_cap_exp(n, 'EXI_El3_to_DK1', _exi_cc, cap, False, carrier = t, en_market_prices=en_market_prices, tech_costs=tech_costs)
    if 'grid connection' in exp_to_add:
        cost = tech_costs.at['distribution grid reinforcement', 'fixed'] * n_config.at['grid connection', 'cost factor']
        n = add_grid_connection_cap_exp(n, 'El3_to_DK1', cost, 0, True, carrier = t, en_market_prices=en_market_prices, tech_costs=tech_costs)

    # ----------------------------------------------------------------------
    new_components = log_new_components(n, n0_dict)
    return n, new_components

def add_electrolysis(n, n_flags, inputs_dict, tech_costs):
    """Add electrolysis system (H2 production) to the network."""

    n0_dict = get_network_status(n)

    if not n_flags.get('electrolysis', False):
        empty = {k: [] for k in ['links', 'generators', 'loads', 'stores', 'buses']}
        return n, empty

    # inputs
    H2_input_demand = inputs_dict['H2_input_demand']

    def electrolysis_aux(n, plant):
        # Local electricity hub
        local_EL_bus = f"El_{plant}"
        n = add_local_el_connections(n, local_EL_bus, inputs_dict, n_flags, tech_costs, n_config, n_options)
        link_rfnbos = f"DK1_to_{local_EL_bus}"

        # tag the link for creating stochastic scenario with UNIQUE CARRIER
        ensure_carrier(n,"rfnbos_grid_import")
        n.links.at[link_rfnbos, "carrier"] = "rfnbos_grid_import"  # or any unique carrier

        # ADD RFNBO constraint on use of grid electricity
        p_max_pu_rfnbos = add_el_grid_import_RFNBOs(inputs_dict, rfnbos_dict)
        p_max_pu_rfnbos = p_max_pu_rfnbos.reindex(n.snapshots).astype(float)
        n.links_t.p_max_pu[link_rfnbos] = p_max_pu_rfnbos

        return n, local_EL_bus, link_rfnbos

    # ---------- Choose tech_costs size variant (large/small) depending on H2 demand
    # Shared across AEC/PEMEC/SOEC: all three read the same size tier.
    def get_electrolysis_size_suffix():
        return " large" if H2_input_demand.iloc[:, 0].sum() > 0 else " small"

    # ---------- Electrolyzer component builders (AEC / PEMEC / SOEC)
    def add_AEC_cap_exp(n, product_bus, prefix, capital_cost, capacity, expansion, carrier, tech_name):

        n = add_requirements_buses(n, {
            'bus_list': ['El3'],
            'carrier_list': ['El'],
            'unit_list': ['MW'],
        }, symbiosis_n)

        # ---------- Add local heat connections (AEC rejects heat)
        heat_bus_dict = {'Heat LT': 1}
        n, new_heat_buses = add_local_heat_connections(n, heat_bus_dict, plant_name=carrier, n_flags=n_flags,
                                                       tech_costs=tech_costs, n_config=n_config)

        name = f"{prefix}AEC"

        n.add("Link",
              name=name,
              bus0=local_EL_bus,
              bus1=product_bus,
              carrier = carrier,
              bus2=new_heat_buses[0],  # Heat LT
              efficiency=tech_costs.at[tech_name, 'efficiency'],
              efficiency2=tech_costs.at[tech_name, 'efficiency-heat'],
              lifetime=tech_costs.at[tech_name, 'lifetime'],
              capital_cost=capital_cost,
              marginal_cost=tech_costs.at[tech_name, 'VOM'],
              p_nom_extendable=expansion,
              p_nom=capacity,
              p_nom_max=n_config.at['AEC', 'max capacity'],
              **_unit_commitment(n_config, "AEC"),
              ramp_limit_up=n_config.at['AEC', 'ramp limit up'],
              ramp_limit_down=n_config.at['AEC', 'ramp limit down']
              )

        return n

    def add_PEMEC_cap_exp(n, product_bus, prefix, capital_cost, capacity, expansion, carrier, tech_name):

        n = add_requirements_buses(n, {
            'bus_list': ['El3'],
            'carrier_list': ['El'],
            'unit_list': ['MW'],
        }, symbiosis_n)

        # ---------- Add local heat connections (PEMEC rejects heat)
        heat_bus_dict = {'Heat LT': 1}
        n, new_heat_buses = add_local_heat_connections(n, heat_bus_dict, plant_name=carrier, n_flags=n_flags,
                                                       tech_costs=tech_costs, n_config=n_config)

        name = f"{prefix}PEMEC"

        n.add("Link",
              name=name,
              bus0=local_EL_bus,
              bus1=product_bus,
              carrier = carrier,
              bus2=new_heat_buses[0],  # Heat LT
              efficiency=tech_costs.at[tech_name, 'efficiency'],
              efficiency2=tech_costs.at[tech_name, 'efficiency-heat'],
              lifetime=tech_costs.at[tech_name, 'lifetime'],
              capital_cost=capital_cost,
              marginal_cost=tech_costs.at[tech_name, 'VOM'],
              p_nom_extendable=expansion,
              p_nom=capacity,
              p_nom_max=n_config.at['PEMEC', 'max capacity'],
              **_unit_commitment(n_config, "PEMEC"),
              ramp_limit_up=n_config.at['PEMEC', 'ramp limit up'],
              ramp_limit_down=n_config.at['PEMEC', 'ramp limit down']
              )

        return n

    def add_SOEC_cap_exp(n, product_bus, prefix, capital_cost, capacity, expansion, carrier, tech_name):
        # SOEC delivers at LOW pressure, unlike AEC and PEMEC. DEA's water-electrolysis
        # chapter names only AEC and PEMEC as able to "deliver hydrogen at pressures as
        # high as 30 bar", which is the pressure the shared 'H2 collection' bus carries.
        # So SOEC injects into its own LP bus and a compressor lifts it to the header;
        # without this it would receive 30 bar hydrogen for free, worth 1.93 kWh/kg_H2
        # (5.8% of the hydrogen LHV) that it never paid for.
        #
        # The LP pressure lives in p_config ("H2 SOEC outlet") and is NOT a sourced
        # number -- see the warning there.
        n = add_requirements_buses(n, {
            'bus_list': ['El3', 'H2 SOEC LP'],
            'carrier_list': ['El', 'H2'],
            'unit_list': ['MW', 'MW'],
        }, symbiosis_n)
        soec_lp_bus = 'H2 SOEC LP'
        header_bus = product_bus          # 'H2 collection', 30 bar

        # ---------- Add local heat connections (SOEC consumes heat, drawn from Heat MT)
        heat_bus_dict = {'Heat MT': -1}  # process needs heat input
        n, new_heat_buses = add_local_heat_connections(n, heat_bus_dict, plant_name=carrier, n_flags=n_flags,
                                                       tech_costs=tech_costs, n_config=n_config)

        name = f"{prefix}SOEC"

        n.add("Link",
              name=name,
              bus0=local_EL_bus,
              bus1=soec_lp_bus,          # LP outlet, lifted to the header by the compressor below
              carrier = carrier,
              bus2=new_heat_buses[0],  # Heat MT input
              efficiency=tech_costs.at[tech_name, 'efficiency'],
              efficiency2=-tech_costs.at[tech_name, 'efficiency-heat'],
              lifetime=tech_costs.at[tech_name, 'lifetime'],
              capital_cost=capital_cost,
              marginal_cost=tech_costs.at[tech_name, 'VOM'],
              p_nom_extendable=expansion,
              p_nom=capacity,
              p_nom_max=n_config.at['SOEC', 'max capacity'],
              **_unit_commitment(n_config, "SOEC"),
              ramp_limit_up=n_config.at['SOEC', 'ramp limit up'],
              ramp_limit_down=n_config.at['SOEC', 'ramp limit down']
              )

        # ---------------------------------------------------------------
        # Lift SOEC's low-pressure hydrogen to the shared 30 bar header.
        # No storage here (ST bus blank) -- this is a pass-through compressor,
        # not a buffer. Heat DH/LT are the aftercooling sinks, as for every
        # other compressor in the model.
        # ---------------------------------------------------------------
        n, _soec_heat = add_local_heat_connections(n, {'Heat DH': 1, 'Heat LT': 1},
                                                   'SOEC', n_flags, tech_costs, n_config)
        n = add_compressor_and_storage(n, n_flags, tech_costs, n_config, {
            'plant': 'SOEC',
            'local EL bus': local_EL_bus,
            'Heat DH bus': _soec_heat[0],
            'Heat LT bus': _soec_heat[1],
            'IN bus':  soec_lp_bus,
            'OUT bus': header_bus,
            'ST bus':  '',
            'compressor capacity': capacity * tech_costs.at[tech_name, 'efficiency'],  # SOEC p_nom is electricity
            'storage capacity': 0,
            'compressor expansion': expansion,
            'storage expansion': False,
        })

        # ---------------------------------------------------------------
        # Local fallback heat source (NG + electric boiler) for SOEC's Heat
        # MT draw, mirroring methanolisation's own Heat MT consumption
        # (add_meoh): symbiosis-network heat alone may not cover SOEC's
        # demand, so a local boiler sized to the link's own heat-input
        # ratio (efficiency2) is added when central heat isn't available.
        # ---------------------------------------------------------------
        if not n_flags.get("central_heat", False):
            add_local_boilers(
                n=n,
                local_EL_bus=local_EL_bus,
                local_heat_bus=new_heat_buses[0],
                name=name,
                heat_efficiency_plant="efficiency2",
                tech_costs=tech_costs,
                inputs_dict=inputs_dict,
                capacity=capacity,
                expansion=expansion,
                carrier=carrier,
                capital_cost=capital_cost,
                n_config=n_config,
                n_options=n_options,
            )

        return n

    # ---------- Determine what to add
    techs = ['AEC', 'PEMEC', 'SOEC']
    cap_to_add, exp_to_add = tech_to_add(techs, n0_dict)

    if cap_to_add or exp_to_add:
        # shared local electricity hub across all three electrolysis techs —
        # keeps the bus named 'El_electrolysis', which add_max_RE_sales_constraint
        # (helpers.py) looks up by that exact name.
        n, local_EL_bus, link_rfnbos = electrolysis_aux(n, plant='electrolysis')

    size_suffix = get_electrolysis_size_suffix()

    for t, add_fn in [
        ("AEC", add_AEC_cap_exp),
        ("PEMEC", add_PEMEC_cap_exp),
        ("SOEC", add_SOEC_cap_exp),
    ]:
        if t in cap_to_add or t in exp_to_add:
            ensure_carrier(n, t)
            n, product_bus = add_targets(n, plant=t, inputs_dict=inputs_dict, tech_costs=tech_costs,
                                         n_options=n_options, targets_dict=targets_dict)

        tech_name = f"{t}{size_suffix}"  # tech_costs lookup name, e.g. "AEC large"

        if t in cap_to_add:
            cap = n_config.at[t, 'initial capacity']
            _cf = n_config.at[t, 'cost factor']
            cost = tech_costs.at[tech_name, 'fixed'] * _cf
            _exi_cc = _exi_capital_cost(tech_name, t, tech_costs,
                                         pre_annualized_cc=cost / max(_cf, 1e-9))
            n = add_fn(n, product_bus, 'EXI_', _exi_cc, cap, False, carrier=t, tech_name=tech_name)

        if t in exp_to_add:
            cost = tech_costs.at[tech_name, 'fixed'] * n_config.at[t, 'cost factor']
            n = add_fn(n, product_bus, '', cost, 0, True, carrier=t, tech_name=tech_name)

    new_components = log_new_components(n, n0_dict)
    return n, new_components

def add_meoh(n, n_flags, inputs_dict, tech_costs):
    """
    Add methanol synthesis system and required auxiliary units.
    Methanol system can include its own electrolyzer but requires CO2 source
    (from biogas/symbiosis network) for operation.
    """

    # sanity check
    if not n_flags.get("meoh", False):
        empty = {k: [] for k in ["links", "generators", "loads", "stores", "buses", "storage_units"]}
        return n, empty

    n0_dict = get_network_status(n)

    # ----------------------------------------------------------------------
    # Methanol synthesis reactor
    # ----------------------------------------------------------------------
    def add_methanolisation_cap_exp(n, prefix, capital_cost, capacity, expansion, carrier, meoh_buses):
        # update methanation_buses
        # NOTE: 'product bus' is intentionally NOT copied from 'meoh' here —
        # add_targets() sets it correctly per-tech before this function runs (price/demand mode needs the intermediate bus).
        meoh_buses.at['H2 in bus', 'methanolisation'] = 'H2 to methanolisation'
        meoh_buses.at['CO2 in bus', 'methanolisation'] = 'CO2 to methanolisation'
        meoh_buses.at['local EL bus', 'methanolisation'] = meoh_buses.at['local EL bus', 'meoh']
        meoh_buses.at['CO2 storage bus', 'methanolisation'] = meoh_buses.at['CO2 storage bus', 'meoh']
        meoh_buses.at['H2 storage bus', 'methanolisation'] = meoh_buses.at['H2 storage bus', 'meoh']

        # create wrapping buses if required
        s_bus = meoh_buses.loc[:, 'methanolisation'].iloc[1:]
        mask = s_bus.notna() & s_bus.astype(str).str.strip().ne("")

        bus_dict = {
            "bus_list": s_bus.loc[mask].tolist(),
            "carrier_list": meoh_buses.loc[:, "carrier"].iloc[1:].loc[mask].tolist(),
            "unit_list": meoh_buses.loc[:, "unit"].iloc[1:].loc[mask].tolist(),
        }

        n = add_requirements_buses(n, bus_dict, symbiosis_n)

        # add Heat buses
        # Heat MT is bidirectional (0), as for the split, so both draw the reboiler steam
        # through the same lossless link and the split collapses to this unit exactly.
        meth_heat_directions = {'Heat MT': 0,
                                'Heat DH': 1,  # for compressor
                                'Heat LT': 1}  # condenser and compressor

        n, new_heat_buses = add_local_heat_connections(n, meth_heat_directions, 'methanolisation', n_flags,
                                                       tech_costs, n_config)

        # update methanation_buses (could be different among plants)
        meoh_buses.loc['Heat MT', 'meoh'] = new_heat_buses[0]
        meoh_buses.loc['Heat DH', 'meoh'] = new_heat_buses[1]
        meoh_buses.loc['Heat LT', 'meoh'] = new_heat_buses[2]
        meoh_buses.loc['Heat MT', 'methanolisation'] = new_heat_buses[0]
        meoh_buses.loc['Heat DH', 'methanolisation'] = new_heat_buses[1]
        meoh_buses.loc['Heat LT', 'methanolisation'] = new_heat_buses[2]
        # ----------------------------------------------------------------------
        # Add Methanolisation plant
        # ----------------------------------------------------------------------
        name = f"{prefix}methanolisation"
        n.add(
            "Link",
            name=name,
            carrier = carrier,
            bus0=meoh_buses.at['H2 in bus', 'methanolisation'],
            bus1=meoh_buses.at['product bus', 'methanolisation'],
            bus2=meoh_buses.at['CO2 in bus', 'methanolisation'],
            bus3=meoh_buses.at['local EL bus', 'methanolisation'],
            bus4=meoh_buses.at['Heat MT', 'methanolisation'],
            bus5=meoh_buses.at['Heat LT', 'methanolisation'],  # condenser at 53 C, as the split
            efficiency=  1 / tech_costs.at["methanolisation", "hydrogen-input"],
            efficiency2= - tech_costs.at["methanolisation", "carbondioxide-input"] / tech_costs.at["methanolisation", "hydrogen-input"],
            # DEA sheet 98 reports this EXCLUDING compression of the H2 and CO2 feeds,
            # which GreenBubble models as separate components. Replaces a hardcoded
            # 0.1x factor on the DECHEMA electricity-input (0.271), which was a fudge
            # approximating the same thing.
            efficiency3= - tech_costs.at["methanolisation", "electricity-input-no-compression"] / tech_costs.at["methanolisation", "hydrogen-input"],
            efficiency4= - tech_costs.at["methanolisation", "heat-input"]/tech_costs.at["methanolisation", "hydrogen-input"],
            efficiency5= tech_costs.at["methanolisation", "heat-output"]/tech_costs.at["methanolisation", "hydrogen-input"],
            p_nom_extendable=expansion,
            p_nom=capacity,
            lifetime = tech_costs.at["methanolisation", "lifetime"],
            p_nom_max=n_config.at["methanolisation", "max capacity"],
            capital_cost=capital_cost,
            **_unit_commitment(n_config, "methanolisation"),
            ramp_limit_up=n_config.at['methanolisation', 'ramp limit up'],
            ramp_limit_down=n_config.at['methanolisation', 'ramp limit down'],
            )


        # Call compressor for CO2 w/ storage
        methanolisation_compCO2 = {'plant' : 'methanolisation',
                   'local EL bus': meoh_buses.at['local EL bus', 'methanolisation'],
                   'Heat DH bus' :meoh_buses.at['Heat DH', 'methanolisation'],
                   'Heat LT bus' :meoh_buses.at['Heat LT', 'methanolisation'],
                   'IN bus' : meoh_buses.at['CO2 in bus', 'meoh'],
                   'OUT bus' : meoh_buses.at['CO2 in bus', 'methanolisation'],
                   'ST bus' : meoh_buses.at['CO2 storage bus', 'methanolisation'],
                   'compressor capacity' :   capacity * tech_costs.at["methanolisation", "carbondioxide-input"] / tech_costs.at["methanolisation", "hydrogen-input"],
                   'storage capacity' : 0,
                   'compressor expansion' :   expansion,
                   'storage expansion' : expansion,
        }
        n = add_compressor_and_storage(n, n_flags, tech_costs, n_config, methanolisation_compCO2)

        # Call storage for H2
        methanolisation_compH2 = {'plant' : 'methanolisation',
                   'local EL bus': meoh_buses.at['local EL bus', 'methanolisation'],
                   'Heat DH bus' :meoh_buses.at['Heat DH', 'methanolisation'],
                   'Heat LT bus' :meoh_buses.at['Heat LT', 'methanolisation'],
                   'IN bus' : meoh_buses.at['H2 in bus', 'meoh'],
                   'OUT bus' : meoh_buses.at['H2 in bus', 'methanolisation'],
                   'ST bus' : meoh_buses.at['H2 storage bus', 'methanolisation'],
                   'compressor capacity' :  capacity,
                   'storage capacity' : 0,
                   'compressor expansion' :  expansion,
                   'storage expansion' : expansion,
        }

        n = add_compressor_and_storage(n, n_flags, tech_costs, n_config, methanolisation_compH2)

        # ----------------------------------------------------------------------
        # Add local boilers (El, and NG) if central heat not available
        # ----------------------------------------------------------------------
        if not n_flags.get("central_heat", False):
            add_local_boilers(
                n=n,
                local_EL_bus=meoh_buses.at['local EL bus', 'methanolisation'],
                local_heat_bus=meoh_buses.at['Heat MT', 'methanolisation'],
                name=name,
                heat_efficiency_plant="efficiency4",
                tech_costs=tech_costs,
                inputs_dict=inputs_dict,
                capacity=capacity,
                expansion=expansion,
                carrier = carrier,
                capital_cost=capital_cost,
                n_config=n_config,
                n_options = n_options
                )

        return n, meoh_buses

    # ----------------------------------------------------------------------
    # Add plant depending on tech status
    # ----------------------------------------------------------------------

    def add_methanol_synthesis_cap_exp(n, prefix, capital_cost, capacity, expansion, carrier, meoh_buses):
        """H2 + CO2 -> crude methanol (methanol/water mixture), releasing reactor heat at MT.

        Basis: bus0 = H2, as for 'methanolisation', so capacity is in MW_H2 and the
        coefficients are divided by hydrogen-input. Unlike the aggregate unit this link
        is a heat SOURCE: the reactor duty that DEA nets out internally is made explicit
        on the Heat MT bus, where the distillation reboiler can bid for it.

        The feeds enter at the synthesis loop pressure through the same H2 and CO2
        compressors (and HP stores) as 'methanolisation', since the DEA basis excludes
        feed compression for both.
        """
        meoh_buses.at['H2 in bus', 'methanol synthesis'] = 'H2 to methanolisation'
        meoh_buses.at['CO2 in bus', 'methanol synthesis'] = 'CO2 to methanolisation'
        meoh_buses.at['CO2 storage bus', 'methanol synthesis'] = meoh_buses.at['CO2 storage bus', 'meoh']
        meoh_buses.at['H2 storage bus', 'methanol synthesis'] = meoh_buses.at['H2 storage bus', 'meoh']
        _rows = ['H2 in bus', 'CO2 in bus', 'CO2 storage bus', 'H2 storage bus']
        _sb = meoh_buses.loc[_rows, 'methanol synthesis']
        _m = _sb.notna() & _sb.astype(str).str.strip().ne("")
        n = add_requirements_buses(n, {
            "bus_list":     _sb.loc[_m].tolist(),
            "carrier_list": meoh_buses.loc[_rows, "carrier"].loc[_m].tolist(),
            "unit_list":    meoh_buses.loc[_rows, "unit"].loc[_m].tolist(),
        }, symbiosis_n)

        name = f"{prefix}methanol synthesis"
        n.add(
            "Link",
            name=name,
            carrier=carrier,
            bus0=meoh_buses.at['H2 in bus', 'methanol synthesis'],
            bus1=meoh_buses.at['crude MeOH bus', 'methanol synthesis'],
            bus2=meoh_buses.at['CO2 in bus', 'methanol synthesis'],
            bus3=meoh_buses.at['local EL bus', 'methanol synthesis'],
            bus4=meoh_buses.at['Heat MT', 'methanol synthesis'],
            efficiency=  1 / tech_costs.at["methanol synthesis", "hydrogen-input"],
            efficiency2= - tech_costs.at["methanol synthesis", "carbondioxide-input"] / tech_costs.at["methanol synthesis", "hydrogen-input"],
            efficiency3= - tech_costs.at["methanol synthesis", "electricity-input"] / tech_costs.at["methanol synthesis", "hydrogen-input"], # DEA basis, no compression (see technology_inputs)
            efficiency4= tech_costs.at["methanol synthesis", "heat-output"] / tech_costs.at["methanol synthesis", "hydrogen-input"], # reactor heat, PRODUCED
            p_nom_extendable=expansion,
            p_nom=capacity,
            lifetime=tech_costs.at["methanol synthesis", "lifetime"],
            p_nom_max=n_config.at["methanol synthesis", "max capacity"],
            capital_cost=capital_cost,
            **_unit_commitment(n_config, "methanol synthesis"),
            ramp_limit_up=n_config.at['methanol synthesis', 'ramp limit up'],
            ramp_limit_down=n_config.at['methanol synthesis', 'ramp limit down'],
            )

        # feed compressors and HP stores, as for 'methanolisation'
        for fluid, ratio in (("CO2", tech_costs.at["methanol synthesis", "carbondioxide-input"]
                                     / tech_costs.at["methanol synthesis", "hydrogen-input"]),
                             ("H2", 1.0)):
            n = add_compressor_and_storage(n, n_flags, tech_costs, n_config, {
                'plant': 'methanol synthesis',
                'local EL bus': meoh_buses.at['local EL bus', 'methanol synthesis'],
                'Heat DH bus': meoh_buses.at['Heat DH', 'methanol synthesis'],
                'Heat LT bus': meoh_buses.at['Heat LT', 'methanol synthesis'],
                'IN bus': meoh_buses.at[f'{fluid} in bus', 'meoh'],
                'OUT bus': meoh_buses.at[f'{fluid} in bus', 'methanol synthesis'],
                'ST bus': meoh_buses.at[f'{fluid} storage bus', 'methanol synthesis'],
                'compressor capacity': capacity * ratio,
                'storage capacity': 0,
                'compressor expansion': expansion,
                'storage expansion': expansion,
            })
        return n, meoh_buses

    def add_methanol_distillation_cap_exp(n, prefix, capital_cost, capacity, expansion, carrier, meoh_buses):
        """Crude methanol -> AA-grade methanol, consuming reboiler heat at MT and rejecting condenser heat to LT.

        Basis: bus0 = crude MeOH, so capacity is in MW_MeOH contained. No methanol is
        lost (the step sets purity, not yield); the separated water is not wired to a bus.
        """
        name = f"{prefix}methanol distillation"
        n.add(
            "Link",
            name=name,
            carrier=carrier,
            bus0=meoh_buses.at['crude MeOH bus', 'methanol distillation'],
            bus1=meoh_buses.at['product bus', 'methanol distillation'],
            bus2=meoh_buses.at['Heat MT', 'methanol distillation'],
            bus3=meoh_buses.at['local EL bus', 'methanol distillation'],
            bus4=meoh_buses.at['Heat LT', 'methanol distillation'],
            efficiency=  1.0,                                                            # purity step, no MeOH lost
            # Gross reboiler duty is DERIVED, never transcribed: Q_reb = net steam + Q_rxn.
            # This makes (Q_reb - Q_rxn) == methanolisation heat-input an invariant of the
            # code, so the split cannot silently drift from the aggregate it decomposes.
            efficiency2= - (tech_costs.at["methanolisation", "heat-input"]
                            + tech_costs.at["methanol synthesis", "heat-output"]),         # reboiler, CONSUMED
            efficiency3= - tech_costs.at["methanol distillation", "electricity-input"], # DEA basis, no compression (see technology_inputs)
            efficiency4= tech_costs.at["methanol distillation", "heat-output"],           # condenser -> LT (53 C, [OLI] Section E)
            p_nom_extendable=expansion,
            p_nom=capacity,
            lifetime=tech_costs.at["methanol distillation", "lifetime"],
            p_nom_max=n_config.at["methanol distillation", "max capacity"],
            capital_cost=capital_cost,
            **_unit_commitment(n_config, "methanol distillation"),
            ramp_limit_up=n_config.at['methanol distillation', 'ramp limit up'],
            ramp_limit_down=n_config.at['methanol distillation', 'ramp limit down'],
            )
        return n, meoh_buses

    def add_methanol_from_biogas_cap_exp(n, prefix, capital_cost, capacity, expansion, carrier, meoh_buses):
        """Biogas + H2 -> methanol via tri-reforming, an ALTERNATIVE to 'methanolisation'.

        DEA v15 sheet 97 "Methanol from biogas and hydrogen": biogas is reformed in an
        autothermal reformer (oxygen oxidises CH4 and CO to supply the reforming heat),
        then the syngas is hydrogenated to methanol. Carbon comes from the biogas itself
        rather than from separated CO2, so this route needs 2.6x LESS hydrogen per MWh of
        methanol than 'methanolisation' -- but it consumes biomethane that could be sold.
        Which wins is exactly what the optimiser is being asked.

        Basis: bus0 = H2, and technology-data already stores this technology per MWh_H2,
        so no division by hydrogen-input is needed here (unlike 'methanolisation').

        OXYGEN IS NOT WIRED. The ATR needs 0.1729 t_O2/MWh_H2 while the electrolysis that
        supplies the hydrogen co-produces 0.2381 t (7.936 kg O2 per kg H2) -- 138% coverage,
        so oxygen never binds on a site with its own electrolyser and is treated as free.
        Water output is likewise not wired, as for 'methanolisation'.

        NO H2 COMPRESSOR, AND THAT IS DELIBERATE -- do not "fix" it by adding one.
        This link draws H2 straight from 'H2 distribution', whereas 'methanolisation' draws
        from its own compressed 'H2 to methanolisation' bus. The two are booked differently
        because their DEA battery limits differ:
          - sheet 98 (methanolisation) EXCLUDES feed compression, which is why
            'electricity-input-no-compression' exists and why GreenBubble gives that plant
            its own H2 and CO2 compressor components;
          - sheet 97 (this route) INCLUDES "Compressors prior to reformer and methanol
            reactor" in the CAPEX, and its 0.34 MWh/t electricity is the plant's own
            consumption excluding only electrolysis (note D).
        Adding a GreenBubble compressor here would double-count both the capital and the
        electricity. Both routes do pay for compression; only the accounting differs.
        """
        name = f"{prefix}methanol from biogas"
        n.add(
            "Link",
            name=name,
            carrier=carrier,
            bus0=meoh_buses.at['H2 in bus', 'methanol from biogas'],
            bus1=meoh_buses.at['product bus', 'methanol from biogas'],
            bus2=meoh_buses.at['biogas in bus', 'methanol from biogas'],
            bus3=meoh_buses.at['local EL bus', 'methanol from biogas'],
            bus4=meoh_buses.at['Heat MT', 'methanol from biogas'],
            efficiency=  tech_costs.at["methanol from biogas", "methanol-output"],
            efficiency2=-tech_costs.at["methanol from biogas", "biogas-input"],
            efficiency3=-tech_costs.at["methanol from biogas", "electricity-input"],
            efficiency4=-tech_costs.at["methanol from biogas", "heat-input"],
            p_nom_extendable=expansion,
            p_nom=capacity,
            lifetime=tech_costs.at["methanol from biogas", "lifetime"],
            p_nom_max=n_config.at["methanol from biogas", "max capacity"],
            capital_cost=capital_cost,
            marginal_cost=tech_costs.at["methanol from biogas", "VOM"],
            **_unit_commitment(n_config, "methanol from biogas"),
            ramp_limit_up=n_config.at['methanol from biogas', 'ramp limit up'],
            ramp_limit_down=n_config.at['methanol from biogas', 'ramp limit down'],
            )
        return n, meoh_buses

    def add_crude_meoh_storage_cap_exp(n, prefix, capital_cost, capacity, expansion, carrier, meoh_buses):
        """Intermediate crude-methanol tank: the buffer that lets synthesis and distillation run apart."""
        n.add('Store',
              name=prefix + 'crude MeOH store',
              bus=meoh_buses.at['crude MeOH bus', 'methanol synthesis'],
              carrier=carrier,
              e_nom_extendable=expansion,
              e_nom=capacity,
              e_nom_max=n_config.at['crude MeOH storage', 'max capacity'],
              e_cyclic=True,
              capital_cost=capital_cost,
              )
        return n, meoh_buses

    # check what technologies to add
    # 'meoh split' replaces the single methanolisation link with synthesis + distillation.
    # 'methanol from biogas' is a separate route and competes with either of them.
    meoh_split = bool(n_options.at['meoh split', 'enable']) if 'meoh split' in n_options.index else False
    techs = (["methanol synthesis", "methanol distillation"] if meoh_split
             else ["methanolisation"]) + ["methanol from biogas"]
    cap_to_add, exp_to_add = tech_to_add(techs, n0_dict)

    if cap_to_add or exp_to_add:
        # initialize methanation_buses with existing bus: wrabbing buses for all techs
        idx = ['local EL bus','CO2 in bus', 'H2 in bus', 'biogas in bus', 'product bus']
        carriers= ['El',"CO2", "H2", "gas", "Methanol"]
        units = ['MW', "t/h", "MW", "MW", "MW"]
        # product bus left blank here — set per-tech by add_targets() below.
        # 'Methanol' was previously used as a placeholder, creating an orphan bus
        # because the actual link connects to 'Methanol collection' (set by add_targets).
        buses_meoh = ['El_meoh', 'CO2 distribution', 'H2 distribution', 'biogas', '',]
        meoh_buses = pd.DataFrame(index =idx, columns=['meoh'] + techs, data = ''  )
        meoh_buses.loc[:,'meoh'] = buses_meoh
        meoh_buses.loc[:,'carrier'] = carriers
        meoh_buses.loc[:,'unit'] = units

        # add H2 and CO2 storage bus for all methanation techs if allowed
        if n_config.at['H2 HP storage', 'expansion']:
            meoh_buses.at['H2 storage bus', 'meoh'] = 'meoh H2 HP storage'
            meoh_buses.at['H2 storage bus', 'carrier'] = 'H2'
            meoh_buses.at['H2 storage bus', 'unit'] = 'MW'
        else:
            meoh_buses.at['H2 storage bus', 'meoh'] = ''
            meoh_buses.at['H2 storage bus', 'carrier'] = ''
            meoh_buses.at['H2 storage bus', 'unit'] = ''
        if n_config.at['CO2 HP storage', 'expansion']:
            meoh_buses.at['CO2 storage bus', 'meoh'] = 'meoh CO2 HP storage'
            meoh_buses.at['CO2 storage bus', 'carrier'] = 'CO2'
            meoh_buses.at['CO2 storage bus', 'unit'] = 't/h'
        else:
            meoh_buses.at['CO2 storage bus', 'meoh'] = ''
            meoh_buses.at['CO2 storage bus', 'carrier'] = ''
            meoh_buses.at['CO2 storage bus', 'unit'] = ''

        # intermediate crude-methanol bus, only when the split is active and built
        if meoh_split and {"methanol synthesis", "methanol distillation"} & set(cap_to_add + exp_to_add):
            meoh_buses.at['crude MeOH bus', 'meoh'] = 'crude MeOH'
            meoh_buses.at['crude MeOH bus', 'carrier'] = 'crude MeOH'
            meoh_buses.at['crude MeOH bus', 'unit'] = 'MW'
            ensure_carrier(n, 'crude MeOH')

        n, meoh_buses = set_plant_connection(n, buses = meoh_buses , tech ='meoh', inputs_dict =inputs_dict, n_flags =n_flags, tech_costs=tech_costs)

    else:
        empty = {k: [] for k in ['links', 'generators', 'loads', 'stores', 'buses']}
        return n, empty


    # ----------------------------------------------------------------------
    # Add technologies
    # ----------------------------------------------------------------------
    if not meoh_split:
        t = 'methanolisation'
        n.add('Carrier', t)
        n, product_bus = add_targets(n, plant=t, inputs_dict=inputs_dict, tech_costs=tech_costs,
                                     n_options=n_options, targets_dict=targets_dict)
        meoh_buses.at['product bus', t] = product_bus

        if t in cap_to_add:
            cap = n_config.at[t, "initial capacity"]
            _exi_cc = _exi_capital_cost("methanolisation", t, tech_costs) / tech_costs.at["methanolisation", "hydrogen-input"]
            n, meoh_buses = add_methanolisation_cap_exp(n, "EXI_", _exi_cc, cap, False, carrier= t, meoh_buses= meoh_buses)

        if t in exp_to_add:
            cost = tech_costs.at["methanolisation", "fixed"] / tech_costs.at["methanolisation", "hydrogen-input"] * n_config.at["methanolisation", "cost factor"]
            n, meoh_buses = add_methanolisation_cap_exp(n, "", cost, 0, True, carrier= t, meoh_buses = meoh_buses)

    elif {"methanol synthesis", "methanol distillation"} & set(cap_to_add + exp_to_add):
        # Heat buses, shared by both halves. Heat MT is bidirectional (0), as for the
        # monolithic unit: with the split the plant both supplies MT (reactor) and
        # draws it (reboiler), and the net may go either way hour to hour.
        _meoh_heat_directions = {'Heat MT': 0,
                                 'Heat DH': 1,
                                 'Heat LT': 1}
        n, _meoh_heat_buses = add_local_heat_connections(n, _meoh_heat_directions, 'methanolisation',
                                                         n_flags, tech_costs, n_config)
        for _col in ['meoh', 'methanol synthesis', 'methanol distillation']:
            meoh_buses.loc['Heat MT', _col] = _meoh_heat_buses[0]
            meoh_buses.loc['Heat DH', _col] = _meoh_heat_buses[1]
            meoh_buses.loc['Heat LT', _col] = _meoh_heat_buses[2]

        # ---- synthesis: H2 + CO2 -> crude MeOH (+ reactor heat to MT) ----
        t = 'methanol synthesis'
        n.add('Carrier', t)
        for _row in ['local EL bus', 'crude MeOH bus']:          # H2 and CO2 feeds: see add_methanol_synthesis_cap_exp
            meoh_buses.at[_row, t] = meoh_buses.at[_row, 'meoh']

        # ---- distillation: crude MeOH -> product (the sellable methanol) ----
        d = 'methanol distillation'
        n.add('Carrier', d)
        meoh_buses.at['crude MeOH bus', d] = meoh_buses.at['crude MeOH bus', 'meoh']
        meoh_buses.at['local EL bus', d] = meoh_buses.at['local EL bus', 'meoh']
        n, product_bus = add_targets(n, plant='methanolisation', inputs_dict=inputs_dict, tech_costs=tech_costs,
                                     n_options=n_options, targets_dict=targets_dict)
        meoh_buses.at['product bus', d] = product_bus

        if t in cap_to_add:
            cap = n_config.at[t, "initial capacity"]
            _exi_cc = _exi_capital_cost("methanol synthesis", t, tech_costs) / tech_costs.at["methanol synthesis", "hydrogen-input"]
            n, meoh_buses = add_methanol_synthesis_cap_exp(n, "EXI_", _exi_cc, cap, False, carrier=t, meoh_buses=meoh_buses)
        if t in exp_to_add:
            cost = tech_costs.at["methanol synthesis", "fixed"] / tech_costs.at["methanol synthesis", "hydrogen-input"] * n_config.at[t, "cost factor"]
            n, meoh_buses = add_methanol_synthesis_cap_exp(n, "", cost, 0, True, carrier=t, meoh_buses=meoh_buses)

        if d in cap_to_add:
            cap = n_config.at[d, "initial capacity"]
            _exi_cc = _exi_capital_cost("methanol distillation", d, tech_costs)
            n, meoh_buses = add_methanol_distillation_cap_exp(n, "EXI_", _exi_cc, cap, False, carrier=d, meoh_buses=meoh_buses)
        if d in exp_to_add:
            cost = tech_costs.at["methanol distillation", "fixed"] * n_config.at[d, "cost factor"]
            n, meoh_buses = add_methanol_distillation_cap_exp(n, "", cost, 0, True, carrier=d, meoh_buses=meoh_buses)

        # ---- intermediate crude-methanol tank ----
        st = 'crude MeOH storage'
        if n_config.at[st, 'expansion'] or n_config.at[st, 'initial capacity'] > 0:
            n.add('Carrier', 'crude MeOH')
            n, meoh_buses = add_crude_meoh_storage_cap_exp(
                n, "", tech_costs.at['methanol storage', 'fixed'] if 'methanol storage' in tech_costs.index else 0.0,
                n_config.at[st, 'initial capacity'], bool(n_config.at[st, 'expansion']),
                carrier='crude MeOH', meoh_buses=meoh_buses)

    # ---- ALTERNATIVE ROUTE: biogas + H2 -> methanol (tri-reforming), with or without the split ----
    b = 'methanol from biogas'
    if b in cap_to_add or b in exp_to_add:
        n.add('Carrier', b)
        for _row in ['H2 in bus', 'biogas in bus', 'local EL bus']:
            meoh_buses.at[_row, b] = meoh_buses.at[_row, 'meoh']
        # Heat MT is consumed (net steam for syngas preheat and the reboiler, DEA note E;
        # the sheet reports zero district-heat output). DH and LT are produced -- they are
        # the H2 storage compressor's aftercooling, not the process's.
        n, _b_heat = add_local_heat_connections(n, {'Heat MT': -1, 'Heat DH': 1, 'Heat LT': 1},
                                                'methanol from biogas',
                                                n_flags, tech_costs, n_config)
        meoh_buses.at['Heat MT', b] = _b_heat[0]
        meoh_buses.at['Heat DH', b] = _b_heat[1]
        meoh_buses.at['Heat LT', b] = _b_heat[2]
        # same product bus as methanolisation: add_targets keys on the plant name
        n, _b_product = add_targets(n, plant='methanolisation', inputs_dict=inputs_dict,
                                    tech_costs=tech_costs, n_options=n_options,
                                    targets_dict=targets_dict)
        meoh_buses.at['product bus', b] = _b_product

        if b in cap_to_add:
            # technology-data stores this technology per MWh_H2 already, and bus0 is H2,
            # so there is no division by hydrogen-input as there is for methanolisation.
            _exi_cc = _exi_capital_cost("methanol from biogas", b, tech_costs)
            n, meoh_buses = add_methanol_from_biogas_cap_exp(
                n, "EXI_", _exi_cc, n_config.at[b, "initial capacity"], False,
                carrier=b, meoh_buses=meoh_buses)
        if b in exp_to_add:
            cost = tech_costs.at["methanol from biogas", "fixed"] * n_config.at[b, "cost factor"]
            n, meoh_buses = add_methanol_from_biogas_cap_exp(
                n, "", cost, 0, True, carrier=b, meoh_buses=meoh_buses)

        # ---- H2 buffer, on the 30 bar side ----
        # DEA's battery limits include the plant's own feed compressors but NOT storage,
        # so a buffer here is additional rather than double-counted. IN and OUT are the
        # same 30 bar bus: the store compresses 30 -> 150 to fill and throttles back on
        # return, which add_compressor_and_storage handles from the bus states. Without
        # this the route could not time-shift hydrogen at all, while 'methanolisation'
        # can through its own store -- an asymmetry that penalised this route.
        # The 1.35 multiplier stands in for the OXYGEN store and its compressor; see the
        # note in add_compressor_and_storage.
        if n_config.at['H2 HP storage', 'expansion']:
            # The storage bus must EXIST before add_compressor_and_storage is called --
            # it checks for it but does not create it. The name must end in
            # "H2 HP storage" so p_config's bus_suffix rule gives it the 150 bar state.
            meoh_buses.at['H2 storage bus', b] = 'mfb H2 HP storage'
            _st = meoh_buses.loc[:, b]
            _m = _st.notna() & _st.astype(str).str.strip().ne("")
            n = add_requirements_buses(n, {
                "bus_list":     _st.loc[_m].tolist(),
                "carrier_list": meoh_buses.loc[:, "carrier"].loc[_m].tolist(),
                "unit_list":    meoh_buses.loc[:, "unit"].loc[_m].tolist(),
            }, symbiosis_n)
            n = add_compressor_and_storage(n, n_flags, tech_costs, n_config, {
                'plant': 'methanol from biogas',
                'local EL bus': meoh_buses.at['local EL bus', b],
                'Heat DH bus': meoh_buses.at['Heat DH', b],
                'Heat LT bus': meoh_buses.at['Heat LT', b],
                'IN bus':  meoh_buses.at['H2 in bus', b],
                'OUT bus': meoh_buses.at['H2 in bus', b],
                'ST bus':  'mfb H2 HP storage',
                'compressor capacity': 0,
                'storage capacity': 0,
                'compressor expansion': True,
                'storage expansion': True,
                'cost multiplier': 1.35,
            })

    new_components = log_new_components(n, n0_dict)

    return n, new_components


def add_methanation(n, n_flags, inputs_dict, tech_costs):
    """
    Add methanation facilities (biological and catalytic) to the network.
    Methanation can use biogas or CO2 as carbon source and requires H2.
    """

    n0_dict = get_network_status(n)

    if not n_flags.get("methanation", False):
        empty = {k: [] for k in ["links", "generators", "loads", "stores", "buses", "storage_units"]}
        return n, empty

    # ----------------------------------------------------------------------
    # BIOLOGICAL METHANATION (biogas)
    # ----------------------------------------------------------------------
    def add_biomethanation_cap_exp(n, prefix, capital_cost, capacity, expansion, carrier, methanation_buses):

        # update methanation_buses
        # NOTE: 'product bus' is intentionally NOT copied from 'methanation' here —
        # add_targets() sets it correctly per-tech before this function runs (price mode needs the intermediate bus).
        methanation_buses.at['H2 in bus', 'biomethanation'] = methanation_buses.at['H2 in bus', 'methanation']
        methanation_buses.at['biogas in bus', 'biomethanation'] = methanation_buses.at['biogas in bus', 'methanation']
        methanation_buses.at['local EL bus', 'biomethanation'] = methanation_buses.at['local EL bus', 'methanation']
        methanation_buses.at['H2 storage bus', 'biomethanation'] = methanation_buses.at['H2 storage bus', 'methanation']

        # check that the buses are actually existing
        n, methanation_buses = set_plant_connection(n, buses = methanation_buses , tech ='biomethanation', inputs_dict =inputs_dict, n_flags =n_flags, tech_costs=tech_costs)

        # bioCH4 collection infrastructure is created unconditionally by add_biogas()
        # (a hard dependency of methanation via network_dependencies), so only the
        # bus reference is needed here.
        methanation_buses.at['product bus 2', 'biomethanation'] = 'bioCH4 collection'

        # add Heat  bus
        meth_heat_directions = {'Heat DH': 1,  # for compressor
                                'Heat LT': 1}  # for compressor

        n, new_heat_buses = add_local_heat_connections(n, meth_heat_directions, 'methanation', n_flags,
                                                       tech_costs, n_config)
        # update methanation_buses
        methanation_buses.at['Heat DH', 'methanation'] = new_heat_buses[0]
        methanation_buses.at['Heat DH', 'biomethanation'] = new_heat_buses[0]
        methanation_buses.at['Heat LT', 'methanation'] = new_heat_buses[1]
        methanation_buses.at['Heat LT', 'biomethanation'] = new_heat_buses[1]

        name = f"{prefix}biomethanation"
        # bus order matches biomethanation CO2 / pypsa-eur convention: H2, carbon
        # source (consumed), product (produced), electricity (consumed).
        n.add(
            "Link",
            name,
            carrier = carrier,
            bus0=methanation_buses.at['H2 in bus', 'biomethanation'],
            bus1=methanation_buses.at['biogas in bus', 'biomethanation'],
            bus2=methanation_buses.at['product bus', 'biomethanation'], #eCH4
            bus4=methanation_buses.at['product bus 2', 'biomethanation'], #bioCH4
            bus3=methanation_buses.at['local EL bus', 'biomethanation'],
            efficiency=-tech_costs.at["biomethanation", "biogas-input"],
            efficiency2=tech_costs.at["biomethanation", "methane-output"] - tech_costs.at["biomethanation", "biogas-input"], #eCH4
            efficiency4=tech_costs.at["biomethanation", "biogas-input"], #bioCH4
            efficiency3=-tech_costs.at["biomethanation", "electricity-input"],
            p_nom=capacity,
            lifetime=tech_costs.at["biomethanation", "lifetime"],
            p_nom_extendable=expansion,
            p_nom_max=n_config.at["biomethanation", "max capacity"],
            capital_cost=capital_cost,
            marginal_cost=tech_costs.at["biomethanation", "VOM"],
            ramp_limit_up=n_config.at['biomethanation', 'ramp limit up'],
            ramp_limit_down=n_config.at['biomethanation', 'ramp limit down'],
            )


        # Call storage for H2
        bio_meth_comp_H2 = {'plant' : 'methanation', # ----> '' for centralized compressor
                   'local EL bus': methanation_buses.at['local EL bus', 'biomethanation'],
                   'Heat DH bus' :methanation_buses.at['Heat DH', 'biomethanation'],
                   'Heat LT bus' :methanation_buses.at['Heat LT', 'biomethanation'],
                   'IN bus' : methanation_buses.at['H2 in bus', 'methanation'],
                   'OUT bus' : methanation_buses.at['H2 in bus', 'methanation'],
                   'ST bus' : methanation_buses.at['H2 storage bus', 'methanation'],
                   'compressor capacity' : 0,
                   'storage capacity' : 0,
                   'compressor expansion' :  expansion,
                   'storage expansion' : expansion,
                            }

        n = add_compressor_and_storage(n, n_flags, tech_costs, n_config, bio_meth_comp_H2)


        return n, methanation_buses

    # ----------------------------------------------------------------------
    # BIOLOGICAL METHANATION (CO2)
    # ----------------------------------------------------------------------
    def add_biomethanation_CO2_cap_exp(n, prefix, capital_cost, capacity, expansion, carrier, methanation_buses):

        # update methanation_buses
        # NOTE: 'product bus' is intentionally NOT copied from 'methanation' here — see add_biomethanation_biogas_cap_exp.
        methanation_buses.at['H2 in bus', 'biomethanation CO2'] = methanation_buses.at['H2 in bus', 'methanation']
        methanation_buses.at['CO2 in bus', 'biomethanation CO2'] = methanation_buses.at['CO2 in bus', 'methanation']
        methanation_buses.at['local EL bus', 'biomethanation CO2'] = methanation_buses.at['local EL bus', 'methanation']
        methanation_buses.at['CO2 storage bus', 'biomethanation CO2'] = methanation_buses.at[
            'CO2 storage bus', 'methanation']
        methanation_buses.at['H2 storage bus', 'biomethanation CO2'] = methanation_buses.at[
            'H2 storage bus', 'methanation']

        # check that the buses are actually existing
        n, methanation_buses = set_plant_connection(n, buses=methanation_buses, tech='biomethanation CO2',
                                                    inputs_dict=inputs_dict, n_flags=n_flags, tech_costs=tech_costs)

        # add Heat  bus
        meth_heat_directions = {'Heat DH': 1,  # for compressor
                                'Heat LT': 1}  # for compressor

        n, new_heat_buses = add_local_heat_connections(n, meth_heat_directions, 'methanation', n_flags,
                                                       tech_costs, n_config)
        # update methanation_buses
        methanation_buses.at['Heat DH', 'methanation'] = new_heat_buses[0]
        methanation_buses.at['Heat DH', 'biomethanation CO2'] = new_heat_buses[0]
        methanation_buses.at['Heat LT', 'methanation'] = new_heat_buses[1]
        methanation_buses.at['Heat LT', 'biomethanation CO2'] = new_heat_buses[1]

        name = f"{prefix}biomethanation CO2"

        n.add(
            "Link",
            name,
            carrier=carrier,
            bus0=methanation_buses.at['H2 in bus', 'biomethanation CO2'],
            bus1=methanation_buses.at['CO2 in bus', 'biomethanation CO2'],
            bus2=methanation_buses.at['product bus', 'biomethanation CO2'],
            bus3=methanation_buses.at['local EL bus', 'biomethanation CO2'],
            efficiency=-tech_costs.at["biomethanation CO2", "CO2-input"],
            efficiency2=tech_costs.at["biomethanation CO2", "methane-output"],
            efficiency3=-tech_costs.at["biomethanation CO2", "electricity-input"],
            p_nom_extendable=expansion,
            p_nom=capacity,
            lifetime = tech_costs.at["biomethanation CO2", "lifetime"],
            p_nom_max=n_config.at["biomethanation CO2", "max capacity"],
            capital_cost=capital_cost,
            marginal_cost=tech_costs.at["biomethanation CO2", "VOM"],
            ramp_limit_up=n_config.at['biomethanation CO2', 'ramp limit up'],
            ramp_limit_down=n_config.at['biomethanation CO2', 'ramp limit down'],
        )

        # Call compressor for CO2 w/ storage
        bio_meth_compCO2 = {'plant': 'biomethanation CO2',  # ----> '' for centralized compressor
                            'local EL bus': methanation_buses.at['local EL bus', 'biomethanation CO2'],
                            'Heat DH bus': methanation_buses.at['Heat DH', 'biomethanation CO2'],
                            'Heat LT bus': methanation_buses.at['Heat LT', 'biomethanation CO2'],
                            'IN bus': methanation_buses.at['CO2 in bus', 'methanation'],
                            'OUT bus': methanation_buses.at['CO2 in bus', 'biomethanation CO2'],
                            'ST bus': methanation_buses.at['CO2 storage bus', 'methanation'],
                            'compressor capacity': capacity * tech_costs.at["biomethanation CO2", "CO2-input"],
                            'storage capacity': 0,
                            'compressor expansion': expansion,
                            'storage expansion': expansion,
                            }

        n = add_compressor_and_storage(n, n_flags, tech_costs, n_config, bio_meth_compCO2)

        # Call storage for H2
        bio_meth_comp_H2 = {'plant': 'methanation',  # ----> '' for centralized compressor
                            'local EL bus': methanation_buses.at['local EL bus', 'biomethanation CO2'],
                            'Heat DH bus': methanation_buses.at['Heat DH', 'biomethanation CO2'],
                            'Heat LT bus': methanation_buses.at['Heat LT', 'biomethanation CO2'],
                            'IN bus': methanation_buses.at['H2 in bus', 'methanation'],
                            'OUT bus': methanation_buses.at['H2 in bus', 'methanation'],
                            'ST bus': methanation_buses.at['H2 storage bus', 'methanation'],
                            'compressor capacity': 0,
                            'storage capacity': 0,
                            'compressor expansion': expansion,
                            'storage expansion': expansion,
                            }
        n = add_compressor_and_storage(n, n_flags, tech_costs, n_config, bio_meth_comp_H2)

        return n, methanation_buses
    # ----------------------------------------------------------------------
    # CATALYTIC METHANATION (biogas)
    # ----------------------------------------------------------------------
    def add_cat_methanation_biogas_cap_exp(n, prefix, capital_cost, capacity, expansion, carrier, methanation_buses):

        # update methanation_buses
        # NOTE: 'product bus' is intentionally NOT copied from 'methanation' here — see add_biomethanation_biogas_cap_exp.
        methanation_buses.at['H2 in bus', 'methanation biogas'] = methanation_buses.at['H2 in bus', 'methanation']
        methanation_buses.at['biogas in bus', 'methanation biogas'] = 'biogas to methanation'
        methanation_buses.at['local EL bus', 'methanation biogas'] = methanation_buses.at['local EL bus', 'methanation']
        methanation_buses.at['H2 storage bus', 'methanation biogas'] = methanation_buses.at['H2 storage bus', 'methanation']

        # check that the buses are actually existing
        n, methanation_buses = set_plant_connection(n, buses = methanation_buses , tech ='methanation biogas', inputs_dict =inputs_dict, n_flags =n_flags, tech_costs=tech_costs)

        # bioCH4 collection infrastructure is created unconditionally by add_biogas()
        # (a hard dependency of methanation via network_dependencies), so only the
        # bus reference is needed here.
        methanation_buses.at['product bus 2', 'methanation biogas'] = 'bioCH4 collection'

        # add Heat MT bus
        meth_heat_directions = {'Heat MT': 1,
                                'Heat DH': 1, # for compressor
                                'Heat LT': 1} # for compressor
        n, new_heat_buses = add_local_heat_connections(n, meth_heat_directions, 'methanation', n_flags,
                                                       tech_costs, n_config)
        # update methanation_buses
        methanation_buses.at['Heat MT', 'methanation']= new_heat_buses[0]
        methanation_buses.at['Heat MT', 'methanation biogas'] = new_heat_buses[0]
        methanation_buses.at['Heat DH', 'methanation']= new_heat_buses[1]
        methanation_buses.at['Heat DH', 'methanation biogas'] = new_heat_buses[1]
        methanation_buses.at['Heat LT', 'methanation']= new_heat_buses[2]
        methanation_buses.at['Heat LT', 'methanation biogas'] = new_heat_buses[2]

        # add plant
        name = f"{prefix}methanation biogas"

        n.add(
            "Link",
            name,
            carrier = carrier,
            bus0=methanation_buses.at['H2 in bus', 'methanation biogas'],
            bus1=methanation_buses.at['product bus', 'methanation biogas'],
            bus2=methanation_buses.at['biogas in bus', 'methanation biogas'],
            bus3=methanation_buses.at['local EL bus', 'methanation biogas'],
            bus4=methanation_buses.at['Heat MT', 'methanation biogas'],
            bus5=methanation_buses.at['product bus 2', 'methanation biogas'], #bioCH4
            efficiency= tech_costs.at["methanation biogas","methane-output"] - tech_costs.at["methanation biogas","biogas-input"], #eCH4
            efficiency2=-tech_costs.at["methanation biogas","biogas-input"],
            efficiency3=-tech_costs.at["methanation biogas","electricity-input"] ,
            efficiency4=tech_costs.at["methanation biogas","heat-output"],
            efficiency5=tech_costs.at["methanation biogas","biogas-input"], #bioCH4
            lifetime=tech_costs.at["methanation biogas", "lifetime"],
            p_nom=capacity,
            p_nom_extendable=expansion,
            p_nom_max=n_config.at["methanation biogas", "max capacity"],
            **_unit_commitment(n_config, "methanation biogas"),
            capital_cost=capital_cost,
            marginal_cost=tech_costs.at["methanation biogas","VOM"],
            ramp_limit_up=n_config.at['methanation biogas', 'ramp limit up'],
            ramp_limit_down=n_config.at['methanation biogas', 'ramp limit down']
            )

        # Call compressor for biogas
        cat_meth_comp_bg = {'plant' : 'methanation biogas', # ----> '' for centralized H2 compressor
                   'local EL bus': methanation_buses.at['local EL bus', 'methanation biogas'],
                   'Heat DH bus' :methanation_buses.at['Heat DH', 'methanation biogas'],
                   'Heat LT bus' :methanation_buses.at['Heat LT', 'methanation biogas'],
                   'IN bus' : methanation_buses.at['biogas in bus', 'methanation'],
                   'OUT bus' : methanation_buses.at['biogas in bus', 'methanation biogas'],
                   'storage bus' : '',
                   'compressor capacity' :   capacity * tech_costs.at["methanation biogas","biogas-input"] ,
                   'storage capacity' : 0,
                   'compressor expansion' :   expansion,
                   'storage expansion' : 0,
        }
        n = add_compressor_and_storage(n, n_flags, tech_costs, n_config, cat_meth_comp_bg)


        # Call storage for H2
        cat_meth_comp_H2 = {'plant' : 'methanation', # ----> '' for centralized compressor
                   'local EL bus': methanation_buses.at['local EL bus', 'methanation biogas'],
                   'Heat DH bus' :methanation_buses.at['Heat DH', 'methanation biogas'],
                   'Heat LT bus' :methanation_buses.at['Heat LT', 'methanation biogas'],
                   'IN bus' : methanation_buses.at['H2 in bus', 'methanation'],
                   'OUT bus' : methanation_buses.at['H2 in bus', 'methanation'],
                   'ST bus' : methanation_buses.at['H2 storage bus', 'methanation'],
                   'compressor capacity' :  0 ,
                   'storage capacity' : 0,
                   'compressor expansion' :  expansion,
                   'storage expansion' : expansion,
        }
        n = add_compressor_and_storage(n, n_flags, tech_costs, n_config, cat_meth_comp_H2)

        return n, methanation_buses

    # ----------------------------------------------------------------------
    # CATALYTIC METHANATION (CO2)
    # ----------------------------------------------------------------------
    def add_cat_methanation_CO2_cap_exp(n, prefix, capital_cost, capacity, expansion, carrier, methanation_buses):

        # update methanation_buses
        # costs are scaled form methantion biogas ( as small biogas dedicated plants, but efficiencies are taken form large scale methanation (Sabatier) reactors)
        # NOTE: 'product bus' is intentionally NOT copied from 'methanation' here — see add_biomethanation_biogas_cap_exp.
        methanation_buses.at['H2 in bus', 'methanation CO2'] = methanation_buses.at['H2 in bus', 'methanation']
        methanation_buses.at['CO2 in bus', 'methanation CO2'] = 'CO2 to methanation'
        methanation_buses.at['local EL bus', 'methanation CO2'] = methanation_buses.at['local EL bus', 'methanation']
        methanation_buses.at['CO2 storage bus', 'methanation CO2'] = methanation_buses.at['CO2 storage bus', 'methanation']
        methanation_buses.at['H2 storage bus', 'methanation CO2'] = methanation_buses.at['H2 storage bus', 'methanation']

        # check that the buses are actually existing
        n, methanation_buses = set_plant_connection(n, buses = methanation_buses , tech ='methanation CO2', inputs_dict =inputs_dict, n_flags =n_flags, tech_costs=tech_costs)

        # add Heat MT bus
        meth_heat_directions = {'Heat MT': 1,
                                'Heat DH': 1,  # for compressor
                                'Heat LT': 1}  # for compressor
        n, new_heat_buses = add_local_heat_connections(n, meth_heat_directions, 'methanation', n_flags,
                                                       tech_costs, n_config)

        # update methanation_buses (could be different among plants)
        methanation_buses.at['Heat MT', 'methanation'] = new_heat_buses[0]
        methanation_buses.at['Heat DH', 'methanation'] = new_heat_buses[1]
        methanation_buses.at['Heat LT', 'methanation'] = new_heat_buses[2]
        methanation_buses.at['Heat MT', 'methanation CO2'] = new_heat_buses[0]
        methanation_buses.at['Heat DH', 'methanation CO2'] = new_heat_buses[1]
        methanation_buses.at['Heat LT', 'methanation CO2'] = new_heat_buses[2]

        # adjust volume flows from biogas to pure CO2
        fl1 = 'CH4 normal'
        fl3 = 'H2 normal'

        lhv_biomethane = symbiosis_n.at[fl1, 'LHV']
        lhv_h2 = symbiosis_n.at[fl3, 'LHV']

        density_biomethane = CP.PropsSI("D", "T", symbiosis_n.at[fl1, 'T'] + 273, "P", symbiosis_n.at[fl1, 'P'] * 1e5,
                                        symbiosis_n.at[fl1, 'fluid'])
        density_h2 = CP.PropsSI("D", "T", symbiosis_n.at[fl3, 'T'] + 273, "P", symbiosis_n.at[fl3, 'P'] * 1e5,
                                symbiosis_n.at[fl3, 'fluid'])

        v_ch4_v_co2 = mixture_database['biogas']['Methane'] / mixture_database['biogas']['CarbonDioxide']
        v_h2 = 1 / lhv_h2 * 1e3 / density_h2 # Nm3_H2/Mwh_H2
        v_ch4 = (tech_costs.at["methanation biogas","biogas-input"] / lhv_biomethane * 1e3 / density_biomethane) # Nm3_CH4/MWh_H2
        v_co2 = v_ch4  / v_ch4_v_co2 # (m3_ch4_in/MWh_H2_in)  / (m3_ch4_in/m3_co2_in) = # Nm3_CO2/Mwh_H2
        vol_ratio = (v_h2 + v_co2) / (v_h2 + v_co2 + v_ch4) # between CO2-only input volume flow and reference input volume flow (technology-data)

        # add plant
        name = f"{prefix}methanation CO2"

        n.add(
            "Link",
            name,
            carrier = carrier,
            bus0=methanation_buses.at['H2 in bus', 'methanation CO2'],
            bus1=methanation_buses.at['product bus', 'methanation CO2'],
            bus2=methanation_buses.at['CO2 in bus', 'methanation CO2'],
            bus3=methanation_buses.at['local EL bus', 'methanation CO2'],
            bus4=methanation_buses.at['Heat MT', 'methanation CO2'],
            efficiency= 1/tech_costs.at["methanation","hydrogen-input"],
            efficiency2= - tech_costs.at["methanation","carbondioxide-input"]/tech_costs.at["methanation","hydrogen-input"],
            efficiency3= - tech_costs.at["methanation biogas","electricity-input"] * vol_ratio,
            efficiency4= tech_costs.at["methanation biogas","heat-output"] * vol_ratio,
            lifetime=tech_costs.at["methanation biogas", "lifetime"],
            p_nom_extendable= expansion,
            p_nom= capacity,
            **_unit_commitment(n_config, "methanation CO2"),
            capital_cost= capital_cost * vol_ratio,
            marginal_cost= tech_costs.at["methanation biogas","VOM"],
            ramp_limit_up=n_config.at['methanation CO2', 'ramp limit up'],
            ramp_limit_down=n_config.at['methanation CO2', 'ramp limit down']
            )

        # Call compressor for CO2 w/ storage
        cat_meth_compCO2 = {'plant' : 'methanation CO2', # ----> '' for centralized compressor
                   'local EL bus': methanation_buses.at['local EL bus', 'methanation CO2'],
                   'Heat DH bus' :methanation_buses.at['Heat DH', 'methanation CO2'],
                   'Heat LT bus' :methanation_buses.at['Heat LT', 'methanation CO2'],
                   'IN bus' : methanation_buses.at['CO2 in bus', 'methanation'],
                   'OUT bus' : methanation_buses.at['CO2 in bus', 'methanation CO2'],
                   'ST bus' : methanation_buses.at['CO2 storage bus', 'methanation'],
                   'compressor capacity' :   capacity * tech_costs.at["methanation", "carbondioxide-input"] / tech_costs.at["methanation", "hydrogen-input"],
                   'storage capacity' : 0,
                   'compressor expansion' :   expansion,
                   'storage expansion' : expansion,
        }

        n = add_compressor_and_storage(n, n_flags, tech_costs, n_config, cat_meth_compCO2)

        # Call storage for H2
        cat_meth_comp_H2 = {'plant' : 'methanation', # ----> '' for centralized compressor
                   'local EL bus': methanation_buses.at['local EL bus', 'methanation CO2'],
                   'Heat DH bus' :methanation_buses.at['Heat DH', 'methanation CO2'],
                   'Heat LT bus' :methanation_buses.at['Heat LT', 'methanation CO2'],
                   'IN bus' : methanation_buses.at['H2 in bus', 'methanation'],
                   'OUT bus' : methanation_buses.at['H2 in bus', 'methanation'],
                   'ST bus' : methanation_buses.at['H2 storage bus', 'methanation'],
                   'compressor capacity' :  0 ,
                   'storage capacity' : 0,
                   'compressor expansion' :  expansion,
                   'storage expansion' : expansion,
        }
        n = add_compressor_and_storage(n, n_flags, tech_costs, n_config, cat_meth_comp_H2)

        return n, methanation_buses

    # ----------------------------------------------------------------------
    # Add technologies
    # ----------------------------------------------------------------------

    # check what technologies to add
    techs = [
        "biomethanation",
        "biomethanation CO2",
        "methanation biogas",
        "methanation CO2",
    ]
    cap_to_add, exp_to_add = tech_to_add(techs, n0_dict)

    if cap_to_add or exp_to_add:
        # initialize methanation_buses with existing bus: wrabbing buses for all techs
        idx = ['local EL bus','CO2 in bus', 'H2 in bus', 'biogas in bus', 'product bus']
        carriers= ['El',"CO2", "H2", "gas", "gas"]
        units = ['MW', "t/h", "MW", "MW", "MW"]
        buses_methanation = ['El_methanation', 'CO2 distribution', 'H2 distribution', 'biogas', '']
        methanation_buses = pd.DataFrame(index =idx, columns=['methanation'] + techs, data = ''  )
        methanation_buses.loc[:,'methanation'] = buses_methanation
        methanation_buses.loc[:,'carrier'] = carriers
        methanation_buses.loc[:,'unit'] = units

        # add H2 and CO2 storage bus for all methanation techs if allowed
        if n_config.at['H2 HP storage', 'expansion']:
            methanation_buses.at['H2 storage bus', 'methanation'] = 'methanation H2 HP storage'
            methanation_buses.at['H2 storage bus', 'carrier'] = 'H2'
            methanation_buses.at['H2 storage bus', 'unit'] = 'MW'
        else:
            methanation_buses.at['H2 storage bus', 'methanation'] = ''
            methanation_buses.at['H2 storage bus', 'carrier'] = ''
            methanation_buses.at['H2 storage bus', 'unit'] = ''

        if n_config.at['CO2 HP storage', 'expansion']:
            methanation_buses.at['CO2 storage bus', 'methanation'] = 'methanation CO2 HP storage'
            methanation_buses.at['CO2 storage bus', 'carrier'] = 'CO2'
            methanation_buses.at['CO2 storage bus', 'unit'] = 't/h'
        else:
            methanation_buses.at['CO2 storage bus', 'methanation'] = ''
            methanation_buses.at['CO2 storage bus', 'carrier'] = ''
            methanation_buses.at['CO2 storage bus', 'unit'] = ''

        n, methanation_buses = set_plant_connection(n, buses = methanation_buses , tech ='methanation', inputs_dict =inputs_dict, n_flags =n_flags, tech_costs=tech_costs)

    else:
        empty = {k: [] for k in ['links', 'generators', 'loads', 'stores', 'buses', 'storage_units']}
        return n, empty

    # add each technology with initial capacity or expansion
    for t, add_fn in [
        ("biomethanation", add_biomethanation_cap_exp),
        ("biomethanation CO2", add_biomethanation_CO2_cap_exp),
        ("methanation biogas", add_cat_methanation_biogas_cap_exp),
        ("methanation CO2", add_cat_methanation_CO2_cap_exp),
    ]:
        if t in cap_to_add or t in exp_to_add:
            n.add('Carrier', t)
            n, product_bus = add_targets(n, plant=t, inputs_dict=inputs_dict, tech_costs=tech_costs,
                                         n_options=n_options, targets_dict=targets_dict)

            # set product bus per technology (for price optimization)
            methanation_buses.at['product bus', t] = product_bus

        if t in cap_to_add:
            cap = n_config.at[t, "initial capacity"]
            # NOTE: use exact equality, not substring matching — "biomethanation" is
            # a substring of "biomethanation CO2" and would otherwise mismatch it.
            if t in ("methanation biogas", "methanation CO2"):
                _tech_nm = "methanation biogas"
            elif t == "biomethanation":
                _tech_nm = "biomethanation"
            elif t == "biomethanation CO2":
                _tech_nm = "biomethanation CO2"
            else:
                _tech_nm = None
            _exi_cc = _exi_capital_cost(_tech_nm, t, tech_costs) if _tech_nm else 0.0
            n, methanation_buses = add_fn(n, "EXI_", _exi_cc, cap, False, carrier=t, methanation_buses=methanation_buses)

        if t in exp_to_add:
            # NOTE: exact equality (see above) — the previous substring checks
            # ("methanation CO2" in t) also matched "biomethanation CO2", silently
            # costing its expansion capacity as catalytic "methanation biogas".
            if t in ("methanation biogas", "methanation CO2"):
                cost = tech_costs.at["methanation biogas","fixed"] * n_config.at[t, "cost factor"]
            elif t == "biomethanation":
                cost = tech_costs.at["biomethanation", "fixed"] * n_config.at[t, "cost factor"]
            elif t == "biomethanation CO2":
                cost = tech_costs.at["biomethanation CO2", "fixed"] * n_config.at[t, "cost factor"]

            n, methanation_buses = add_fn(n, "", cost, 0, True, carrier=t, methanation_buses=methanation_buses)

    new_components = log_new_components(n, n0_dict)
    return n, new_components


def add_central_heat_MT(n, n_flags, inputs_dict, tech_costs):
    """Add central heating technologies (biomass, gas, electric, pyrolysis) to the Heat MT bus."""

    n0_dict = get_network_status(n)

    # --- get energy prices from external markets
    en_market_prices = en_market_prices_w_CO2(inputs_dict, tech_costs, n_options)
    en_market_prices = {k: v.reindex(n.snapshots).ffill() for k, v in en_market_prices.items()}

    if not n_flags.get("central_heat", False):
        empty = {k: [] for k in ["links", "generators", "loads", "stores", "buses", "storage_units"]}
        return n, empty

    # Local electricity hub
    local_EL_bus = "El_central_heat"
    n = add_local_el_connections(n, local_EL_bus, inputs_dict, n_flags, tech_costs, n_config, n_options)

    # Add Heat MT bus (if symbiosis network active)
    if n_flags.get("symbiosis", False):
        if "Heat MT" not in n.buses.index:
            n.add("Bus", "Heat MT", carrier="Heat", unit="MW")

    # ---------------------------------------------------------
    # Pellet market
    # ---------------------------------------------------------
    if n_options.at["pellets market", "enable"]:

        techs = ["biomass boiler"]
        cap_to_add, exp_to_add = tech_to_add(techs, n0_dict)
        if 'biomass boiler' in (cap_to_add or exp_to_add):
            n = add_requirements_buses(
                n, {"bus_list": ["pellets"], "carrier_list": ["pellets"], "unit_list": ["MW"]}
            , symbiosis_n)

            n.add(
                "Generator",
                "pellets market",
                bus="pellets",
                carrier="pellets",
                p_nom_extendable=True,
                marginal_cost=n_options.at["pellets market", "price"],
            )
            n.generators.loc["pellets market", "e_sum_max"] = n_options.at[
                "pellets market", "max capacity"
            ]

    # ---------------------------------------------------------
    # Moist biomass market
    # ---------------------------------------------------------
    if n_options.at["moist biomass market", "enable"]:
        n = add_requirements_buses(
            n, {"bus_list": ["moist biomass"], "carrier_list": ["moist biomass"], "unit_list": ["MW"]}
        , symbiosis_n)

        ensure_carrier(n, "moist biomass")

        n.add(
            "Generator",
            "moist biomass market",
            bus="moist biomass",
            carrier="moist biomass",
            p_nom_extendable=True,
            marginal_cost=n_options.at["moist biomass market", "price"],
        )
        n.generators.loc["moist biomass market", "e_sum_max"] = n_options.at[
            "moist biomass market", "max capacity"
        ]

    # ---------------------------------------------------------
    # Biomass drying
    # ---------------------------------------------------------
    n = add_biomass_drying(n, tech_costs, n_flags, n_config, local_EL_bus=local_EL_bus)

    # ---------------------------------------------------------
    # Biochar pyrolysis
    # ---------------------------------------------------------
    def add_biochar_sequestration(n):
        if n_options.at['biochar credits', 'enable']:
            bus_dict = {
                "bus_list": ["biochar", "biochar sequestration"],
                "carrier_list": ["CO2", "CO2"],
                "unit_list": ["t/h", "t/h"],
            }
            n = add_requirements_buses(n, bus_dict, symbiosis_n)
            c = 'biochar'
            ensure_carrier(n, c)

            co2_credits = pd.Series(float(inputs_dict["CO2 cost"]), index=n.snapshots)
            n.add(
                "Link",
                "biochar sequestration",
                carrier=c,
                bus0="biochar",
                bus1="biochar sequestration",
                efficiency=1,
                p_nom_extendable = True,
                marginal_cost=-1 * n_options.at["biochar credits", "enable"] * co2_credits,
            )

            n.add(
                "Store",
                "biochar sequestred",
                bus="biochar sequestration",
                e_nom_extendable=True,
                e_nom_max=float("inf"),
                e_cyclic=False,
            )
        return n

    def add_pyrolysis_cap_exp(n, prefix, capital_cost, capacity, expansion, carrier):
        bus_dict = {
            "bus_list": ["pellets", "biochar"],
            "carrier_list": ["pellets", "CO2"],
            "unit_list": ["MW", "t/h"],
        }
        n = add_requirements_buses(n, bus_dict, symbiosis_n)

        n.add(
            "Link",
            prefix + "pyrolysis",
            carrier = carrier,
            bus0="pellets",
            bus1="Heat MT",
            bus2=local_EL_bus,
            bus3="biochar",
            efficiency=tech_costs.at["biochar pyrolysis", "heat-output"]
            / tech_costs.at["biochar pyrolysis", "biomass-input"],
            efficiency2=-tech_costs.at["biochar pyrolysis", "electricity-input"]
            / tech_costs.at["biochar pyrolysis", "biomass-input"],
            efficiency3=1 / tech_costs.at["biochar pyrolysis", "biomass-input"],
            marginal_cost=tech_costs.at["biochar pyrolysis", "VOM"]
            / tech_costs.at["biochar pyrolysis", "biomass-input"],
            lifetime = tech_costs.at["biochar pyrolysis", "lifetime"],
            p_nom_extendable=expansion,
            p_nom=capacity,
            p_nom_max=n_config.at["pyrolysis", "max capacity"],
            capital_cost=capital_cost,
        )
        return n

    techs = ["pyrolysis"]
    cap_to_add, exp_to_add = tech_to_add(techs, n0_dict)

    for t in techs:
        if t in cap_to_add or t in exp_to_add:
            n.add('Carrier', t)
            n = add_biochar_sequestration(n)

            if t in cap_to_add:
                _exi_cc = (_exi_capital_cost("biochar pyrolysis", t, tech_costs)
                           / tech_costs.at["biochar pyrolysis", "biomass-input"])
                n = add_pyrolysis_cap_exp(n, "EXI_", _exi_cc, n_config.at["pyrolysis", "initial capacity"], False, carrier = t)
            if t in exp_to_add:
                cost = (
                    tech_costs.at["biochar pyrolysis", "fixed"]
                    / tech_costs.at["biochar pyrolysis", "biomass-input"]
                    * n_config.at["pyrolysis", "cost factor"]
                )
                n = add_pyrolysis_cap_exp(n, "", cost, 0, True, carrier = t)

    # ---------------------------------------------------------
    # Biomass boiler (pellets)
    # ---------------------------------------------------------
    def add_C_biomass_boiler_cap_exp(n, prefix, capital_cost, capacity, expansion, carrier):
        n = add_requirements_buses(
            n,
            {"bus_list": ["pellets", "Heat MT"], "carrier_list": ["pellets", "Heat"], "unit_list": ["MW", "MW"]}, symbiosis_n)
        n.add(
            "Link",
            prefix + "pellets boiler",
            carrier = carrier,
            bus0="pellets",
            bus1="Heat MT",
            efficiency=tech_costs.at['biomass boiler', "efficiency"] * symbiosis_n.at[n.buses.loc['pellets', 'properties'], 'LHV'],
            marginal_cost=tech_costs.at['biomass boiler', "VOM"],
            lifetime = tech_costs.at['biomass boiler', "lifetime"],
            p_nom_extendable=expansion,
            p_nom=capacity,
            p_nom_max=n_config.at["biomass boiler", "max capacity"],
            capital_cost=capital_cost,
        )
        return n

    techs = ["biomass boiler"]
    cap_to_add, exp_to_add = tech_to_add(techs, n0_dict)
    for t in techs:
        if t in cap_to_add or t in exp_to_add:
            n.add('Carrier', t)

            if t in cap_to_add:
                _exi_cc = _exi_capital_cost('biomass boiler', t, tech_costs)
                n = add_C_biomass_boiler_cap_exp(n, "EXI_", _exi_cc, n_config.at["biomass boiler", "initial capacity"], False, carrier = t)
            if t in exp_to_add:
                cost = tech_costs.at['biomass boiler', "fixed"] * n_config.at["biomass boiler", "cost factor"]
                n = add_C_biomass_boiler_cap_exp(n, "", cost, 0, True, carrier = t)

    # ---------------------------------------------------------
    # NG boiler
    # ---------------------------------------------------------
    def add_C_NG_boiler_cap_exp(n, prefix, capital_cost, capacity, expansion, carrier):
        n = add_requirements_buses(
            n, {"bus_list": ["NG", "Heat MT"], "carrier_list": ["gas", "Heat"], "unit_list": ["MW", "MW"]}, symbiosis_n
        )
        n.add(
            "Link",
            prefix + "NG boiler",
            carrier = carrier,
            bus0="NG",
            bus1="Heat MT",
            efficiency=tech_costs.at["gas boiler steam", "efficiency"],
            p_nom_extendable=expansion,
            p_nom=capacity,
            p_nom_max=n_config.at["NG boiler", "max capacity"],
            capital_cost=capital_cost,
            marginal_cost=en_market_prices["NG_grid_price"]
            + tech_costs.at["gas boiler steam", "VOM"],
            lifetime=tech_costs.at['gas boiler steam', 'lifetime'],
        )
        return n

    techs = ["NG boiler"]
    cap_to_add, exp_to_add = tech_to_add(techs, n0_dict)
    for t in techs:
        if t in cap_to_add or t in exp_to_add:
            n.add('Carrier', t)

            if t in cap_to_add:
                _exi_cc = _exi_capital_cost("gas boiler steam", t, tech_costs)
                n = add_C_NG_boiler_cap_exp(n, "EXI_", _exi_cc, n_config.at["NG boiler", "initial capacity"], False, carrier = t)
            if t in exp_to_add:
                cost = tech_costs.at["gas boiler steam", "fixed"] * n_config.at["NG boiler", "cost factor"]
                n = add_C_NG_boiler_cap_exp(n, "", cost, 0, True, carrier = t)

    # ---------------------------------------------------------
    # Electric boiler
    # ---------------------------------------------------------
    def add_C_El_boiler_cap_exp(n, prefix, capital_cost, capacity, expansion, carrier):
        n = add_requirements_buses(
            n, {"bus_list": [local_EL_bus, "Heat MT"], "carrier_list": ["El", "Heat"], "unit_list": ["MW", "MW"]}, symbiosis_n
        )
        n.add(
            "Link",
            prefix + "El boiler",
            carrier = carrier,
            bus0=local_EL_bus,
            bus1="Heat MT",
            efficiency=tech_costs.at["electric boiler steam", "efficiency"],
            marginal_cost=tech_costs.at["electric boiler steam", "VOM"],
            p_nom_extendable=expansion,
            p_nom=capacity,
            p_nom_max=n_config.at["El boiler", "max capacity"],
            lifetime=tech_costs.at["electric boiler steam", 'lifetime'],
            capital_cost=capital_cost,
        )
        return n

    techs = ["El boiler"]
    cap_to_add, exp_to_add = tech_to_add(techs, n0_dict)
    for t in techs:
        if t in cap_to_add or t in exp_to_add:
            n.add('Carrier', t)

            if t in cap_to_add:
                _exi_cc = _exi_capital_cost("electric boiler steam", t, tech_costs)
                n = add_C_El_boiler_cap_exp(n, "EXI_", _exi_cc, n_config.at["El boiler", "initial capacity"], False, carrier = t)
            if t in exp_to_add:
                cost = tech_costs.at["electric boiler steam", "fixed"] * n_config.at["El boiler", "cost factor"]
                n = add_C_El_boiler_cap_exp(n, "", cost, 0, True, carrier = t)

    # ---------------------------------------------------------
    # Log additions
    # ---------------------------------------------------------
    new_components = log_new_components(n, n0_dict)
    return n, new_components


def add_storage(n, n_flags, inputs_dict, tech_costs):
    """
    Add all storage-related technologies to the network:
      - Battery storage
      - Thermal storage
      - CO2 liquefaction and storage
    """

    # Take a snapshot of current network state
    n0_dict = get_network_status(n)

    if not n_flags.get("storage", False):
        empty = {k: [] for k in ["links", "generators", "loads", "stores", "buses", "storage_units"]}
        return n, empty

    # ---------------------------------------------------------
    # Add storage systems (ensure n is updated if functions return it)
    # ---------------------------------------------------------
    for add_func in [add_battery, add_thermal_storage, add_CO2_liquefaction ]:
        result = add_func(n, n_flags, inputs_dict, tech_costs, n_config, n_options) \
            if add_func.__name__ == "add_CO2_liquefaction" else \
            add_func(n, n_flags, inputs_dict, tech_costs, n_config)

        # handle return semantics flexibly
        if result is not None:
            n = result

    # ---------------------------------------------------------
    # Log additions
    # ---------------------------------------------------------
    new_components = log_new_components(n, n0_dict)
    return n, new_components


def add_symbiosis(n, n_flags, inputs_dict, tech_costs):
    """
    Build the industrial symbiosis network connecting:
      - Renewable electricity (El3, El2)
      - District heat (DH grid)
      - Hydrogen (H2 distribution)
      - CO2 (CO2 distribution)
      - Heat networks (MT, DH, LT, ambient)
    """

    n0_dict = get_network_status(n)

    if not n_flags.get("symbiosis", False):
        empty = {k: [] for k in ["links", "generators", "loads", "stores", "buses", "storage_units"]}
        return n , empty

    # ---------------------------------------------------------
    # Add carrier
    # ---------------------------------------------------------
    ensure_carrier(n, "symbiosys net")

    # ---------------------------------------------------------
    # District heating export
    # ---------------------------------------------------------
    if n_options.at["DH", "enable"]:
        bus_dict = {
            "bus_list": ["DH grid", "Heat DH"],
            "carrier_list": ["Heat", "Heat"],
            "unit_list": ["MW", "MW"],
        }
        n = add_requirements_buses(n, bus_dict, symbiosis_n)

        c = 'DH'
        ensure_carrier(n, c)

        dh_price_path = (
            n_options.at["DH", "price profile"]
            if "price profile" in n_options.columns
            else None
        )
        use_ts_price = (
            dh_price_path is not None
            and not (isinstance(dh_price_path, float) and pd.isna(dh_price_path))
            and str(dh_price_path).strip() not in ("", "null", "None")
        )

        if use_ts_price:
            # Load the CSV, resample to network snapshots and apply as a
            # time-varying marginal cost (negative = revenue for selling heat)
            dh_ts = _load_native(dh_price_path, n.snapshots, year_agnostic=True).iloc[:, 0]
            flat_price = 0.0
        else:
            flat_price = float(n_options.at["DH", "price"])

        # Fixed (non-extendable) capacity at the real peak DH draw, with an
        # hourly p_max_pu envelope tracking the real demand shape — DH is an
        # optional, price-taking sale opportunity capped at what the external
        # network could ever physically absorb, not a must-serve Load. The
        # LP is free to sell less (or nothing) at hours where it isn't
        # profitable; the cumulative annual cap lives on "DH grid sell"
        # (see add_external_grids).
        dh_demand = (
            inputs_dict["DH_external_demand"]["DH demand MWh"]
            .astype(float)
            .interpolate("linear")
            .reindex(n.snapshots)
            .ffill()
        )
        dh_peak = float(dh_demand.max())

        n.add(
            "Link",
            "DH_to_DH_grid",
            carrier=c,
            bus0="Heat DH",
            bus1="DH grid",
            efficiency=1,
            p_nom_extendable=False,
            p_nom=dh_peak,
            marginal_cost=-flat_price,
        )
        n.links_t.p_max_pu["DH_to_DH_grid"] = (dh_demand / dh_peak) if dh_peak > 0 else dh_demand * 0.0

        if use_ts_price:
            n.links_t.marginal_cost["DH_to_DH_grid"] = -dh_ts.values

    # ---------------------------------------------------------
    # Hydrogen distribution
    # ---------------------------------------------------------
    if n_flags.get("electrolysis", False):

        def get_product_collection_bus(n, product, fallback):
            """Return the collection bus tagged by add_targets for this product, or fallback."""
            col = n.buses.get("product", pd.Series(dtype=str))
            mask = (col == product) & (n.buses.get("is_product_bus", pd.Series(dtype=bool)).eq(True))
            if mask.any():
                return n.buses.index[mask][0]
            return fallback

        h2_source_bus = get_product_collection_bus(n, "H2", fallback="H2")

        bus_dict = {
            "bus_list": [h2_source_bus, "H2 distribution"],
            "carrier_list": ["H2", "H2"],
            "unit_list": ["MW", "MW"],
        }
        n = add_requirements_buses(n, bus_dict, symbiosis_n)

        n.add(
            "Link",
            "H2_pipe",
            carrier = 'symbiosys net',
            bus0=h2_source_bus,
            bus1="H2 distribution",
            efficiency=1,
            p_nom_extendable=True,
            capital_cost=tech_costs.at["H2 pipe", "fixed"]
            * tech_costs.at["H2 pipe", "distance"]
            * n_config.at["H2 pipe", "cost factor"],
            lifetime=tech_costs.at["H2 pipe", "lifetime"]
        )

    # ---------------------------------------------------------
    # CO2 distribution (low pressure)
    # ---------------------------------------------------------
    if n_flags.get("biogas", False) and (
            n_config.at["biogas upgrading", "expansion"] == True
            or n_config.at["biogas upgrading", "initial capacity"] > 0):

        bus_dict = {
            "bus_list": ["CO2 sep", "CO2 distribution"],
            "carrier_list": ["CO2", "CO2"],
            "unit_list": ["MW", "MW"],
        }
        n = add_requirements_buses(n, bus_dict, symbiosis_n)

        n.add(
            "Link",
            "CO2_pipe",
            carrier='symbiosys net',
            bus0="CO2 sep",
            bus1="CO2 distribution",
            efficiency=1,
            p_nom_extendable=True,
            capital_cost=tech_costs.at["CO2 gas pipe", "fixed"]
            * tech_costs.at["CO2 gas pipe", "distance"]
            * n_config.at["CO2 pipe", "cost factor"],
            lifetime=tech_costs.at["CO2 gas pipe", "lifetime"]
        )

    # ---------------------------------------------------------
    # Heat network (MT, DH, LT, ambient)
    # ---------------------------------------------------------
    bus_dict = {
        "bus_list": ["Heat MT", "Heat DH", "Heat LT", "Heat amb"],
        "carrier_list": ["Heat", "Heat", "Heat", "Heat"],
        "unit_list": ["MW", "MW", "MW", "MW"],
    }
    n = add_requirements_buses(n, bus_dict, symbiosis_n)

    # Heat rejection links (MT/DH/LT → ambient)
    for src in ["Heat MT", "Heat DH", "Heat LT"]:
        n.add(
            "Link",
            f"{src}_to_amb",
            bus0=src,
            bus1="Heat amb",
            efficiency=1,
            p_min_pu= 0.0,
            p_nom_extendable=True,
            capital_cost= loop_tol,  # Assumes plants can reject heat freely
        )

    # Heat cascade links (MT → DH → LT)
    cascade_links = [
        ("Heat_MT_to_DH", "Heat MT", "Heat DH"),
        ("Heat_MT_to_LT", "Heat MT", "Heat LT"),
        ("Heat_DH_to_LT", "Heat DH", "Heat LT"),
    ]
    for name, b0, b1 in cascade_links:
        n.add(
            "Link",
            name,
            carrier='symbiosys net',
            bus0=b0,
            bus1=b1,
            efficiency=tech_costs.at["DH heat exchanger", "efficiency"],
            p_nom_extendable=True,
            capital_cost=tech_costs.at["DH heat exchanger", "fixed"]
            * n_config.at["DH heat exchanger", "cost factor"],
        )

    # ---------------------------------------------------------
    # Add shared heat pump (LT → DH)
    # ---------------------------------------------------------
    n = add_heat_pump(n, n_flags, inputs_dict, tech_costs)

    # ---------------------------------------------------------
    # Log new components
    # ---------------------------------------------------------
    new_components = log_new_components(n, n0_dict)
    return n, new_components


def _apply_exi_residual_costs(n):
    """Convert EXI_ components with capital_cost > 0 to extendable-fixed.

    When remaining_investment_fraction > 0 in n_config, the EXI_ call site passes
    capital_cost = rif × investment(construction_year) × annuity(amortization_period, discount_rate).
    This function then sets p_nom_extendable=True with p_nom_min=p_nom_max=capacity
    so the cost enters n.objective_constant and n.statistics.capex() accounts for it.
    Components with capital_cost = 0 are left untouched (pure brownfield / sunk cost).
    """
    for df, ext_col, cap_col, min_col, max_col in [
        (n.links,         "p_nom_extendable", "p_nom",  "p_nom_min",  "p_nom_max"),
        (n.generators,    "p_nom_extendable", "p_nom",  "p_nom_min",  "p_nom_max"),
        (n.storage_units, "p_nom_extendable", "p_nom",  "p_nom_min",  "p_nom_max"),
        (n.stores,        "e_nom_extendable", "e_nom",  "e_nom_min",  "e_nom_max"),
    ]:
        if df.empty:
            continue
        mask = (
            df.index.str.startswith("EXI_")
            & ~df[ext_col].astype(bool)
            & (df["capital_cost"] > 0)
        )
        for name in df[mask].index:
            cap = float(df.at[name, cap_col])
            df.at[name, ext_col] = True
            df.at[name, min_col] = cap
            df.at[name, max_col] = cap


# BUILD THE NETWORK
# Fallback only (a mode with no extendable link): technology-data row whose
# investment prices the mode. Default: the mode's own name.
_SHARED_COST_TECH = {"methanation CO2": "methanation biogas"}


def consolidate_shared_capacity(n, tech_costs, groups):
    """Let operating modes of one physical reactor share a single capacity.

    Each group lists links that are modes of the same reactor (e.g. biogas and
    CO2 feed of a biomethanation reactor), as a list or as
    ``{"modes": [...], "k": {mode: value}}``. A mode's reactor use per MW at
    bus0 is ``k = cost(mode) / cost(reference)``: the capital cost per MW the
    build gave each mode's extendable link, without its n_config cost factor.
    The reference is the mode with the highest cost per MW (k = 1). Both
    methanation types already scale this cost with the reactor inlet gas flow
    (technology data for biomethanation, ``vol_ratio`` in
    ``add_cat_methanation_CO2_cap_exp``), so ``k`` is the ratio of inlet flows.
    A mode without an extendable link falls back to the technology-data
    investment. An explicit ``k`` in the config overrides both.

    The highest-k extendable mode pays the reactor; the other extendable modes
    get ``capital_cost = 0``. Existing ``EXI_`` links keep their own costs and
    count as existing reactor capacity. ``add_shared_capacity_constraints``
    (helpers.py) then adds, at solve time:

    - reactor use:  sum_l k_l * p_l(t) <= sum_c k_c * P_c   for every snapshot
      (l: all mode links, c: paying link and EXI_ links);
    - tied sizes:   k_l * P_l = k_payer * P_payer  for the other extendable modes.

    The groups are stored in ``n.meta["shared_capacity"]``. A group with fewer
    than two modes in the network is skipped.
    """
    n.meta = getattr(n, "meta", {}) or {}
    out = {}
    for group, spec_in in (groups or {}).items():
        if isinstance(spec_in, dict):
            modes, k_given = spec_in["modes"], dict(spec_in.get("k") or {})
        else:
            modes, k_given = list(spec_in), {}
        present = {}
        for mode in modes:
            links = [l for l in (mode, f"EXI_{mode}") if l in n.links.index]
            if links:
                present[mode] = links
        if len(present) < 2:
            continue
        def _unit_cost(mode):
            if mode in n.links.index and bool(n.links.at[mode, "p_nom_extendable"]):
                factor = 1.0
                if mode in n_config.index and "cost factor" in n_config.columns:
                    f = n_config.at[mode, "cost factor"]
                    factor = float(f) if pd.notna(f) and float(f) > 0 else 1.0
                return float(n.links.at[mode, "capital_cost"]) / factor
            return float(tech_costs.at[_SHARED_COST_TECH.get(mode, mode), "investment"])
        costs = {mode: _unit_cost(mode) for mode in present}
        if all(mode in n.links.index and bool(n.links.at[mode, "p_nom_extendable"]) for mode in present):
            ref_cost = max(costs.values())
            k = {mode: costs[mode] / ref_cost for mode in present}
        else:
            # mixed sources (capital cost vs investment) are not comparable: use investment
            inv = {mode: float(tech_costs.at[_SHARED_COST_TECH.get(mode, mode), "investment"]) for mode in present}
            k = {mode: inv[mode] / max(inv.values()) for mode in present}
        k = {mode: float(k_given.get(mode, v)) for mode, v in k.items()}
        if max(k.values()) > 1 + 1e-9:
            raise ValueError(f"[shared_capacity] {group}: k must be <= 1 (reference mode = 1), got {k}")

        use, capacity = {}, {}
        extendable = []
        for mode, links in present.items():
            for l in links:
                use[l] = k[mode]
                if l.startswith("EXI_"):
                    capacity[l] = k[mode]
                elif bool(n.links.at[l, "p_nom_extendable"]):
                    extendable.append(l)
        tied = {}
        payer = None
        if extendable:
            payer = max(extendable, key=lambda l: use[l])
            capacity[payer] = use[payer]
            for l in extendable:
                if l != payer:
                    n.links.at[l, "capital_cost"] = 0.0
                    tied[l] = use[l]
        out[group] = {"use": use, "capacity": capacity, "tied": tied, "payer": payer}
        print(f"[shared_capacity] {group}: reactor use per MW at bus0 "
              + ", ".join(f"{l} {v:.3f}" for l, v in use.items())
              + (f"; paid by {payer!r}" if payer else ""))
    n.meta["shared_capacity"] = out
    return out


def build_network(tech_costs, inputs_dict, n_flags, n_options, p,
                  costs_dir: str | None = None,
                  USD_to_EUR: float | None = None,
                  tech_inputs: dict | None = None):
    """
    Build the full PyPSA network (Greenbubble) using all modular plant functions.

    Parameters
    ----------
    tech_costs : pd.DataFrame
        Table of technology costs (fixed, variable, efficiency, etc.)
    inputs_dict : dict
        Global inputs (efficiencies, market prices, CO2 cost, etc.)
    n_flags : dict
        Boolean flags controlling which subsystems are active
    n_options : pd.DataFrame
        Configuration options (market toggles, cost factors, etc.)
    p : module or object
        Parameter container with time series, constants, etc.
    costs_dir : str | None
        Directory containing ``costs_{year}.csv`` files for all TECH_DATA_YEARS.
        Required to look up investment costs at ``construction_year`` for ``EXI_`` components.
        If None, falls back to investment costs at ``year_investment``.
    USD_to_EUR : float | None
        Exchange rate used when loading construction-year costs.
    tech_inputs : dict | None
        Project-specific technology overrides used when loading construction-year costs.

    Returns
    -------
    network : pypsa.Network
    """
    global _COSTS_DIR, _USD_TO_EUR, _TECH_INPUTS
    _COSTS_DIR    = costs_dir
    _USD_TO_EUR   = USD_to_EUR if USD_to_EUR is not None else 0.85
    _TECH_INPUTS  = tech_inputs

    # ---------------------------------------------------------
    # 1. Initialize the network
    # ---------------------------------------------------------
    network = pypsa.Network()
    network.name = run_name
    network.set_snapshots(p.hours_in_period)
    set_snapshot_weightings(network) 

    # ---------------------------------------------------------
    # 2. Add basic layers (external + demand)
    # ---------------------------------------------------------
    network, comp_external_grids = add_external_grids(network, inputs_dict, n_options)

    # ---------------------------------------------------------
    # 3. Add production plants and technologies
    # ---------------------------------------------------------
    network, comp_biogas = add_biogas(network, n_flags, inputs_dict, tech_costs)
    network, comp_renewables = add_renewables(network, n_flags, inputs_dict, tech_costs)
    network, comp_electrolysis = add_electrolysis(network, n_flags, inputs_dict, tech_costs)
    network, comp_meoh = add_meoh(network, n_flags, inputs_dict, tech_costs)
    network, comp_central_H = add_central_heat_MT(network, n_flags, inputs_dict, tech_costs)
    network, comp_symbiosis = add_symbiosis(network, n_flags, inputs_dict, tech_costs)
    network, comp_methanation = add_methanation(network, n_flags, inputs_dict, tech_costs)
    network, comp_storage = add_storage(network, n_flags, inputs_dict, tech_costs)

    # ---------------------------------------------------------
    # 4. Consolidate shared grid-connection capital cost
    # ---------------------------------------------------------
    # DK1_to_ElDK1_buy (import, added in add_local_el_connections) and El3_to_DK1
    # (export, added in add_biogas/add_renewables) both represent capacity on what
    # is physically one shared site grid connection. If both exist for this
    # n_flags configuration, zero the export link's own capital_cost (the import
    # link stays the sole payer -- arbitrary choice of anchor, since
    # add_grid_connection_shared_capacity_constraint in helpers.py forces their
    # p_nom to be equal anyway) and flag the network so that constraint gets
    # added at solve time, and so snakemake_plot.py's post-processing step knows
    # to reallocate the shared cost back onto individual links for reporting. If
    # only one side exists (e.g. a pure-import site with no export capability, or
    # a fully self-sufficient renewables site that never buys from the grid),
    # there's nothing to share -- leave that link's own cost untouched, exactly
    # as before this change.
    _shared_import_link = "DK1_to_ElDK1_buy"
    _export_link = "El3_to_DK1"
    _both_grid_sides_exist = (
        _shared_import_link in network.links.index and _export_link in network.links.index
    )
    network.meta = getattr(network, "meta", {}) or {}
    if _both_grid_sides_exist:
        network.links.at[_export_link, "capital_cost"] = 0.0
        network.meta["consolidated_grid_connection"] = True
    else:
        network.meta["consolidated_grid_connection"] = False

    # Operating modes of one reactor (e.g. biogas / CO2 biomethanation) share a
    # single capacity, paid once; see consolidate_shared_capacity.
    consolidate_shared_capacity(network, tech_costs, shared_capacity)

    # Fix agent allocation for the site-wide grid-connection components: they're
    # not meaningfully "owned" by whichever add_XXX() happened to run first and
    # create them via add_link_if_new's dedup (currently always add_biogas, an
    # accident of call order) -- prefer "renewables" as the natural owner of
    # grid import/export economics, falling back to "biogas" only if renewables
    # isn't active.
    _grid_components = [
        c for c in (_shared_import_link, _export_link, "EXI_" + _export_link)
        if c in network.links.index
    ]
    if _grid_components:
        _target_comp = comp_renewables if n_flags.get("renewables", False) else comp_biogas
        for _comp_dict in (comp_biogas, comp_renewables):
            _comp_dict.setdefault("links", [])
            if _comp_dict is _target_comp:
                continue
            for _c in _grid_components:
                if _c in _comp_dict["links"]:
                    _comp_dict["links"].remove(_c)
        _target_comp.setdefault("links", [])
        for _c in _grid_components:
            if _c not in _target_comp["links"]:
                _target_comp["links"].append(_c)

    # ---------------------------------------------------------
    # 5. Collect all component logs
    # ---------------------------------------------------------
    network_comp_allocation = {
        "external_grids": comp_external_grids,
        "biogas": comp_biogas,
        "renewables": comp_renewables,
        "electrolysis": comp_electrolysis,
        "meoh": comp_meoh,
        "methanation": comp_methanation,
        "central_heat": comp_central_H,
        "symbiosis": comp_symbiosis,
        "storage": comp_storage,
    }

    # Store allocation inside network object
    network.network_comp_allocation = network_comp_allocation

    # ---------------------------------------------------------
    # 5b. Build component → tech_costs key mapping
    # ---------------------------------------------------------
    network.comp_tech_map = _build_comp_tech_map(network, set(tech_costs.index))

    # ---------------------------------------------------------
    # 6. Return full network
    # ---------------------------------------------------------
    # fix for some efficiencies not assigned becoming NaN instead than 1 # TODO remove when issue with stochastic optimization is solved
    for col in [c for c in network.components["Link"].static.columns if c.startswith("efficiency")]:
        network.links[col] = network.links[col].fillna(1.0)

    # Convert EXI_ components with remaining_investment_fraction > 0 to extendable-fixed
    _apply_exi_residual_costs(network)

    # Ramp limits in n_config are given in hours to ramp from 0 to 100 % -> convert to per snapshot
    scale_ramp_limits(network)

    # Load shedding: undelivered demand at a penalty instead of an infeasible
    # problem. Added after resampling so it is sized to the resampled peak load.
    shed_cost = targets_dict.get("load_shedding_cost")
    if targets_dict["driver"] == "demand" and shed_cost is not None:
        add_unmet_generators(network, shed_cost)

    return network