# SPDX-License-Identifier: MIT
"""Stochastic scenario coupling for the two-stage GreenBubble LP.

This module reads the ``stochastic`` block from ``config.yaml`` and couples
multiple single-year PyPSA networks into a single probability-weighted LP.
Key exported symbols:

* ``scenarios`` — dict mapping year strings to scenario probabilities.
* ``CO2_cost_s`` — dict mapping year strings to CO₂ prices (EUR/t).
* :func:`create_scenarios` — couples single-year networks into the
  stochastic network in-place.
* :func:`set_input_paths` — redirects :mod:`scripts.parameters` file
  paths to a specific scenario year (used for EVPI wait-and-see solves).

.. note::
   The EVPI (Expected Value of Perfect Information) calculation requires
   solving one additional deterministic network per scenario year.  This is
   orchestrated by :mod:`scripts.snakemake_solve`.
"""

import scripts.config as c
import scripts.parameters as p
import pandas as pd
from scripts.preprocessing import prepare_all_inputs
from scripts.helpers import en_market_prices_w_CO2, add_el_grid_import_RFNBOs
from scripts.prepare_network import product_sale_price
from pathlib import Path
import re
import math

# Example
#scenarios = {"2020": 0.25, "2021": 0.25, "2023": 0.25, "2024": 0.25}
#CO2_cost_s = {"2020": 100, "2021": 100, "2023": 100, "2024": 100}

scenarios = c.stochastic['scenarios']
CO2_cost_s = c.stochastic['CO2_cost_s']
CO2_cost_ref_year_s = c.stochastic['CO2_cost_ref_year_s']

def scenarios_check(scenarios: dict, CO2_cost_s: dict, CO2_cost_ref_year_s: dict, a: str = 'norm'):
    # function that checks if probability of scenarios are summing to 1
    # a == 'norm': normalize probability to sum 1

    prob_tot = list(scenarios.values())
    total_prob = sum(prob_tot)

    if not math.isclose(total_prob, 1.0):
        if a == 'norm':
            new_probs = [p/total_prob for p in prob_tot]
            checked_scenarios = dict(zip(scenarios.keys(), new_probs))
            print ('WARNING: sum of scenarios probability not 1. Probability were normalized')
        else:
            print('sum of scenarios probability', total_prob)
            raise ValueError('WARNING: sum of scenarios probability not 1')

    else:
        checked_scenarios = scenarios

    # check CO2 cost per scenario
    if len(scenarios) != len(CO2_cost_s):
        raise ValueError("Length of scenarios and CO2 cost per scenario not equal")

    # check CO2 cost per scenario
    if len(scenarios) != len(CO2_cost_ref_year_s):
        raise ValueError("Length of scenarios and CO2 cost ref per scenario not equal")

    return checked_scenarios, CO2_cost_s, CO2_cost_ref_year_s


def set_input_paths(p, year, prefix="Inputs"):
    """
    Replace the last path component with f"{prefix}_{year}".
    Works even if folder_data has a trailing slash.
    """
    year = str(year)

    # normalize (remove trailing slash)
    cur = str(p.folder_data).rstrip("/")

    parent = str(Path(cur).parent)        # e.g. "data" or "data/California"
    p.folder_data = str(Path(parent) / f"{prefix}_{year}")

    # update derived file paths
    base_dir = Path(p.folder_data)
    p.El_price_input_file = base_dir / "Elspotprices_input.csv"
    p.CF_wind_input_file = base_dir / "CF_wind.csv"
    p.CF_solar_input_file = base_dir / "CF_solar.csv"
    p.NG_price_year_input_file = base_dir / "NG_price_year_input.csv"
    print('el file path', p.El_price_input_file)
    print('base dir', base_dir)
    return p


def create_inputs_per_scenario(n, s, tech_costs, CO2_cost_s, CO2_cost_ref_year_s):
    CO2_cost = CO2_cost_s[s]
    CO2_cost_ref_year = CO2_cost_ref_year_s[s]
    set_input_paths(p, str(s))

    inputs_dict = prepare_all_inputs(
        targets_dict=c.targets_dict,
        CO2_cost=CO2_cost,
        CO2_cost_ref_year = CO2_cost_ref_year,
        max_RE_to_grid=c.max_RE_to_grid,
    )

    en_market_prices = en_market_prices_w_CO2(inputs_dict, tech_costs, c.n_options)
    p_max_pu_rfnbos = add_el_grid_import_RFNBOs(inputs_dict, c.rfnbos_dict)

    CF_wind = inputs_dict["CF_wind"].astype(float).interpolate("linear").loc[:, "CF wind"]
    CF_solar = inputs_dict["CF_solar"].astype(float).interpolate("linear").loc[:, "CF solar"]
    el_price = en_market_prices["el_grid_price"].astype(float).interpolate("linear")
    el_grid_sell_price = en_market_prices["el_grid_sell_price"].astype(float).interpolate("linear")
    NG_price = en_market_prices["NG_grid_price"].astype(float).interpolate("linear")
    p_CH4 = en_market_prices["CH4_grid_sell_price"].astype(float).interpolate("linear")
    p_max_pu_rfnbos = p_max_pu_rfnbos.reindex(n.snapshots).astype(float)

    return CF_wind, CF_solar, el_price, el_grid_sell_price, NG_price, p_max_pu_rfnbos, p_CH4, inputs_dict


def patch_timeseries(n, inputs_dict, tech_costs, CO2_cost):
    """Replace all year-dependent time series on *n* with data from *inputs_dict*.

    Sets ``n.snapshots`` to the new year's time index (derived from the
    electricity price series) and overwrites:

    - solar / wind capacity factors (``generators_t.p_max_pu``)
    - electricity buy/sell prices, NG price, CH4 sale price
      (``links_t.marginal_cost``)
    - RFNBO hourly import constraint (``links_t.p_max_pu``)
    - CO2 sequestration and biochar credits (``links_t.marginal_cost``)

    Static component data (capacities, efficiencies, topology) is untouched.
    Used by the cross-year rolling-horizon pipeline.
    """
    en_market_prices   = en_market_prices_w_CO2(inputs_dict, tech_costs, c.n_options)
    p_max_pu_rfnbos    = add_el_grid_import_RFNBOs(inputs_dict, c.rfnbos_dict)

    CF_wind            = inputs_dict["CF_wind"].astype(float).interpolate("linear").loc[:, "CF wind"]
    CF_solar           = inputs_dict["CF_solar"].astype(float).interpolate("linear").loc[:, "CF solar"]
    el_price           = en_market_prices["el_grid_price"].astype(float).interpolate("linear")
    el_grid_sell_price = en_market_prices["el_grid_sell_price"].astype(float).interpolate("linear")
    NG_price           = en_market_prices["NG_grid_price"].astype(float).interpolate("linear")
    p_CH4           = en_market_prices["CH4_grid_sell_price"].astype(float).interpolate("linear")

    # Update snapshots to the new year (reindexes all _t DataFrames to NaN first)
    n.set_snapshots(el_price.index)

    # Identify components by name pattern (same as create_scenarios)
    solar_gens     = n.generators.index[n.generators.index.str.contains("solar", regex=True)]
    wind_gens      = n.generators.index[n.generators.index.str.contains("wind", regex=True)]
    dk1_buy_links  = n.links.index[n.links.index.str.contains(r"DK1_to_", regex=True)]
    dk1_sell_links = n.links.index[n.links.index.str.contains(r"_to_DK1", regex=True)]
    dk1_NG_links   = n.links.index[n.links.index.str.contains(r"NG boiler", regex=True)]
    co2_liq_links  = n.links.index[n.links.index.str.contains(r"CO2 Liq seq", regex=True)]
    biochar_links  = n.links.index[n.links.index.str.contains(r"biochar sequestration", regex=True)]
    rfnbos_links   = list(n.links.index[n.links.carrier.eq("rfnbos_grid_import")])

    sale_links_by_product = {}
    if "is_product_sale" in n.links.columns:
        mask = n.links["is_product_sale"].fillna(False).astype(bool)
        sale = n.links.loc[mask].dropna(subset=["carrier"])
        if not sale.empty:
            sale_links_by_product = sale.groupby("carrier").apply(lambda df: list(df.index)).to_dict()

    # Patch capacity factors
    for g in solar_gens:
        n.generators_t.p_max_pu[g] = CF_solar.reindex(n.snapshots)
    for g in wind_gens:
        n.generators_t.p_max_pu[g] = CF_wind.reindex(n.snapshots)

    # Patch electricity / gas prices
    for lk in dk1_buy_links:
        n.links_t.marginal_cost[lk] = el_price.reindex(n.snapshots)
    for lk in dk1_sell_links:
        n.links_t.marginal_cost[lk] = el_grid_sell_price.reindex(n.snapshots)
    for lk in dk1_NG_links:
        n.links_t.marginal_cost[lk] = NG_price.reindex(n.snapshots)

    # Patch product sale prices
    for lk in sale_links_by_product.get("CH4", []):
        n.links_t.marginal_cost[lk] = p_CH4.reindex(n.snapshots)

    # Patch RFNBO constraint
    for lk in rfnbos_links:
        n.links_t.p_max_pu[lk] = p_max_pu_rfnbos.reindex(n.snapshots).astype(float)

    # Patch credits (CO2-cost dependent, not year-dependent per se)
    co2_credits = -1 * c.n_options.at["CO2 Liq credits", "enable"] * float(c.n_options.at["CO2 Liq credits", "efficiency"]) * pd.Series(float(CO2_cost), index=n.snapshots)
    for lk in co2_liq_links:
        n.links_t.marginal_cost[lk] = co2_credits

    biochar_credits = -1 * c.n_options.at["biochar credits", "enable"] * pd.Series(float(CO2_cost), index=n.snapshots)
    for lk in biochar_links:
        n.links_t.marginal_cost[lk] = biochar_credits


def create_scenarios(n, scenarios, CO2_cost_s, CO2_cost_ref_year_s, n_flags_OK, tech_costs):
    # Guard: do not allow scenario expansion twice
    if isinstance(n.buses.index, pd.MultiIndex) and "scenario" in n.buses.index.names:
        raise RuntimeError(
            "Network already has scenarios set (buses index has 'scenario' level). "
            "Do not call n.set_scenarios twice."
        )

    checked_scenarios, CO2_cost_s, CO2_cost_ref_year_s = scenarios_check(scenarios=scenarios, CO2_cost_s=CO2_cost_s , CO2_cost_ref_year_s = CO2_cost_ref_year_s, a = 'stop')

    # Identify components BEFORE adding scenarios
    solar_gens = n.generators.index[n.generators.index.str.contains("solar", regex=True)]
    wind_gens  = n.generators.index[n.generators.index.str.contains("wind", regex=True)]

    dk1_buy_links  = n.links.index[n.links.index.str.contains(r"DK1_to_", regex=True)]
    dk1_sell_links = n.links.index[n.links.index.str.contains(r"_to_DK1", regex=True)]
    dk1_NG_links   = n.links.index[n.links.index.str.contains(r"NG boiler", regex=True)]
    co2_liq_links  = n.links.index[n.links.index.str.contains(r"CO2 Liq seq", regex=True)]
    biochar_links  = n.links.index[n.links.index.str.contains(r"biochar sequestration", regex=True)]
    vent_links     = [l for l in ("CO2 sep to atm",) if l in n.links.index]
    dh_links       = [l for l in ("DH_to_DH_grid",) if l in n.links.index]

    # Identify sales links
    sale_links_by_product = {}

    if "is_product_sale" in n.links.columns:
        mask = n.links["is_product_sale"].fillna(False).astype(bool)
        sale = n.links.loc[mask]

        if not sale.empty:
            # carrier might be missing for some links; drop those
            sale = sale.dropna(subset=["carrier"])
            sale_links_by_product = sale.groupby("carrier").apply(lambda df: list(df.index)).to_dict()

    # find RFNBOS links
    rfnbos_links = list(n.links.index[n.links.carrier.eq("rfnbos_grid_import")])

    # Set scenarios (broadcast component tables)
    n.set_scenarios(scenarios)

    for s in n.scenarios:
        CF_wind, CF_solar, el_price, el_grid_sell_price, NG_price, p_max_pu_rfnbos, p_CH4, inputs_s = \
            create_inputs_per_scenario(n, s, tech_costs, CO2_cost_s, CO2_cost_ref_year_s)
        co2_cost_s = float(inputs_s["CO2 cost"])     # from CO2_cost_s, or the soft-linked horizon

        # Solar / wind CFs
        for g in solar_gens:
            n.generators_t.p_max_pu.loc[:, (s, g)] = CF_solar.reindex(n.snapshots)
        for g in wind_gens:
            n.generators_t.p_max_pu.loc[:, (s, g)] = CF_wind.reindex(n.snapshots)

        # purchasing links - prices
        for lk in dk1_buy_links:
            n.links_t.marginal_cost.loc[:, (s, lk)] = el_price.reindex(n.snapshots)
        for lk in dk1_sell_links:
            n.links_t.marginal_cost.loc[:, (s, lk)] = el_grid_sell_price.reindex(n.snapshots)
        for lk in dk1_NG_links:
            n.links_t.marginal_cost.loc[:, (s, lk)] = NG_price.reindex(n.snapshots)

        # selling links - prices of this scenario, premiums included (price mode).
        # Sale links are grouped by product (bioCH4, eCH4, H2, Methanol).
        for product, links in sale_links_by_product.items():
            price = product_sale_price(product, inputs_s, tech_costs, c.n_options, n.snapshots)
            for lk in links:
                n.links_t.marginal_cost.loc[:, (s, lk)] = price

        # CO2 vented to the atmosphere (PyPSA-Eur soft-link, co2_tax_vent)
        if (inputs_s.get("pypsa_eur_link") or {}).get("co2_tax_vent"):
            for lk in vent_links:
                n.links_t.marginal_cost.loc[:, (s, lk)] = pd.Series(co2_cost_s, index=n.snapshots)

        # district heating sale (PyPSA-Eur soft-link): price and demand shape of this horizon
        if "DH_price_ts" in inputs_s:
            for lk in dh_links:
                n.links_t.marginal_cost.loc[:, (s, lk)] = -inputs_s["DH_price_ts"].reindex(n.snapshots)
                dh = inputs_s["DH_external_demand"]["DH demand MWh"].reindex(n.snapshots)
                n.links_t.p_max_pu.loc[:, (s, lk)] = dh / dh.max() if dh.max() > 0 else dh * 0.0

        # RFNBO constraint
        for lk in rfnbos_links:
            n.links_t.p_max_pu.loc[:, (s, lk)] = p_max_pu_rfnbos.reindex(n.snapshots)

        # Credits
        co2_credits = -1 * c.n_options.at["CO2 Liq credits", "enable"] * float(c.n_options.at["CO2 Liq credits", "efficiency"]) * pd.Series(co2_cost_s, index=n.snapshots)
        for lk in co2_liq_links:
            n.links_t.marginal_cost.loc[:, (s, lk)] = co2_credits

        biochar_credits = -1 * c.n_options.at["biochar credits", "enable"] * pd.Series(co2_cost_s, index=n.snapshots)
        for lk in biochar_links:
            n.links_t.marginal_cost.loc[:, (s, lk)] = biochar_credits


