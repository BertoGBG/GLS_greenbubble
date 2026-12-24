# SPDX-License-Identifier: MIT
"""Snakemake wrapper: generate analysis plots and CSV exports (run_plot_and_export).

Touches output .done marker on successful completion.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

import pickle
import pypsa
from scripts.helpers import (
    create_folder_if_not_exists, zero_small_capacities,
    tighten_negligible_capacities, unscale_stochastic_duals, load_run_config, apply_run_config_overrides,
    reallocate_grid_connection_capex, reallocate_shared_capacity_capex,
)
from scripts.plots import run_plot_and_export
from scripts import config as c

n = pypsa.Network(snakemake.input.network)

results_folder = str(Path(snakemake.input.network).parent.parent)

# Describe this network using the config that actually produced it (recorded
# in networks/config_run.yaml at solve time), not the live config.yaml/
# n_config.yaml -- which may have changed since if this rule is rerun on its
# own (see docs/issue #14: individual-rule reruns picking up config drift).
# No-op fallback to live config if no config_run.yaml is found.
c = apply_run_config_overrides(c, load_run_config(results_folder))

# Clean solver-noise artifacts in-memory before any analysis.
# The .nc on disk is never touched — this mirrors the pypsa-eur brownfield
# capacity_threshold approach (add_brownfield.py) for single-period networks.
_zero_th = float(c.optimization.get("zero_threshold_MW", 0.0))
zero_small_capacities(n, _zero_th)

# Free and loop_tol-cost connectors have arbitrary sizes in an interior-point
# solution; report them at the flow they carry (in-memory only).
tighten_negligible_capacities(n)

# Stochastic duals are probability-weighted; restore per-scenario prices.
unscale_stochastic_duals(n)

# Reallocate the shared grid-connection link's capex onto the individual
# import/export links it represents, for per-agent reporting -- no-op unless
# this network actually used the consolidated grid-connection design (see
# build_network()'s grid-connection consolidation step). In-memory only, .nc
# on disk untouched, same as zero_small_capacities above.
reallocate_grid_connection_capex(n)
reallocate_shared_capacity_capex(n)

with open(snakemake.input.comp_alloc, "rb") as fh:
    _alloc_payload = pickle.load(fh)
if isinstance(_alloc_payload, dict) and "allocation" in _alloc_payload:
    network_comp_allocation = _alloc_payload["allocation"]
    comp_tech_map    = _alloc_payload.get("tech_mapping", {})
    tech_costs_used  = _alloc_payload.get("tech_costs_used", None)
else:
    network_comp_allocation = _alloc_payload  # backward compat
    comp_tech_map   = {}
    tech_costs_used = None

# Wait-and-see networks, exported next to the stochastic one by the solve rule,
# for the SP vs WS capacity comparison. Cleaned the same way as the main network.
scenarios, networks_dict = None, None
if c.stochastic["stochastic"] and c.stochastic["EVPI"]:
    scenarios = c.stochastic["scenarios"]
    stem = Path(snakemake.input.network).name.removesuffix("_OPT.nc")
    networks_dict = {}
    for year in scenarios:
        ws_path = Path(snakemake.input.network).with_name(f"{stem}_WS_{year}_OPT.nc")
        if not ws_path.exists():
            print(f"[plot] wait-and-see network missing, SP vs WS comparison skipped: {ws_path}")
            scenarios, networks_dict = None, None
            break
        n_ws = pypsa.Network(ws_path)
        zero_small_capacities(n_ws, _zero_th)
        tighten_negligible_capacities(n_ws)
        reallocate_grid_connection_capex(n_ws)
        reallocate_shared_capacity_capex(n_ws)
        networks_dict[year] = n_ws

plot_folder    = create_folder_if_not_exists(results_folder, "plots")
csv_folder     = create_folder_if_not_exists(results_folder, "csv")

run_plot_and_export(
    n                       = n,
    c                       = c,
    csv_folder              = csv_folder,
    plot_folder             = plot_folder,
    items                   = c.items,
    bus_list_mp             = c.bus_list_mp,
    network_comp_allocation = network_comp_allocation,
    comp_tech_map           = comp_tech_map,
    tech_costs_used         = tech_costs_used,
    scenarios               = scenarios,
    networks_dict           = networks_dict,
)

# Site map of the internal networks (one panel per carrier)
if (c.site or {}).get("networks"):
    from scripts.site_layout import agent_positions, build_layout
    from scripts.site_plot import plot_site, plot_site_map
    _layout = build_layout(c.site, c.latitude, c.longitude)
    _agents = agent_positions(c.site, _layout)
    _stem = Path(snakemake.input.network).name.removesuffix("_OPT.nc")
    for _fn, _suffix in ((plot_site_map, "site_map"), (plot_site, "site_networks")):
        _path = _fn(n, _layout, _agents, Path(plot_folder) / f"{_stem}_{_suffix}.png")
        if _path:
            print(f"[plot] {_suffix}: {_path}")

Path(snakemake.output.done).touch()
