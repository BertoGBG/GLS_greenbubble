"""Shared reactor capacity: operating modes of one reactor share one capacity, paid once."""
import logging

import pandas as pd
import pypsa
import pytest

from scripts.helpers import (add_shared_capacity_constraints, export_all_duals, load_duals,
                             reallocate_shared_capacity_capex)
from scripts.prepare_network import consolidate_shared_capacity

logging.disable(logging.WARNING)

INV_BG, INV_CO2 = 1552.0, 1216.3          # EUR/kW_H2, technology data
K_CO2 = INV_CO2 / INV_BG                    # reactor use per MW H2 in CO2 mode
CC_BG = 100.0                               # annualised capital cost of the reactor, EUR/MW
GROUPS = {"biomethanation": ["bm", "bm CO2"]}
TECH_COSTS = pd.DataFrame({"investment": [INV_BG, INV_CO2]}, index=["bm", "bm CO2"])
SOLVER = dict(solver_name="highs", solver_options={"output_flag": False})


def _network(bg_demand, co2_demand):
    """Two modes on H2; each mode feeds its own product load."""
    n = pypsa.Network()
    n.set_snapshots(range(len(bg_demand)))
    for b in ("H2", "biogas", "CO2", "CH4 bg", "CH4 co2"):
        n.add("Bus", b)
    for b in ("H2", "biogas", "CO2"):
        n.add("Generator", f"{b} supply", bus=b, p_nom=1e3, marginal_cost=1.0)
    n.add("Load", "bg product", bus="CH4 bg", p_set=bg_demand)
    n.add("Load", "co2 product", bus="CH4 co2", p_set=co2_demand)
    n.add("Link", "bm", bus0="H2", bus1="biogas", bus2="CH4 bg", efficiency=-1.1444,
          efficiency2=1.9673, p_nom_extendable=True, capital_cost=CC_BG)
    n.add("Link", "bm CO2", bus0="H2", bus1="CO2", bus2="CH4 co2", efficiency=-0.165,
          efficiency2=0.8229, p_nom_extendable=True, capital_cost=CC_BG * K_CO2)
    return n


def _solve(n, **kw):
    n.optimize(extra_functionality=lambda n, s: add_shared_capacity_constraints(n, n.model, **kw), **SOLVER)
    return n


def _reactor_use(n):
    return n.links_t.p0["bm"] + K_CO2 * n.links_t.p0["bm CO2"]


def test_k_follows_the_build_capital_costs():
    """k is the ratio of the modes' own capital costs, not the investment table."""
    n = _network([1, 0], [0, 1])
    n.links.loc["bm CO2", "capital_cost"] = CC_BG * 0.6
    spec = consolidate_shared_capacity(n, TECH_COSTS, GROUPS)["biomethanation"]
    assert spec["use"]["bm CO2"] == pytest.approx(0.6)


def test_consolidation_sets_payer_and_factors():
    n = _network([1, 0], [0, 1])
    spec = consolidate_shared_capacity(n, TECH_COSTS, GROUPS)["biomethanation"]
    assert spec["payer"] == "bm"
    assert spec["use"]["bm CO2"] == pytest.approx(K_CO2)
    assert n.links.at["bm CO2", "capital_cost"] == 0.0
    assert n.links.at["bm", "capital_cost"] == CC_BG


def test_single_mode_group_is_skipped():
    n = _network([1, 0], [0, 1])
    n.remove("Link", "bm CO2")
    assert consolidate_shared_capacity(n, TECH_COSTS, GROUPS) == {}


def test_alternating_modes_pay_one_reactor():
    bg, co2 = [10 * 1.9673, 0, 0], [0, 0, 10 / K_CO2 * 0.8229]    # 10 MW of reactor in each mode
    separate = _network(bg, co2)
    separate.optimize(**SOLVER)
    shared = _network(bg, co2)
    consolidate_shared_capacity(shared, TECH_COSTS, GROUPS)
    _solve(shared)
    assert shared.links.at["bm", "p_nom_opt"] == pytest.approx(10, rel=1e-6)
    assert shared.links.at["bm CO2", "p_nom_opt"] == pytest.approx(10 / K_CO2, rel=1e-6)
    assert shared.statistics.capex().sum() == pytest.approx(10 * CC_BG, rel=1e-6)
    assert separate.statistics.capex().sum() == pytest.approx(20 * CC_BG, rel=1e-6)


def test_simultaneous_use_is_limited():
    n = _network([10 * 1.9673], [5 / K_CO2 * 0.8229])               # 10 + 5 MW of reactor at once
    consolidate_shared_capacity(n, TECH_COSTS, GROUPS)
    _solve(n)
    assert n.links.at["bm", "p_nom_opt"] == pytest.approx(15, rel=1e-6)
    assert float(_reactor_use(n).max()) <= n.links.at["bm", "p_nom_opt"] * (1 + 1e-6)


def test_stochastic_scenarios_share_the_reactor():
    n = _network([10 * 1.9673, 0], [0, 10 / K_CO2 * 0.8229])
    consolidate_shared_capacity(n, TECH_COSTS, GROUPS)
    n.set_scenarios({"low": 0.5, "high": 0.5})
    n.loads_t.p_set.loc[:, ("high", "co2 product")] *= 2           # 20 MW of reactor in CO2 mode
    _solve(n)
    reactor = n.links.p_nom_opt.xs("bm", level=-1).iloc[0]
    assert reactor == pytest.approx(20, rel=1e-6)
    use = n.links_t.p0.xs("bm", axis=1, level=-1) + K_CO2 * n.links_t.p0.xs("bm CO2", axis=1, level=-1)
    assert float(use.max().max()) <= reactor * (1 + 1e-6)


def test_rolling_horizon_keeps_the_reactor_limit():
    """Fixed capacities alone would let both modes run at full at the same time."""
    n = _network([0, 0], [0, 0])
    consolidate_shared_capacity(n, TECH_COSTS, GROUPS)
    n.links.loc[["bm", "bm CO2"], "p_nom_extendable"] = False
    n.links.loc["bm", "p_nom"] = 10.0
    n.links.loc["bm CO2", "p_nom"] = 10.0 / K_CO2
    # both products are worth a lot: without the rule, both modes run at full
    for load in ("bg product", "co2 product"):
        n.remove("Load", load)
    n.add("Generator", "bg sink", bus="CH4 bg", p_nom=1e3, p_max_pu=0, p_min_pu=-1, marginal_cost=50)
    n.add("Generator", "co2 sink", bus="CH4 co2", p_nom=1e3, p_max_pu=0, p_min_pu=-1, marginal_cost=50)
    n.optimize.optimize_with_rolling_horizon(
        horizon=1, extra_functionality=lambda n, s: add_shared_capacity_constraints(n, n.model, dispatch_only=True),
        **SOLVER)
    assert float(_reactor_use(n).max()) == pytest.approx(10, rel=1e-6)


def test_duals_are_exported(tmp_path):
    n = _network([10 * 1.9673, 0], [0, 10 / K_CO2 * 0.8229])
    consolidate_shared_capacity(n, TECH_COSTS, GROUPS)
    _solve(n)
    names = set(n.model.constraints)
    assert "shared_capacity__biomethanation" in names
    assert "shared_capacity_tie__biomethanation__bm_CO2" in names
    path = tmp_path / "duals.nc"
    export_all_duals(n, path)
    duals = load_duals(path)
    assert "shared_capacity__biomethanation" in duals
    assert duals["shared_capacity__biomethanation"]["dual"].notnull().all()


def test_reporting_splits_reactor_cost_by_use():
    # mode use over the year: 3 MW reactor in biogas mode, 1 MW in CO2 mode (at another hour)
    n = _network([3 * 1.9673, 0], [0, 1 / K_CO2 * 0.8229])
    consolidate_shared_capacity(n, TECH_COSTS, GROUPS)
    _solve(n)
    total = n.statistics.capex().sum()
    reallocate_shared_capacity_capex(n)
    capex = (n.links.capital_cost * n.links.p_nom_opt)
    assert capex[["bm", "bm CO2"]].sum() == pytest.approx(total, rel=1e-6)
    assert capex["bm"] / capex["bm CO2"] == pytest.approx(3.0, rel=1e-6)


def test_reporting_split_in_stochastic_networks():
    # scenario "a" uses CO2 mode, "b" biogas mode; weights 0.25 / 0.75
    n = _network([0, 0], [0, 0])
    consolidate_shared_capacity(n, TECH_COSTS, GROUPS)
    n.set_scenarios({"a": 0.25, "b": 0.75})
    n.loads_t.p_set.loc[:, ("a", "co2 product")] = [4 / K_CO2 * 0.8229, 0]
    n.loads_t.p_set.loc[:, ("b", "bg product")] = [0, 4 * 1.9673]
    _solve(n)
    capex = lambda: (n.links.capital_cost * n.links.p_nom_opt).xs("a", level=0)
    total = capex()[["bm", "bm CO2"]].sum()
    reallocate_shared_capacity_capex(n)
    after = capex()
    assert after[["bm", "bm CO2"]].sum() == pytest.approx(total, rel=1e-6)
    # reactor use: CO2 mode 0.25 * 4, biogas mode 0.75 * 4 -> split 1 : 3
    assert after["bm"] / after["bm CO2"] == pytest.approx(3.0, rel=1e-6)
    both = (n.links.capital_cost * n.links.p_nom_opt)
    assert both.xs("a", level=0)["bm"] == pytest.approx(both.xs("b", level=0)["bm"])


def test_explicit_k_overrides_investment_ratio():
    n = _network([1, 0], [0, 1])
    groups = {"catalytic": {"modes": ["bm", "bm CO2"], "k": {"bm CO2": 0.5}}}
    spec = consolidate_shared_capacity(n, TECH_COSTS, groups)["catalytic"]
    assert spec["use"] == {"bm": 1.0, "bm CO2": 0.5}
    with pytest.raises(ValueError):
        consolidate_shared_capacity(_network([1, 0], [0, 1]), TECH_COSTS,
                                    {"bad": {"modes": ["bm", "bm CO2"], "k": {"bm CO2": 1.5}}})


def test_mode_without_build_cost_needs_explicit_k():
    """An existing-only mode has no build cost to read k from: ask for it in the config."""
    n = _network([1, 0], [0, 1])
    n.links.loc["bm CO2", "p_nom_extendable"] = False
    with pytest.raises(ValueError, match="Set it in config.yaml"):
        consolidate_shared_capacity(n, TECH_COSTS, GROUPS)
    spec = consolidate_shared_capacity(
        n, TECH_COSTS, {"biomethanation": {"modes": ["bm", "bm CO2"], "k": {"bm CO2": K_CO2}}})
    assert spec["biomethanation"]["use"]["bm CO2"] == pytest.approx(K_CO2)
