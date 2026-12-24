"""Site layout and internal networks: layout, corridors, pipes, two-step fixed cost."""
import logging

import numpy as np
import pandas as pd
import pypsa
import pytest

from scripts.site_layout import agent_positions, build_layout, distance_matrix, grid_positions, read_positions
from scripts.site_networks import (REVERSED, add_bidirectional_sync, add_corridor_build_binaries, add_pipes,
                                   built_pipes, candidate_corridors, keep_only)

logging.disable(logging.WARNING)
LAT, LON = 56.566, 9.033
SITE = {"layout": "grid", "n_side": 4, "spacing_km": 0.6, "edge_positions": {"POC": [-1.2, 0], "RE": [1.2, 0]},
        "detour_factor": 1.5, "agents": {"biogas": "P00", "renewables": "RE"}}


def test_grid_and_edges():
    lay = build_layout(SITE, LAT, LON)
    assert len(lay) == 18 and {"POC", "RE"} <= set(lay.index)
    assert lay.loc["P00", "dx_km"] == pytest.approx(-0.9) and lay.loc["P15", "dy_km"] == pytest.approx(0.9)
    d = distance_matrix(lay)
    assert d.loc["P00", "P01"] == pytest.approx(0.6, rel=1e-3)               # spacing, straight line
    assert d.loc["P00", "P15"] == pytest.approx(1.8 * np.sqrt(2), rel=1e-3)
    assert distance_matrix(lay, 1.5).loc["P00", "P01"] == pytest.approx(0.9, rel=1e-3)


def test_layout_errors(tmp_path):
    with pytest.raises(ValueError, match="positions not in the layout"):
        agent_positions({"agents": {"meoh": "P99"}}, build_layout(SITE, LAT, LON))
    with pytest.raises(ValueError, match="same names"):
        build_layout({**SITE, "edge_positions": {"P00": [0, 0]}}, LAT, LON)
    f = tmp_path / "pos.csv"
    f.write_text("name,dx_km,dy_km\nA,0,0\nB,1,0\n")
    assert list(read_positions(f).index) == ["A", "B"]
    f.write_text("name,dx_km,dy_km\nA,0,0\nA,1,0\n")
    with pytest.raises(ValueError, match="duplicate"):
        read_positions(f)


def test_corridor_methods():
    lay = build_layout({**SITE, "edge_positions": {}}, LAT, LON)
    nodes = lay.index
    assert len(candidate_corridors(lay, nodes, "complete")) == 120
    dl = candidate_corridors(lay, nodes, "delaunay")
    gb = candidate_corridors(lay, nodes, "gabriel", min_degree=1)
    assert len(gb) <= len(dl) < 120
    assert set(gb.index) <= set(dl.index)
    assert (gb.length > 0).all()


def _toy(method, fixed_cost, cost):
    """30 MW H2 source at P00, four consumers (prototype case)."""
    lay = build_layout({**SITE, "edge_positions": {}}, LAT, LON)
    n = pypsa.Network()
    n.set_snapshots(range(4))
    for b, r in lay.iterrows():
        n.add("Bus", f"{b} H2", x=r.x, y=r.y, carrier="H2", location=b)
    n.add("Generator", "src", bus="P00 H2", p_nom=30, marginal_cost=50)
    for b, p in {"P05": 8, "P10": 8, "P15": 8, "P03": 6}.items():
        n.add("Load", f"{b} demand", bus=f"{b} H2", p_set=p)
    corr = candidate_corridors(lay, lay.index, method, detour_factor=1.5)
    add_pipes(n, corr, "H2", cost_per_MW_km=cost, lifetime=40, fixed_cost_per_km=fixed_cost)
    return n


def _solve(n, binaries):
    def extra(n, sns):
        add_bidirectional_sync(n)
        if binaries:
            add_corridor_build_binaries(n, big_m=30)
    n.optimize(solver_name="gurobi", extra_functionality=extra, solver_options={"OutputFlag": 0, "MIPGap": 1e-6})
    return n


def test_linear_cost_complete_graph_gives_star():
    n = _solve(_toy("complete", 0, 3000), binaries=False)
    b = built_pipes(n)
    assert len(b) == 4 and n.links.loc[b, "length"].sum() == pytest.approx(10.34, abs=0.01)
    fwd = b; rev = b + REVERSED
    assert np.allclose(n.links.loc[fwd, "p_nom_opt"].values, n.links.loc[rev, "p_nom_opt"].values)


def test_two_step_fixed_cost_tree():
    n1 = _solve(_toy("complete", 60000, 1000), binaries=True)          # step 1: MILP chooses corridors
    chosen = built_pipes(n1)
    assert len(chosen) == 5 and n1.links.loc[chosen, "length"].sum() == pytest.approx(5.62, abs=0.01)
    n2 = _toy("complete", 60000, 1000)                                  # step 2: LP on the chosen corridors
    keep_only(n2, chosen)
    n2 = _solve(n2, binaries=False)
    assert set(built_pipes(n2)) == set(chosen)
    assert "pipe_build" not in n2.model.variables and "pipe_build" in n1.model.variables
    assert n2.links.loc[chosen, "p_nom_opt"].max() == pytest.approx(30, abs=1e-6)


def test_lossy_pipe_with_pumping():
    lay = build_layout({**SITE, "edge_positions": {}}, LAT, LON)
    n = pypsa.Network()
    n.set_snapshots(range(2))
    for b in ("P00", "P03"):
        n.add("Bus", f"{b} Heat", carrier="Heat", location=b)
        n.add("Bus", f"{b} El", carrier="El", location=b)
        n.add("Generator", f"{b} el", bus=f"{b} El", p_nom=100, marginal_cost=10)
    n.add("Generator", "heat src", bus="P00 Heat", p_nom=100, marginal_cost=5)
    n.add("Load", "heat dem", bus="P03 Heat", p_set=10)
    corr = candidate_corridors(lay, ["P00", "P03"], "complete", detour_factor=1.5)
    add_pipes(n, corr, "Heat", cost_per_MW_km=100, lifetime=40, loss_per_km=0.004, el_per_MWh_km=0.002)
    _solve(n, binaries=False)
    L = corr.length.iloc[0]
    link = "Heat pipe P00 -> P03"
    sent = float(n.links_t.p0[link].sum())
    assert -float(n.links_t.p1[link].sum()) == pytest.approx(sent * (1 - 0.004) ** L)
    assert float(n.links_t.p2[link].sum()) == pytest.approx(sent * 0.002 * L)            # pumping at the sender
    assert n.links.at[link + REVERSED, "capital_cost"] == 0
