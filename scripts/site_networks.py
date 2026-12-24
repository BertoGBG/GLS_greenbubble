"""Internal carrier networks between plant nodes (H2, CO2, heat, ...).

Follows PyPSA-Eur (``build_transmission_topology``, ``lossy_bidirectional_links``,
``add_lossy_bidirectional_link_constraints``):

- candidate corridors between node positions: the complete graph, the Delaunay
  triangulation, or the Gabriel graph plus the shortest Delaunay edges up to a
  minimum degree;
- one pipe per corridor, modelled as a forward link and a ``-reversed`` link.
  The reversed link carries no capital cost and its capacity equals the
  forward one (``bidirectional_sync``). Efficiency is
  ``(1 - loss_per_km) ** length``; a pumping or compression term draws
  electricity at the sending node (``bus2``), per MWh and km.

Pipe cost has a part per MW per km (on ``p_nom``) and a fixed part per km. The
fixed part needs a binary build decision per corridor (MILP). It is handled in
two steps: step 1 solves the MILP to choose the corridors; step 2 keeps only
the chosen corridors and solves the LP with the costs per MW per km, so duals
stay available.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, KDTree

from scripts.site_layout import EARTH_RADIUS_KM, distance_km

REVERSED = "-reversed"


def _planar(layout: pd.DataFrame) -> np.ndarray:
    lat0 = float(layout["y"].mean())
    return np.column_stack([np.radians(layout["x"]) * EARTH_RADIUS_KM * np.cos(np.radians(lat0)),
                            np.radians(layout["y"]) * EARTH_RADIUS_KM])


def _delaunay_edges(xy: np.ndarray) -> np.ndarray:
    if len(xy) <= 3:
        return np.column_stack(np.triu_indices(len(xy), k=1))
    tri = Delaunay(xy, qhull_options="QJ").simplices
    e = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]])
    return np.unique(np.sort(e, axis=1), axis=0)


def candidate_corridors(layout: pd.DataFrame, nodes, method: str = "complete", min_degree: int = 1,
                        detour_factor: float = 1.0) -> pd.DataFrame:
    """Candidate corridors between ``nodes`` (positions in ``layout``).

    ``method``: ``complete`` (all pairs), ``delaunay``, or ``gabriel`` (Gabriel
    graph plus the shortest Delaunay edges until each node has ``min_degree``
    edges; the PyPSA-Eur rule). Returns columns ``bus0, bus1, length`` (km,
    route length) with index ``"bus0 -> bus1"``.
    """
    nodes = list(dict.fromkeys(nodes))
    if len(nodes) < 2:
        return pd.DataFrame(columns=["bus0", "bus1", "length"])
    sub = layout.loc[nodes]
    if method == "complete":
        edges = np.column_stack(np.triu_indices(len(nodes), k=1))
    elif method in ("delaunay", "gabriel"):
        xy = _planar(sub)
        edges = _delaunay_edges(xy)
        if method == "gabriel":
            mid = xy[edges].mean(axis=1)
            radius = np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1) / 2
            keep = KDTree(xy).query(mid)[0] >= radius * (1 - 1e-9)
            degree = np.bincount(edges[keep].ravel(), minlength=len(xy))
            for k in np.argsort(2 * radius):
                i, j = edges[k]
                if not keep[k] and (degree[i] < min_degree or degree[j] < min_degree):
                    keep[k] = True
                    degree[[i, j]] += 1
            edges = edges[keep]
    else:
        raise ValueError(f"corridor method must be complete, delaunay or gabriel, got {method!r}")
    out = pd.DataFrame({"bus0": [nodes[i] for i in edges[:, 0]], "bus1": [nodes[j] for j in edges[:, 1]]})
    out["length"] = [distance_km(layout, a, b, detour_factor) for a, b in zip(out.bus0, out.bus1)]
    out.index = out.bus0 + " -> " + out.bus1
    return out


def add_pipes(n, corridors: pd.DataFrame, carrier: str, cost_per_MW_km: float, lifetime: float,
              fixed_cost_per_km: float = 0.0, loss_per_km: float = 0.0, el_per_MWh_km: float = 0.0,
              bus_carrier: str | None = None, el_carrier: str = "El") -> pd.Index:
    """Add one pipe per corridor as a forward and a reversed link; returns the forward link names.

    Buses are ``"{node} {bus_carrier}"`` (default ``carrier``); the pumping or
    compression electricity is drawn at ``"{sending node} {el_carrier}"``. Annualised
    costs: ``cost_per_MW_km`` (EUR/MW/km/year) and ``fixed_cost_per_km``
    (EUR/km/year, stored as ``fixed_cost`` and used only in step 1).
    """
    bus_carrier = bus_carrier or carrier
    link_carrier = f"{carrier} pipe"
    if link_carrier not in n.carriers.index:
        n.add("Carrier", link_carrier)
    fwd = pd.Index([f"{link_carrier} {i}" for i in corridors.index])
    for name, (_, c) in zip(fwd, corridors.iterrows()):
        eff = (1 - loss_per_km) ** c.length
        for a, b, rev in ((c.bus0, c.bus1, False), (c.bus1, c.bus0, True)):
            kw = dict(bus0=f"{a} {bus_carrier}", bus1=f"{b} {bus_carrier}", carrier=link_carrier,
                      p_nom_extendable=True, efficiency=eff, lifetime=lifetime,
                      length=c.length, capital_cost=0.0 if rev else cost_per_MW_km * c.length)
            if el_per_MWh_km:
                kw.update(bus2=f"{a} {el_carrier}", efficiency2=-el_per_MWh_km * c.length)
            n.add("Link", name + (REVERSED if rev else ""), **kw)
    n.links.loc[fwd, "fixed_cost"] = fixed_cost_per_km * corridors["length"].values
    n.links.loc[fwd + REVERSED, "fixed_cost"] = 0.0
    n.links["reversed"] = n.links.index.str.endswith(REVERSED)
    return fwd


def pipe_links(n, extendable_only: bool = True) -> tuple[pd.Index, pd.Index]:
    """Forward and reversed pipe links (those with a ``-reversed`` twin)."""
    rev = n.links.index[n.links.index.str.endswith(REVERSED)]
    if extendable_only:
        rev = rev[n.links.loc[rev, "p_nom_extendable"].astype(bool)]
    fwd = rev.str.replace(REVERSED, "", regex=False)
    keep = fwd.isin(n.links.index)
    return fwd[keep], rev[keep]


def add_bidirectional_sync(n) -> None:
    """Reversed pipe capacity equals forward capacity (PyPSA-Eur ``Link-bidirectional_sync``)."""
    fwd, rev = pipe_links(n)
    if fwd.empty:
        return
    p = n.model["Link-p_nom"]
    lhs = p.loc[rev].sub(p.loc[fwd], join="override")
    n.model.add_constraints(lhs == 0, name="pipe__bidirectional_sync")


def add_corridor_build_binaries(n, big_m: float) -> None:
    """Step 1: binary build decision per pipe with a fixed cost.

    ``p_nom <= big_m * build`` and ``fixed_cost * build`` added to the objective.
    """
    if "fixed_cost" not in n.links:
        return
    fwd, _ = pipe_links(n)
    fwd = fwd[n.links.loc[fwd, "fixed_cost"].fillna(0).values > 0]
    if fwd.empty:
        return
    import xarray as xr
    m = n.model
    coord = pd.Index(fwd, name="pipe")
    build = m.add_variables(binary=True, coords=[coord], name="pipe_build")
    p = m["Link-p_nom"].loc[fwd].rename({"name": "pipe"}).assign_coords(pipe=coord)
    m.add_constraints(p - big_m * build <= 0, name="pipe__build_if_used")
    cost = xr.DataArray(n.links.loc[fwd, "fixed_cost"].values, coords=[coord])
    m.objective = m.objective + (cost * build).sum()


def built_pipes(n, tol: float = 1e-3) -> pd.Index:
    """Forward pipe links with an optimised capacity above ``tol``."""
    fwd, _ = pipe_links(n, extendable_only=False)
    return fwd[n.links.loc[fwd, "p_nom_opt"].values > tol]


def keep_only(n, chosen) -> pd.Index:
    """Step 2: remove the pipes (both directions) not in ``chosen``; returns the removed forward names."""
    fwd, _ = pipe_links(n, extendable_only=False)
    drop = fwd.difference(pd.Index(chosen))
    if len(drop):
        n.remove("Link", drop.append(drop + REVERSED))
    return drop
