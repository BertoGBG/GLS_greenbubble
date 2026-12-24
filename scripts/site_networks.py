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


def link_table(n) -> pd.DataFrame:
    """Static links with one row per name (the first scenario of a stochastic network)."""
    links = n.links
    if isinstance(links.index, pd.MultiIndex):
        links = links.xs(links.index.get_level_values(0)[0], level=0)
    return links


def set_link_attr(n, names, col: str, value) -> None:
    """Set a static link attribute for ``names`` (in every scenario of a stochastic network)."""
    names = pd.Index(names)
    if isinstance(n.links.index, pd.MultiIndex):
        n.links.loc[n.links.index.get_level_values(-1).isin(names), col] = value
    else:
        n.links.loc[names, col] = value


def pipe_links(n, extendable_only: bool = True) -> tuple[pd.Index, pd.Index]:
    """Forward and reversed pipe links (those with a ``-reversed`` twin)."""
    links = link_table(n)
    rev = links.index[links.index.str.endswith(REVERSED)]
    if extendable_only:
        rev = rev[links.loc[rev, "p_nom_extendable"].astype(bool)]
    fwd = rev.str.replace(REVERSED, "", regex=False)
    keep = fwd.isin(links.index)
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
    links = link_table(n)
    if "fixed_cost" not in links:
        return
    fwd, _ = pipe_links(n)
    fwd = fwd[links.loc[fwd, "fixed_cost"].fillna(0).values > 0]
    if fwd.empty:
        return
    import xarray as xr
    m = n.model
    coord = pd.Index(fwd, name="pipe")
    build = m.add_variables(binary=True, coords=[coord], name="pipe_build")
    p = m["Link-p_nom"].loc[fwd].rename({"name": "pipe"}).assign_coords(pipe=coord)
    m.add_constraints(p - big_m * build <= 0, name="pipe__build_if_used")
    cost = xr.DataArray(links.loc[fwd, "fixed_cost"].values, coords=[coord])
    m.objective = m.objective + (cost * build).sum()


def built_pipes(n, tol: float = 1e-3) -> pd.Index:
    """Forward pipe links with an optimised capacity above ``tol``."""
    fwd, _ = pipe_links(n, extendable_only=False)
    return fwd[link_table(n).loc[fwd, "p_nom_opt"].values > tol]


def keep_only(n, chosen) -> pd.Index:
    """Step 2: remove the pipes (both directions) not in ``chosen``; returns the removed forward names."""
    fwd, _ = pipe_links(n, extendable_only=False)
    drop = fwd.difference(pd.Index(chosen))
    if len(drop):
        n.remove("Link", drop.append(drop + REVERSED))
    return drop


# ── Placing a built single-site network on the site layout ──────────────────

COMPONENTS = ("links", "generators", "loads", "stores", "storage_units")


def owners(network_comp_allocation: dict) -> tuple[dict, dict]:
    """``({component name: agent}, {bus name: agent})`` from ``network.network_comp_allocation``."""
    comp, bus = {}, {}
    for agent, d in (network_comp_allocation or {}).items():
        for kind in COMPONENTS:
            for name in d.get(kind, []) or []:
                comp.setdefault(name, agent)
        for name in d.get("buses", []) or []:
            bus.setdefault(name, agent)
    return comp, bus


def _attached(n, bus: str) -> list[tuple[str, str, str]]:
    """``(component table, name, bus column)`` of everything connected to ``bus``."""
    out = []
    for kind in COMPONENTS:
        df = getattr(n, kind)
        for col in [c for c in df.columns if c.startswith("bus")]:
            out += [(kind, name, col) for name in df.index[df[col].astype(str) == bus]]
    return out


def split_hub(n, hub: str, label: str, layout: pd.DataFrame, agents: dict, comp_owner: dict,
              bus_owner: dict, local_agent: str = "symbiosis") -> dict[str, str]:
    """Replace ``hub`` with one bus ``"{position} {label}"`` per agent position.

    Each component on the hub moves to the bus of its owner's position. A
    component owned by ``local_agent`` (the hub pipe of the single-site model)
    moves to the position of the agent that owns its other bus, and loses its
    capital cost: the site network now carries that cost. Returns
    ``{component: position}``.
    """
    if hub not in n.buses.index:
        return {}
    carrier = n.buses.at[hub, "carrier"]
    unit = n.buses.at[hub, "unit"] if "unit" in n.buses else None
    placed, missing = {}, {}
    for kind, name, col in _attached(n, hub):
        agent = comp_owner.get(name)
        if agent == local_agent:
            other = [n.links.at[name, c] for c in n.links.columns if c.startswith("bus") and c != col
                     and isinstance(n.links.at[name, c], str) and n.links.at[name, c] in n.buses.index] if kind == "links" else []
            agent = next((bus_owner.get(b) for b in other if bus_owner.get(b) not in (None, local_agent)), None)
            if kind == "links" and agent is not None:
                n.links.at[name, "capital_cost"] = 0.0
        pos = agents.get(agent)
        if pos is None:
            missing[name] = agent
            continue
        bus = f"{pos} {label}"
        if bus not in n.buses.index:
            n.add("Bus", bus, carrier=carrier, x=layout.at[pos, "x"], y=layout.at[pos, "y"], location=pos,
                  **({"unit": unit} if unit is not None else {}))
        getattr(n, kind).at[name, col] = bus
        placed[name] = pos
    if missing:
        raise ValueError(f"cannot place components on hub {hub!r}: owners without a site position {missing}; "
                         f"add them to site.agents")
    if not _attached(n, hub):
        n.remove("Bus", hub)
    return placed


def pipe_costs(tech_costs: pd.DataFrame, spec: dict) -> tuple[float, float]:
    """``(cost per MW per km, fixed cost per km)``, annualised, from the technology row and the split.

    The linear cost ``c`` (EUR/MW/km/year) is kept exact at ``reference_capacity_MW``:
    fixed per km = ``fixed_share * c * reference``, per MW per km = ``(1 - fixed_share) * c``.
    """
    c = float(tech_costs.at[spec["cost"], "fixed"])
    share = float(spec.get("fixed_share", 0.0))
    if not 0 <= share < 1:
        raise ValueError("site network fixed_share must be in [0, 1)")
    return (1 - share) * c, share * c * float(spec.get("reference_capacity_MW", 0.0))


def build_site_networks(n, tech_costs: pd.DataFrame, site: dict, layout: pd.DataFrame) -> dict:
    """Split the hubs listed in ``site.networks`` and connect the positions with pipes. Returns a summary."""
    from scripts.site_layout import agent_positions
    agents = agent_positions(site, layout)
    comp_owner, bus_owner = owners(getattr(n, "network_comp_allocation", {}))
    summary = {}
    for label, spec in (site.get("networks") or {}).items():
        placed = split_hub(n, spec["hub"], label, layout, agents, comp_owner, bus_owner)
        nodes = sorted(set(placed.values()))
        if len(nodes) < 2:
            summary[label] = {"positions": nodes, "pipes": 0}
            continue
        corr = candidate_corridors(layout, nodes, spec.get("corridors", "complete"), int(spec.get("min_degree", 1)),
                                   float(site.get("detour_factor", 1.0)))
        per_mw_km, fixed_km = pipe_costs(tech_costs, spec)
        fwd = add_pipes(n, corr, label, cost_per_MW_km=per_mw_km, lifetime=float(tech_costs.at[spec["cost"], "lifetime"]),
                        fixed_cost_per_km=fixed_km, loss_per_km=float(spec.get("loss_per_km", 0.0)),
                        el_per_MWh_km=float(spec.get("el_per_MWh_km", 0.0)))
        n.links.loc[fwd.append(fwd + REVERSED), "p_nom_max"] = float(spec.get("max_capacity_MW", 1e4))
        summary[label] = {"positions": nodes, "pipes": len(fwd)}
    return summary


def has_fixed_cost_pipes(n) -> bool:
    links = link_table(n)
    return "fixed_cost" in links and bool((links["fixed_cost"].fillna(0) > 0).any())


def pipe_big_m(n) -> float:
    fwd, _ = pipe_links(n)
    return float(link_table(n).loc[fwd, "p_nom_max"].replace(np.inf, np.nan).max()) if len(fwd) else 0.0


def pipe_fixed_cost(n, names) -> float:
    return float(link_table(n).loc[pd.Index(names), "fixed_cost"].sum()) if len(names) else 0.0
