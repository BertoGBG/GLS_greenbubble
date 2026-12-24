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


def _ensure_bus(n, bus, hub, pos, layout):
    if bus not in n.buses.index:
        kw = {"unit": n.buses.at[hub, "unit"]} if "unit" in n.buses and pd.notna(n.buses.at[hub, "unit"]) else {}
        n.add("Bus", bus, carrier=n.buses.at[hub, "carrier"], x=layout.at[pos, "x"], y=layout.at[pos, "y"],
              location=pos, **kw)


def _bus_cols(df):
    return [c for c in df.columns if c.startswith("bus")]


def place_hubs(n, hubs: dict[str, str], layout: pd.DataFrame, agents: dict, comp_owner: dict, bus_owner: dict,
               comp_tech: dict | None = None, hub_costs: dict | None = None,
               local_agent: str = "symbiosis", site_level=("symbiosis", "external_grids"),
               shared_sinks=("Heat amb",)) -> dict[str, set]:
    """Replace each hub with one bus ``"{position} {label}"`` per position (``hubs``: ``{hub: label}``).

    Rules, applied to every component connected to a hub:

    1. Owned by an agent with a site position: moves to that position.
    2. Owned at site level (``site_level``) with another bus owned by an agent: moves to
       that agent's position. If it is the hub pipe of the single-site model
       (its technology is the hub network's cost row), its capital cost is set
       to zero: the site network carries it.
    3. Owned at site level and connected only to hubs and ``shared_sinks``
       (the ambient heat sink): copied to every position that has all the
       hubs it connects (heat cascades, heat rejection).
    4. Otherwise: placed at ``agents[local_agent]``.

    Returns ``{label: positions}``.
    """
    comp_tech, hub_costs = comp_tech or {}, hub_costs or {}
    hubs = {h: lab for h, lab in hubs.items() if h in n.buses.index}
    positions = {lab: set() for lab in hubs.values()}
    later, missing = [], {}

    def agent_of_buses(kind, name):
        if kind != "links":
            return None
        for col in _bus_cols(n.links):
            b = n.links.at[name, col]
            if isinstance(b, str) and b not in hubs and bus_owner.get(b) not in (None, *site_level):
                return bus_owner[b]
        return None

    seen = set()
    for hub in hubs:
        for kind, name, _ in _attached(n, hub):
            if (kind, name) in seen:
                continue
            seen.add((kind, name))
            agent = comp_owner.get(name)
            if agent in site_level:
                agent = agent_of_buses(kind, name)
                if agent is None:
                    later.append((kind, name))
                    continue
                if kind == "links" and comp_tech.get(name) in set(hub_costs.values()):
                    n.links.at[name, "capital_cost"] = 0.0
            pos = agents.get(agent)
            if pos is None:
                missing[name] = agent
                continue
            df = getattr(n, kind)
            for col in _bus_cols(df):
                h = df.at[name, col]
                if h in hubs:
                    bus = f"{pos} {hubs[h]}"
                    _ensure_bus(n, bus, h, pos, layout)
                    df.at[name, col] = bus
                    positions[hubs[h]].add(pos)
    if missing:
        raise ValueError(f"cannot place components on the hubs: owners without a site position {missing}; "
                         f"add them to site.agents")

    home = agents.get(local_agent)
    for kind, name in later:
        df = getattr(n, kind)
        cols = [c for c in _bus_cols(df) if isinstance(df.at[name, c], str) and df.at[name, c] != ""]
        touched = [df.at[name, c] for c in cols if df.at[name, c] in hubs]
        others = [df.at[name, c] for c in cols if df.at[name, c] not in hubs]
        if kind == "links" and all(b in shared_sinks for b in others):
            at = set.intersection(*[positions[hubs[h]] for h in touched]) if touched else set()
            row = df.loc[name]
            for pos in sorted(at):
                attrs = {k: v for k, v in row.items() if not (isinstance(v, float) and np.isnan(v))}
                for c in cols:
                    if df.at[name, c] in hubs:
                        attrs[c] = f"{pos} {hubs[df.at[name, c]]}"
                n.add("Link", f"{name} {pos}", **{k: v for k, v in attrs.items() if k in n.links.columns})
            n.remove("Link", name)
            continue
        if home is None:
            raise ValueError(f"{name!r} on a hub has no agent: set site.agents.{local_agent}")
        for c in cols:
            h = df.at[name, c]
            if h in hubs:
                bus = f"{home} {hubs[h]}"
                _ensure_bus(n, bus, h, home, layout)
                df.at[name, c] = bus
                positions[hubs[h]].add(home)
    for hub in hubs:
        if not _attached(n, hub):
            n.remove("Bus", hub)
    return positions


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


def loss_per_km(tech_costs: pd.DataFrame, spec: dict) -> float:
    """Loss per km: a number, or ``cost`` = the technology's ``heat loss`` over its ``distance``."""
    v = spec.get("loss_per_km", 0.0)
    if v == "cost":
        row = tech_costs.loc[spec["cost"]]
        return float(row["heat loss"]) / float(row["distance"])
    return float(v)


def connect_electricity(n, tech_costs: pd.DataFrame, site: dict, layout: pd.DataFrame, agents: dict,
                        bus_owner: dict) -> int:
    """Radial cables: links from the grid side and the renewables bus to the agents' electricity buses.

    ``site.electricity.buses`` gives the position of the shared buses (grid
    side at the point of connection, renewables bus at the park). Every link
    from one of them to a bus owned by an agent, or to another shared bus, gets
    a length (route), a cable cost per MW per km (``site.electricity.cable``)
    and an efficiency ``(1 - loss_per_km) ** length``. Returns the number of cables.
    """
    spec = site.get("electricity") or {}
    if not spec:
        return 0
    where = {b: str(p) for b, p in (spec.get("buses") or {}).items()}
    unknown = {b: p for b, p in where.items() if p not in layout.index}
    if unknown:
        raise ValueError(f"site.electricity.buses at positions not in the layout: {unknown}")
    cost = float(tech_costs.at[spec["cable"], "fixed"])
    loss = float(spec.get("loss_per_km", 0.0))
    detour = float(site.get("detour_factor", 1.0))
    count = 0
    for name, l in n.links.iterrows():
        if l.bus0 not in where:
            continue
        end = where.get(l.bus1) or agents.get(bus_owner.get(l.bus1))
        if end is None or end == where[l.bus0]:
            continue
        length = distance_km(layout, where[l.bus0], end, detour)
        n.links.at[name, "length"] = length
        n.links.at[name, "capital_cost"] = float(l.capital_cost) + cost * length
        n.links.at[name, "efficiency"] = float(l.efficiency) * (1 - loss) ** length
        if l.bus1 not in where:                          # agent electricity bus: record its position
            n.buses.at[l.bus1, "location"] = end
            n.buses.at[l.bus1, "x"], n.buses.at[l.bus1, "y"] = layout.at[end, "x"], layout.at[end, "y"]
        count += 1
    for b, p in where.items():
        if b in n.buses.index:
            n.buses.at[b, "x"], n.buses.at[b, "y"] = layout.at[p, "x"], layout.at[p, "y"]
            n.buses.at[b, "location"] = p
    return count


def pin_buses(n, layout: pd.DataFrame, agents: dict, bus_owner: dict, grid_position: str | None = None,
              local_agent: str = "symbiosis") -> int:
    """Give every bus without a position the ``location``, ``x`` and ``y`` of a position.

    Agent buses go to the agent's position; external grid buses (electricity,
    natural gas) to ``grid_position``; all other buses (site-level, shared
    sinks such as ambient heat, the district heating grid) to
    ``agents[local_agent]``. PyPSA tools then work on the site: ``n.plot`` draws
    each bus at its plant, and statistics can be grouped by ``location``.
    Returns the number of buses pinned.
    """
    if "location" not in n.buses:
        n.buses["location"] = ""
    count = 0
    for bus in n.buses.index:
        loc = n.buses.at[bus, "location"]
        if isinstance(loc, str) and loc in layout.index:
            continue
        owner = bus_owner.get(bus)
        if owner == "external_grids" and grid_position and bus != "Heat amb":
            pos = grid_position
        else:
            pos = agents.get(owner) or agents.get(local_agent)
        if pos is None:
            continue
        n.buses.at[bus, "location"] = pos
        n.buses.at[bus, "x"], n.buses.at[bus, "y"] = layout.at[pos, "x"], layout.at[pos, "y"]
        count += 1
    return count


def build_site_networks(n, tech_costs: pd.DataFrame, site: dict, layout: pd.DataFrame) -> dict:
    """Place the plants on the layout: split the hubs, connect positions with pipes, add the cables."""
    from scripts.site_layout import agent_positions
    agents = agent_positions(site, layout)
    comp_owner, bus_owner = owners(getattr(n, "network_comp_allocation", {}))
    specs = site.get("networks") or {}
    hubs = {}
    for label, spec in specs.items():
        for hub in ([spec["hub"]] if isinstance(spec["hub"], str) else spec["hub"]):
            hubs[hub] = label if isinstance(spec["hub"], str) else hub
    positions = place_hubs(n, hubs, layout, agents, comp_owner, bus_owner, getattr(n, "comp_tech_map", {}),
                           {lab: s["cost"] for lab, s in specs.items()},
                           shared_sinks=tuple(site.get("shared_sinks", ["Heat amb"])))
    summary = {}
    for label, spec in specs.items():
        labels = [label] if isinstance(spec["hub"], str) else list(spec["hub"])
        for lab in labels:
            nodes = sorted(positions.get(lab, set()))
            if len(nodes) < 2:
                summary[lab] = {"positions": nodes, "pipes": 0}
                continue
            corr = candidate_corridors(layout, nodes, spec.get("corridors", "gabriel"), int(spec.get("min_degree", 1)),
                                       float(site.get("detour_factor", 1.0)))
            per_mw_km, fixed_km = pipe_costs(tech_costs, spec)
            fwd = add_pipes(n, corr, lab, cost_per_MW_km=per_mw_km, lifetime=float(tech_costs.at[spec["cost"], "lifetime"]),
                            fixed_cost_per_km=fixed_km, loss_per_km=loss_per_km(tech_costs, spec),
                            el_per_MWh_km=float(spec.get("el_per_MWh_km", 0.0)))
            n.links.loc[fwd.append(fwd + REVERSED), "p_nom_max"] = float(spec.get("max_capacity_MW", 1e4))
            summary[lab] = {"positions": nodes, "pipes": len(fwd)}
    summary["electricity cables"] = connect_electricity(n, tech_costs, site, layout, agents, bus_owner)
    grid_pos = (site.get("electricity") or {}).get("buses", {}).get("ElDK1 buy bus")
    summary["buses pinned"] = pin_buses(n, layout, agents, bus_owner, grid_position=grid_pos)
    return summary


def has_fixed_cost_pipes(n) -> bool:
    links = link_table(n)
    return "fixed_cost" in links and bool((links["fixed_cost"].fillna(0) > 0).any())


def pipe_big_m(n) -> float:
    fwd, _ = pipe_links(n)
    return float(link_table(n).loc[fwd, "p_nom_max"].replace(np.inf, np.nan).max()) if len(fwd) else 0.0


def pipe_fixed_cost(n, names) -> float:
    return float(link_table(n).loc[pd.Index(names), "fixed_cost"].sum()) if len(names) else 0.0
