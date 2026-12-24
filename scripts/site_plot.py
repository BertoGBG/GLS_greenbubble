"""Site map of the internal networks: one panel per carrier, drawn with PyPSA's network plot.

Buses sit at their (lon, lat) coordinates. Without a map (``geomap=False``)
the background is white. Bus sizes are in map units, and the whole site spans
only about 0.02 degrees, so they are scaled to the site extent; the aspect is
set so that 1 km east equals 1 km north.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.site_networks import REVERSED, link_table

COLORS = {"H2": "#1f77b4", "CO2": "#7f7f7f", "Heat MT": "#d62728", "Heat DH": "#ff7f0e", "Heat LT": "#e7ba52",
          "El": "#2ca02c"}


def _single(n):
    """A plain network copy (first scenario of a stochastic network, no solver model)."""
    import pypsa
    if getattr(n, "model", None) is not None:
        n.model.solver_model = None
    if isinstance(n.links.index, pd.MultiIndex):
        m = pypsa.Network()
        m.set_snapshots(n.snapshots)
        buses = n.buses.xs(n.buses.index.get_level_values(0)[0], level=0) if isinstance(n.buses.index, pd.MultiIndex) else n.buses
        m.add("Bus", buses.index, x=buses.x, y=buses.y, carrier=buses.carrier)
        links = link_table(n)
        m.add("Link", links.index, bus0=links.bus0, bus1=links.bus1, carrier=links.carrier, p_nom_opt=links.p_nom_opt)
        return m
    return n.copy()


def plot_site(n, layout: pd.DataFrame, agents: dict, path, carriers=None, width_per_unit: float = 0.25,
              min_width: float = 1.0):
    """Save a site map with one panel per network carrier (``"{carrier} pipe"`` links)."""
    links = link_table(n)
    pipes = links[links.carrier.astype(str).str.endswith(" pipe") & ~links.index.str.endswith(REVERSED)]
    built = pipes[pipes.p_nom_opt > 1e-3]
    carriers = carriers or sorted({c[:-len(" pipe")] for c in built.carrier.unique()})
    where = {}
    for b in links.bus0.unique():                      # shared electricity buses with a position
        if b in n.buses.index if not isinstance(n.buses.index, pd.MultiIndex) else False:
            loc = n.buses.at[b, "location"] if "location" in n.buses else None
            if isinstance(loc, str) and loc in layout.index:
                where[b] = loc
    cables = links[links.bus0.isin(where) & (links.get("length", 0) > 0) & (links.p_nom_opt > 1e-3)
                   & ~links.carrier.astype(str).str.endswith(" pipe")]
    panels = carriers + (["El"] if len(cables) else [])
    if not panels:
        return None
    lat0 = float(layout["y"].mean())
    extent = max(float(np.ptp(layout["x"])) * np.cos(np.radians(lat0)), float(np.ptp(layout["y"])), 1e-3)
    bus_size = (0.012 * extent) ** 2
    pos_agents = {}
    for a, p in agents.items():
        pos_agents.setdefault(p, []).append(a)

    owner = {}
    for a, d in (getattr(n, "network_comp_allocation", {}) or {}).items():
        for b in d.get("buses", []) or []:
            owner.setdefault(b, a)
    ncol = min(3, len(panels)); nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 5.2 * nrow), squeeze=False)
    for ax in axes.ravel()[len(panels):]:
        ax.set_axis_off()
    for ax, carrier in zip(axes.ravel(), panels):
        if carrier == "El":
            color = COLORS["El"]
            ax.scatter(layout.x, layout.y, s=12, c="lightgrey", zorder=0)
            for name, r in cables.iterrows():
                loc1 = n.buses.at[r.bus1, "location"] if "location" in n.buses else None
                end = where.get(r.bus1) or (loc1 if isinstance(loc1, str) and loc1 in layout.index else None) \
                    or agents.get(owner.get(r.bus1))
                if end is None:
                    continue
                (x0, y0), (x1, y1) = layout.loc[where[r.bus0], ["x", "y"]], layout.loc[end, ["x", "y"]]
                ax.plot([x0, x1], [y0, y1], color=color, lw=min_width + 6 * r.p_nom_opt / max(cables.p_nom_opt.max(), 1e-9))
                ax.annotate(f"{r.p_nom_opt:.0f}", ((x0 + x1) / 2, (y0 + y1) / 2), fontsize=7, color=color,
                            ha="center", va="center", bbox=dict(fc="white", ec="none", pad=0.5))
            for p, r in layout.iterrows():
                label = ", ".join(pos_agents.get(p, []))
                text = f"{p}\n{label}" if label else ("" if p.startswith("P") and p[1:].isdigit() else p)
                if text:
                    ax.annotate(text, (r.x, r.y), xytext=(4, 4), textcoords="offset points", fontsize=7)
            ax.set_title(f"Electricity (radial cables from POC and RE, {len(cables)} built; labels in MW)", fontsize=9)
            ax.set_aspect(1 / np.cos(np.radians(lat0)))
            ax.set_axis_off()
            continue
        m = _single(n)
        keep = pipes.index[(pipes.carrier == f"{carrier} pipe") & (pipes.p_nom_opt > 1e-3)]
        m.remove("Link", m.links.index.difference(keep))
        others = [k for k in ("generators", "loads", "stores", "storage_units") if not getattr(m, k).empty]
        for k in others:
            m.remove({"generators": "Generator", "loads": "Load", "stores": "Store",
                      "storage_units": "StorageUnit"}[k], getattr(m, k).index)
        node_bus = m.buses.index[m.buses.index.str.endswith(f" {carrier}") & m.buses.x.notna()
                                 & m.buses.index.str.split(" ").str[0].isin(layout.index)]
        m.remove("Bus", m.buses.index.difference(node_bus))
        color = COLORS.get(carrier, "tab:purple")
        if len(m.buses):
            m.plot(ax=ax, geomap=False, bus_sizes=bus_size, bus_colors=color, margin=0.12,
                   link_widths=(min_width + 6 * m.links.p_nom_opt / max(m.links.p_nom_opt.max(), 1e-9)) if len(m.links) else 0,
                   link_colors=color, title="")
        # every layout position, agents labelled
        ax.scatter(layout.x, layout.y, s=12, c="lightgrey", zorder=0)
        for p, r in layout.iterrows():
            label = ", ".join(pos_agents.get(p, []))
            text = f"{p}\n{label}" if label else ("" if p.startswith("P") and p[1:].isdigit() else p)
            if text:
                ax.annotate(text, (r.x, r.y), xytext=(4, 4), textcoords="offset points", fontsize=7)
        for name, r in pipes.loc[keep].iterrows():
            x0, y0 = layout.loc[r.bus0.split(" ")[0], ["x", "y"]]
            x1, y1 = layout.loc[r.bus1.split(" ")[0], ["x", "y"]]
            ax.annotate(f"{r.p_nom_opt:.1f}", ((x0 + x1) / 2, (y0 + y1) / 2), fontsize=7, color=color,
                        ha="center", va="center", bbox=dict(fc="white", ec="none", pad=0.5))
        unit = "t/h" if carrier == "CO2" else "MW"
        ax.set_title(f"{carrier} network ({len(keep)} pipes, {pipes.loc[keep, 'length'].sum():.2f} km; labels in {unit})",
                     fontsize=9)
        ax.set_aspect(1 / np.cos(np.radians(lat0)))
        ax.set_xlim(layout.x.min() - 0.1 * extent / np.cos(np.radians(lat0)),
                    layout.x.max() + 0.15 * extent / np.cos(np.radians(lat0)))
        ax.set_ylim(layout.y.min() - 0.1 * extent, layout.y.max() + 0.12 * extent)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


TECH_COLORS = {"biogas": "#8c564b", "biogas upgrading": "#c49c94", "biogas engine": "#a0522d",
               "AEC": "#17becf", "PEMEC": "#1f77b4", "SOEC": "#aec7e8", "biomethanation": "#9467bd",
               "biomethanation CO2": "#c5b0d5", "methanolisation": "#e377c2", "methanol synthesis": "#e377c2",
               "methanol distillation": "#f7b6d2", "wind": "#2ca02c", "solar": "#ffd92f",
               "El boiler": "#ff9896", "NG boiler": "#7f7f7f", "pellets boiler": "#bcbd22", "heat pump": "#ff7f0e",
               "biomass boiler": "#bcbd22", "compressors": "#9edae5", "Heat": "#fdd0a2", "battery": "#637939",
               "TES DH": "#fd8d3c", "TES concrete": "#e6550d", "CO2 liquefaction": "#636363"}
SKIP_CARRIERS = {"symbiosys net", "El", "rfnbos_grid_import", "grid connection", "DH", ""}


def position_capacities(n) -> pd.DataFrame:
    """Optimised capacity (MW, bus0 units) by position and technology carrier.

    Uses the ``location`` of each component's bus (buses are pinned to their
    positions at build time). Only components with an investment (capital cost
    or existing ``EXI_`` capacity) count; connections (pipes, cables, grid and
    site links) and stores are left out.
    """
    links = link_table(n)
    gens = n.generators
    buses = n.buses
    if isinstance(gens.index, pd.MultiIndex):
        gens = gens.xs(gens.index.get_level_values(0)[0], level=0)
    if isinstance(buses.index, pd.MultiIndex):
        buses = buses.xs(buses.index.get_level_values(0)[0], level=0)
    loc = buses["location"] if "location" in buses else pd.Series(dtype=object)
    rows = []
    for df, bus_col in ((links, "bus0"), (gens, "bus")):
        invest = (df.capital_cost > 0) | df.index.str.startswith("EXI_")
        sel = df[invest & (df.p_nom_opt > 1e-3) & ~df.carrier.astype(str).isin(SKIP_CARRIERS)
                 & ~df.carrier.astype(str).str.endswith(" pipe") & (df.get("length", 0) == 0)]
        pos = sel[bus_col].map(loc)
        rows += [(p, str(c), float(v)) for p, c, v in zip(pos, sel.carrier, sel.p_nom_opt) if isinstance(p, str) and p]
    df = pd.DataFrame(rows, columns=["position", "carrier", "MW"])
    return df.groupby(["position", "carrier"]).MW.sum().unstack(fill_value=0.0) if len(df) else pd.DataFrame()


def plot_site_map(n, layout: pd.DataFrame, agents: dict, path, max_width: float = 7.0, min_width: float = 1.2):
    """Save one map of the site, in the style of the PyPSA-Eur network maps.

    Positions are nodes with a pie of the capacity built there by technology
    (area proportional to MW). Each built corridor shows one line per carrier,
    side by side, with width scaled per carrier to its largest pipe.
    Electricity cables from the grid connection and the renewable park are thin
    dashed lines. Drawn in local km, so pies are round.
    """
    links = link_table(n)
    pipes = links[links.carrier.astype(str).str.endswith(" pipe") & ~links.index.str.endswith(REVERSED)
                  & (links.p_nom_opt > 1e-3)].copy()
    pipes["net"] = pipes.carrier.str[:-len(" pipe")]
    pipes["a"] = pipes.bus0.str.split(" ").str[0]
    pipes["b"] = pipes.bus1.str.split(" ").str[0]
    pipes["pair"] = [tuple(sorted(p)) for p in zip(pipes.a, pipes.b)]
    loc = n.buses["location"] if "location" in n.buses else pd.Series(dtype=object)
    if isinstance(loc.index, pd.MultiIndex):
        loc = loc.xs(loc.index.get_level_values(0)[0], level=0)
    placed = {b: p for b, p in loc.items() if isinstance(p, str) and p in layout.index}
    cables = links[links.bus0.isin(placed) & (links.get("length", 0) > 0) & (links.p_nom_opt > 1e-3)
                   & ~links.carrier.astype(str).str.endswith(" pipe")]
    X, Y = layout["dx_km"], layout["dy_km"]
    extent = max(float(np.ptp(X)), float(np.ptp(Y)), 1e-3)
    fig, ax = plt.subplots(figsize=(9, 7.5))

    for _, r in cables.iterrows():
        a, b = placed[r.bus0], placed.get(r.bus1)
        if b is None or a == b:
            continue
        ax.plot([X[a], X[b]], [Y[a], Y[b]], ls="--", lw=0.9, color=COLORS["El"], alpha=0.55, zorder=1)

    spacing = 0.014 * extent
    for pair, grp in pipes.groupby("pair"):
        x0, y0, x1, y1 = X[pair[0]], Y[pair[0]], X[pair[1]], Y[pair[1]]
        norm = np.hypot(x1 - x0, y1 - y0) or 1.0
        ox, oy = -(y1 - y0) / norm, (x1 - x0) / norm
        nets = sorted(grp.net.unique())
        for k, net in enumerate(nets):
            s = (k - (len(nets) - 1) / 2) * spacing
            cap = float(grp.loc[grp.net == net, "p_nom_opt"].sum())
            top = float(pipes.loc[pipes.net == net, "p_nom_opt"].max())
            ax.plot([x0 + ox * s, x1 + ox * s], [y0 + oy * s, y1 + oy * s], color=COLORS.get(net, "tab:purple"),
                    lw=min_width + (max_width - min_width) * cap / top, solid_capstyle="round", zorder=2)

    caps = position_capacities(n)
    r_max = 0.09 * extent
    biggest = float(caps.sum(axis=1).max()) if len(caps) else 0.0
    ax.scatter(X, Y, s=10, c="lightgrey", zorder=0)
    occupied = set(agents.values()) | set(pipes.a) | set(pipes.b)
    from matplotlib.patches import Wedge, Circle
    techs_used = []
    for p in layout.index:
        if p not in occupied and p not in placed.values():
            continue
        total = float(caps.loc[p].sum()) if p in caps.index else 0.0
        if total > 1e-3 and biggest > 0:
            radius = r_max * np.sqrt(total / biggest)
            start = 90.0
            for tech, mw in caps.loc[p][caps.loc[p] > 1e-3].sort_values(ascending=False).items():
                ang = 360.0 * mw / total
                ax.add_patch(Wedge((X[p], Y[p]), radius, start, start + ang, facecolor=TECH_COLORS.get(tech, "#cccccc"),
                                   edgecolor="white", linewidth=0.6, zorder=4))
                start += ang
                if tech not in techs_used:
                    techs_used.append(tech)
        else:
            radius = 0.018 * extent
            ax.add_patch(Circle((X[p], Y[p]), radius, facecolor="white", edgecolor="black", linewidth=1.0, zorder=4))
        who = ", ".join(a for a, q in agents.items() if q == p)
        ax.annotate(f"{p}\n{who}" if who else p, (X[p] + radius * 0.75, Y[p] + radius * 0.75),
                    fontsize=8, zorder=5)

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h1 = [Line2D([], [], color=COLORS.get(net, "tab:purple"), lw=3,
                 label=f"{net} pipe (max {pipes.loc[pipes.net == net, 'p_nom_opt'].max():.1f} "
                       f"{'t/h' if net == 'CO2' else 'MW'})") for net in sorted(pipes.net.unique())]
    if len(cables):
        h1.append(Line2D([], [], color=COLORS["El"], ls="--", lw=1, label="electricity cable (radial)"))
    h2 = [Patch(facecolor=TECH_COLORS.get(t, "#cccccc"), label=t) for t in techs_used]
    leg = ax.legend(handles=h1, title="networks", loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8)
    ax.add_artist(leg)
    if h2:
        ax.legend(handles=h2, title=f"capacity (pie area; largest {biggest:.0f} MW)", loc="upper left",
                  bbox_to_anchor=(1.0, 0.55), frameon=False, fontsize=8)
    ax.set_aspect("equal")
    pad = 0.14 * extent
    ax.set_xlim(X.min() - pad, X.max() + pad)
    ax.set_ylim(Y.min() - pad, Y.max() + pad)
    sx, sy = X.min(), Y.min() - 0.75 * pad
    ax.plot([sx, sx + 0.5], [sy, sy], color="black", lw=2)
    ax.annotate("500 m", (sx, sy), xytext=(0, 4), textcoords="offset points", fontsize=7)
    ax.set_title(f"Site networks: {len(pipes)} pipes, {pipes.length.sum():.1f} km", fontsize=10)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path
