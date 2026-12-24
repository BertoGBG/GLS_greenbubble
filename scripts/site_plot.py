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
