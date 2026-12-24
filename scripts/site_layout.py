"""Site layout: plant positions, coordinates and distances.

Plants (agents) sit at given positions around the site location
(``latitude``, ``longitude``). Positions are offsets in km; they are converted
to longitude ``x`` and latitude ``y`` as PyPSA bus coordinates. Distances are
great-circle lengths times ``site.detour_factor`` (actual route over straight
line). There is no siting optimisation.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pypsa.geo import haversine_pts

EARTH_RADIUS_KM = 6371.0


def grid_positions(n_side: int, spacing_km: float) -> pd.DataFrame:
    """``n_side x n_side`` positions centred on the site; names P00, P01, ... row by row from the south-west."""
    if n_side < 1 or spacing_km <= 0:
        raise ValueError("site grid needs n_side >= 1 and spacing_km > 0")
    off = (np.arange(n_side) - (n_side - 1) / 2) * spacing_km
    rows = [(dx, dy) for dy in off for dx in off]
    names = [f"P{i:02d}" for i in range(len(rows))]
    return pd.DataFrame(rows, columns=["dx_km", "dy_km"], index=pd.Index(names, name="name"))


def read_positions(path) -> pd.DataFrame:
    """Positions from a CSV with columns ``name, dx_km, dy_km``."""
    df = pd.read_csv(path)
    missing = {"name", "dx_km", "dy_km"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if df["name"].duplicated().any():
        raise ValueError(f"{path}: duplicate position names {df.loc[df['name'].duplicated(), 'name'].tolist()}")
    return df.set_index("name")[["dx_km", "dy_km"]].astype(float)


def to_lonlat(offsets: pd.DataFrame, latitude: float, longitude: float) -> pd.DataFrame:
    """Add ``x`` (longitude) and ``y`` (latitude) from km offsets (equirectangular, exact to metres at site scale)."""
    out = offsets.copy()
    out["y"] = latitude + np.degrees(out["dy_km"] / EARTH_RADIUS_KM)
    out["x"] = longitude + np.degrees(out["dx_km"] / (EARTH_RADIUS_KM * np.cos(np.radians(latitude))))
    return out


def build_layout(site: dict, latitude: float, longitude: float) -> pd.DataFrame:
    """All positions (plant grid or file, plus edge positions) with ``dx_km, dy_km, x, y``."""
    kind = site.get("layout", "grid")
    if kind == "grid":
        pos = grid_positions(int(site.get("n_side", 4)), float(site.get("spacing_km", 0.6)))
    elif kind == "file":
        if not site.get("positions_file"):
            raise ValueError("site.layout: file needs site.positions_file")
        pos = read_positions(Path(site["positions_file"]))
    else:
        raise ValueError(f"site.layout must be 'grid' or 'file', got {kind!r}")
    edges = site.get("edge_positions") or {}
    clash = sorted(set(edges) & set(pos.index))
    if clash:
        raise ValueError(f"site.edge_positions {clash} have the same names as layout positions")
    if edges:
        extra = pd.DataFrame([(float(v[0]), float(v[1])) for v in edges.values()], columns=["dx_km", "dy_km"],
                             index=pd.Index(list(edges), name="name"))
        pos = pd.concat([pos, extra])
    return to_lonlat(pos, latitude, longitude)


def agent_positions(site: dict, layout: pd.DataFrame) -> dict[str, str]:
    """``{agent: position}`` from ``site.agents``; every position must exist in the layout."""
    agents = {str(a): str(p) for a, p in (site.get("agents") or {}).items()}
    unknown = {a: p for a, p in agents.items() if p not in layout.index}
    if unknown:
        raise ValueError(f"site.agents use positions not in the layout: {unknown}")
    return agents


def distance_km(layout: pd.DataFrame, a: str, b: str, detour_factor: float = 1.0) -> float:
    """Route length between two positions: great-circle distance times ``detour_factor``."""
    p0 = layout.loc[[a], ["x", "y"]].values
    p1 = layout.loc[[b], ["x", "y"]].values
    return float(haversine_pts(p0, p1)[0]) * detour_factor


def distance_matrix(layout: pd.DataFrame, detour_factor: float = 1.0) -> pd.DataFrame:
    """Route lengths (km) between all positions."""
    names = layout.index
    xy = layout[["x", "y"]].values
    d = np.array([[float(haversine_pts(xy[[i]], xy[[j]])[0]) for j in range(len(names))] for i in range(len(names))])
    return pd.DataFrame(d * detour_factor, index=names, columns=names)
