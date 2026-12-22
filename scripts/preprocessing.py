# SPDX-License-Identifier: MIT
"""Energy-market data preprocessing and network input assembly.

This module contains two groups of functions:

**Data download and preprocessing** (called by :mod:`scripts.snakemake_preprocess`)

* :func:`pre_processing_energy_data` — entry point that downloads and stores
  all CSV inputs for a given energy-price year (electricity prices, CO₂
  emission intensities, natural gas prices, district-heating demand, and
  renewable capacity factors).
* :func:`build_dh_profile` — builds the (year-agnostic) district-heating
  demand profile from DMI temperature data.

**Network input assembly** (called by :mod:`scripts.snakemake_prepare_inputs`)

* :func:`prepare_all_inputs` — loads the preprocessed CSVs for all scenario
  years and assembles the ``inputs_dict`` consumed by
  :func:`scripts.prepare_network.build_network`.

All CSV outputs are written to ``data/{scenario}/Inputs_{year}/``, where the
scenario is ``run.prefix`` or, if empty, ``DK1_historical`` (DK_1 sites),
``{zone}_historical`` (other European bidding zones) or ``California`` (US
locations), as determined by the
project coordinates in ``config.yaml`` (see
:func:`scripts.parameters.input_data_folder`).

.. note::
   Every series is stored at its **native resolution** (hourly, half-hourly,
   15-min, daily, monthly, or a mix of these) on a unique, tz-aware **UTC**
   index.  Nothing is resampled while downloading.  The simulation resolution
   is chosen at load time: :func:`load_input_data` brings each series to the
   model time step with :func:`to_resolution` and then drops Feb 29 (local
   date), so every year ends up on the same 8 760-day snapshot index.
"""

import pandas as pd
import numpy as np
import requests
from pathlib import Path
from scripts import parameters as p
import os
from io import StringIO
import json
import time
from timezonefinder import TimezoneFinder
from entsoe import EntsoePandasClient
from datetime import datetime, timedelta
from scripts.config import (En_price_year,
                            EUR_to_DKK,
                            latitude,
                            longitude,
                            rfnbos_dict,
                            n_options,
                            pypsa_eur_link,
                            run as _run_cfg,
                            )
from scripts.helpers import rfnbo_grid_allowed
from scripts.pypsa_eur_link import PYPSA_EUR, check_activation, link_scalars, resolve_overrides

# ── Demand profiles ─────────────────────────────────────────────────────────
# Year-agnostic seasonal demand profiles live here (not in Inputs_{year}/).
_COMMON_DIR = Path("data/common")
_DEFAULT_PROFILE_PATH = _COMMON_DIR / "NG_demand_DK_profile.csv"
_DH_PROFILE_PATH = _COMMON_DIR / "DH_external_demand_input.csv"

# Time zone of the Danish source data (gas days, month starts).
_DK_TZ = "Europe/Copenhagen"


# ------ NATIVE-RESOLUTION STORAGE AND RESOLUTION HELPERS ----

def to_resolution(obj, start_utc, end_utc, step_minutes):
    """Bring a native-resolution Series/DataFrame to the model time step.

    Always goes through a 15-min pivot: the data is step-held (forward-filled)
    onto a 15-min grid and, for coarser model steps, averaged per bin.  This
    handles any native resolution (15 min, 30 min, 1 h, daily, monthly) and
    mixed-resolution files (e.g. hourly + 15-min prices in 2025) the same way.

    Parameters
    ----------
    obj : pandas.Series or pandas.DataFrame
        Unique, tz-aware (UTC) DatetimeIndex.  Values must be rates, prices or
        factors (MW, EUR/MWh, t/MWh, capacity factor), i.e. quantities that are
        *averaged* when coarsened.  Timestamps are interval starts.
    start_utc, end_utc : pandas.Timestamp
        tz-aware UTC model period ``[start, end)``.
    step_minutes : int
        Model time step in minutes; must be a multiple of 15.

    Returns
    -------
    pandas.Series or pandas.DataFrame
        Indexed by the UTC time-step starts of the model period.
    """
    if step_minutes % 15:
        raise ValueError(f"Model step must be a multiple of 15 min (got {step_minutes}).")
    obj = obj.sort_index()
    pivot = pd.date_range(start_utc, end_utc, freq="15min", inclusive="left")
    fine = obj.reindex(pivot, method="ffill")
    if step_minutes > 15:
        # origin=start_utc: bins start at the period start, not at UTC midnight
        fine = fine.resample(f"{step_minutes}min", origin=start_utc).mean()
    # data that starts after start_utc leaves leading NaNs: hold the first value
    return fine.ffill().bfill()


def _local_tz() -> str:
    """Time zone of the model site: local days (Feb 29) and snapshot labels."""
    return tf.timezone_at(lat=latitude, lng=longitude) or _DK_TZ


def _step_of(snapshots) -> pd.Timedelta:
    """Time step of a snapshot index (difference between the first two labels)."""
    idx = pd.DatetimeIndex(snapshots)
    if len(idx) < 2:
        raise ValueError("At least two snapshots are needed to infer the time step.")
    return idx[1] - idx[0]


def _local_to_utc(values, tz=_DK_TZ) -> pd.DatetimeIndex:
    """Local dates/timestamps -> tz-aware UTC DatetimeIndex."""
    idx = pd.DatetimeIndex(pd.to_datetime(values))
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.tz_localize(tz).tz_convert("UTC")


def _write_native(df: pd.DataFrame, path) -> None:
    """Write a native-resolution frame as CSV with a unique tz-aware UTC index."""
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is None:
        raise ValueError(f"Refusing to write {path}: index must be tz-aware (UTC).")
    df = df.copy()
    df.index = idx.tz_convert("UTC")
    df = df[~df.index.duplicated(keep="first")].sort_index()
    df.index.name = None
    df.to_csv(path, sep=';')


def _read_native_csv(path) -> pd.DataFrame:
    """Read a CSV written by :func:`_write_native` (UTC index)."""
    df = pd.read_csv(path, sep=';', index_col=0)
    raw = df.index.astype(str)
    if not raw.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$").all():
        raise ValueError(
            f"{path} has tz-naive timestamps (old hourly format). "
            "Delete it and re-run the preprocessing to regenerate it at native resolution."
        )
    df.index = pd.to_datetime(raw, utc=True)
    return df[~df.index.duplicated(keep="first")].sort_index()


def _drop_local_feb_29(obj, tz):
    """Drop Feb 29 (local date) from a tz-aware series/frame."""
    local = obj.index.tz_convert(tz)
    return obj[~((local.month == 2) & (local.day == 29))]


def _model_window(snapshots, tz, data_year=None):
    """UTC period [start, end) covered by tz-naive local-time snapshots.
    If data_year is given, the window is shifted to that calendar year."""
    idx = pd.DatetimeIndex(snapshots)
    if idx.tz is not None:
        idx = idx.tz_convert(tz).tz_localize(None)
    step = idx[1] - idx[0]
    first, end = idx[0], idx[-1] + step
    if data_year is not None:
        shift = pd.DateOffset(years=int(data_year) - first.year)
        first, end = first + shift, end + shift
    start_utc = first.tz_localize(tz).tz_convert("UTC")
    end_utc = end.tz_localize(tz).tz_convert("UTC")
    return start_utc, end_utc


def _file_local_year(df, tz) -> int:
    """Local calendar year a native-resolution file belongs to."""
    return df.index[len(df) // 2].tz_convert(tz).year


def cost_currency_year(cost_path=None) -> int:
    """Currency year of the technology-data cost file (most common year of its EUR rows).

    technology-data converts its costs to one ``eur_year``; GreenBubble reads it
    from the file instead of setting it. EUR rows in another year are reported.
    """
    costs = pd.read_csv(cost_path or p.cost_path)
    eur = costs[costs["unit"].str.contains("EUR", na=False) & costs["currency_year"].notna()]
    years = eur["currency_year"].astype(int)
    target = int(years.mode().iloc[0])
    odd = eur[years != target]
    if len(odd):
        rows = ", ".join(f"{t} / {q} ({int(y)})" for t, q, y in odd[["technology", "parameter", "currency_year"]].values)
        print(f"[currency] cost rows not in {target} EUR: {rows}")
    return target


def inflation_factor(from_year: int, to_year: int, file=None) -> float:
    """Factor converting EUR of ``from_year`` to EUR of ``to_year`` with annual HICP rates.

    Same rule as technology-data (``adjust_for_inflation``): compound the rates of
    the years after ``from_year`` up to ``to_year``. A missing year raises.
    """
    from_year, to_year = int(from_year), int(to_year)
    if from_year == to_year:
        return 1.0
    rates = pd.read_csv(file or p.hicp_inflation_file, sep=";", comment="#", index_col=0).iloc[:, 0]
    lo, hi = sorted((from_year, to_year))
    needed = range(lo + 1, hi + 1)
    missing = [y for y in needed if y not in rates.index]
    if missing:
        raise ValueError(f"No HICP inflation rate for {missing} in {file or p.hicp_inflation_file}")
    growth = float((1 + rates.loc[list(needed)]).prod())
    return growth if from_year < to_year else 1 / growth


def price_currency_factor(price_file) -> float:
    """Inflation factor for a market-price file in ``.../Inputs_{year}/``, to the cost currency year."""
    import re
    m = re.search(r"Inputs_(\d{4})", str(Path(price_file).parent.name))
    if not m:
        raise ValueError(f"Cannot read the price year from {price_file}: expected a folder Inputs_{{year}}")
    year, target = int(m.group(1)), cost_currency_year()
    factor = inflation_factor(year, target)
    print(f"[currency] market prices of {year} converted to {target} EUR (x {factor:.4f})")
    return factor


def _load_native(path, snapshots, year_agnostic: bool = False, transform=None):
    """Read one native-resolution CSV and return it on the model snapshots.

    Steps: read -> :func:`to_resolution` over the model year -> drop Feb 29 ->
    relabel with the model snapshot index (by position).

    Parameters
    ----------
    path : str or Path
    snapshots : pandas.DatetimeIndex
        Model snapshots (tz-naive local labels); the step is read from them.
    year_agnostic : bool
        ``True`` for profiles that are not tied to the model year (DH, built
        from 2019 weather): the file's own first 365 days are used as the period.
    transform : callable, optional
        Applied to the native-resolution frame before resampling, e.g. a
        0/1 threshold, so that its average gives a share per snapshot.
    """
    tz = _local_tz()
    df = _read_native_csv(path)
    if transform is not None:
        df = transform(df)
    step_min = int(_step_of(snapshots) / pd.Timedelta(minutes=1))
    if year_agnostic:
        start_utc = df.index[0]
        end_utc = start_utc + pd.Timedelta(days=365)
    # else:
    #     start_utc, end_utc = _model_window(snapshots, tz)
    else:
        start_utc, end_utc = _model_window(snapshots, tz)
        # the model window does not overlap the file (e.g. stochastic scenario
        # 2024 on 2023 labels): use the file's own year, relabel by position below
        if end_utc <= df.index[0] or start_utc > df.index[-1]:
            data_year = _file_local_year(df, tz)
            print(f"[load] {Path(path).name}: model window outside file; "
                  f"using data year {data_year} (relabelled to snapshots)")
            start_utc, end_utc = _model_window(snapshots, tz, data_year)
    out = _drop_local_feb_29(to_resolution(df, start_utc, end_utc, step_min), tz)
    if len(out) != len(snapshots):
        raise ValueError(
            f"{path}: {len(out)} rows at {step_min}-min resolution, expected "
            f"{len(snapshots)} snapshots (check the snapshot index and the data window)."
        )
    return out.set_axis(snapshots)


# ------ INPUTS PRE-PROCESSING ----

def GL_inputs_to_eff(GL_inputs: "pandas.DataFrame") -> "pandas.DataFrame":
    """Convert GreenLab energy/material flow table to PyPSA MultiLink efficiencies.

    Parameters
    ----------
    GL_inputs : pandas.DataFrame
        Raw GreenLab flow table read from ``GreenLab_Input_file.xlsx``
        (sheet ``"Overview_2"``).  Rows are bus names; columns are plant
        names.  Row ``"bus0"`` indicates the reference bus for each plant.

    Returns
    -------
    pandas.DataFrame
        Efficiency table with the same shape as *GL_inputs* (minus the
        ``"bus0"`` row and ``"Bus Unit"`` column).  Each value is the
        bus-to-bus efficiency relative to ``bus0``.  Zero entries are
        replaced with ``NaN`` to signal unused ports to PyPSA.

    Notes
    -----
    * ``(-)`` flow values are energy/material **consumed** by the plant.
    * ``(+)`` flow values are energy/material **produced** by the plant.
    """

    # NOTE: (-) refers to energy or material flow CONSUMED by the plant
    #      (+) refers to energy or material flow PRODUCED by the plant
    # Calculates Efficiencies for MultiLinks
    GL_eff = GL_inputs
    GL_eff = GL_eff.drop(columns='Bus Unit')  # drops not relevant columns
    GL_eff = GL_eff.drop(index='bus0')
    # bus-to-bus efficiency set with bus0 as reference (normalized)
    for j in list(GL_eff.columns.values):
        bus0_prc = GL_inputs.loc['bus0', j]
        bus0_val = GL_inputs.loc[bus0_prc, j]
        GL_eff.loc[:, j] = GL_eff.loc[:, j] / -bus0_val
        GL_eff[GL_eff == 0] = np.nan

    return GL_eff


def _load_profile_ts(
    path: "str | None",
    snapshots: "pd.DatetimeIndex | None" = None,
) -> "pd.Series":
    """Load a seasonal demand profile CSV and return it on the snapshot index.

    Parameters
    ----------
    path : str or None
        Path to a semicolon-separated CSV with a datetime index (daily or
        sub-daily) and one numeric column, covering one calendar year.  Values
        are rates (e.g. MW or MWh per day).  Tz-naive timestamps are local site
        time.  ``None`` falls back to the built-in NG DK profile at
        ``data/common/NG_demand_DK_profile.csv``.
    snapshots : pd.DatetimeIndex, optional
        Optimization snapshot index.  The profile is brought to its time step
        with :func:`to_resolution` over the profile's own year, Feb 29 is
        dropped and the result is relabelled with *snapshots* by position.
        When omitted the profile is returned at its native resolution.

    Returns
    -------
    pd.Series
        Values in the file's unit, on *snapshots* (tz-naive local labels) or,
        if *snapshots* is None, at native resolution (tz-aware UTC index).
    """
    src = Path(path) if path else _DEFAULT_PROFILE_PATH
    if not src.exists():
        raise FileNotFoundError(
            f"Demand profile not found: {src}\n"
            "Run `snakemake preprocess_inputs` first, or place a custom\n"
            "semicolon-separated CSV at that path."
        )
    tz = _local_tz()
    df = pd.read_csv(src, sep=";", index_col=0)
    s = df.iloc[:, 0].astype(float)
    idx = pd.DatetimeIndex(pd.to_datetime(s.index))
    if idx.tz is None:
        # DST: repeated hour -> first occurrence, skipped hour -> next valid time
        idx = idx.tz_localize(tz, ambiguous=np.ones(len(idx), dtype=bool),
                              nonexistent="shift_forward")
    s.index = idx.tz_convert("UTC")
    s = s[~s.index.duplicated(keep="first")].sort_index()

    if snapshots is None:
        return s

    step_min = int(_step_of(snapshots) / pd.Timedelta(minutes=1))
    start_utc, end_utc = _model_window(snapshots, tz, _file_local_year(s, tz))
    out = _drop_local_feb_29(to_resolution(s, start_utc, end_utc, step_min), tz)
    if len(out) != len(snapshots):
        raise ValueError(
            f"{src}: {len(out)} rows at {step_min}-min resolution, expected "
            f"{len(snapshots)} snapshots."
        )
    return out.set_axis(snapshots)


def build_product_demand_ts(
    annual_demand: float,
    mode: str,
    snapshots: "pandas.DatetimeIndex",
    profile_ts: "pandas.Series | None" = None,
    n_bins: int = 1,
    flexibility_fraction: float = 0.0,
    store_buffer: float = 0.0,
    col_name: str = "demand MWh",
) -> "tuple[pandas.DataFrame, float | None]":
    """Build a demand time series (at the snapshot resolution) and the delivery-store ``e_nom_max``.

    Parameters
    ----------
    annual_demand : float
        Total demand over the full snapshot period (MWh or equivalent).
    mode : str
        ::

            "flat"         — constant demand in every step.
            "profile"      — continuous TS scaled to annual_demand via profile_ts.
            "bins_flat"    — zero except at n_bins endpoints; equal delivery per bin.
            "bins_profile" — zero except at endpoints; delivery ∝ profile_ts integral
                             within each bin.
    snapshots : pandas.DatetimeIndex
        Network snapshot index (8 760 steps per hour of resolution, e.g.
        8 760 hourly or 35 040 15-min steps).
    profile_ts : pandas.Series, optional
        Reference time series for ``"profile"`` and ``"bins_profile"`` modes.
        Must cover the same period as *snapshots* (reindexed + forward-filled).
    n_bins : int
        Number of equal delivery intervals (only for ``"bins_*"`` modes).
        1 = single year-end delivery; 12 ≈ monthly; 52 ≈ weekly.
    flexibility_fraction : float
        For ``"flat"``/``"profile"`` modes: fraction of *annual_demand* used as
        ``e_nom_max`` for the delivery store.  0 → no store (rigid demand).
    store_buffer : float
        For ``"bins_profile"`` mode: extra headroom added on top of the largest
        bin delivery (e.g. 0.05 → 5 % capacity margin).
    col_name : str
        Column label in the returned DataFrame.

    Returns
    -------
    demand_df : pandas.DataFrame
        Single-column DataFrame indexed by *snapshots*.  Values are energy per
        snapshot (``annual_demand`` summed over the period).
    e_nom_max : float or None
        Delivery-store ``e_nom_max``.  ``None`` → no store (rigid demand).
    """
    n_snap = len(snapshots)
    step_hours = _step_of(snapshots) / pd.Timedelta(hours=1) #fix weighting

    if annual_demand <= 0:
        return pd.DataFrame({col_name: 0.0}, index=snapshots), None

    # ── Continuous modes ──────────────────────────────────────────────────────
    if mode == "flat":
        ts = pd.Series(annual_demand / n_snap, index=snapshots)
        e_nom_max = flexibility_fraction * annual_demand if flexibility_fraction > 0 else None
        return (ts / step_hours).to_frame(col_name), e_nom_max

    if mode == "profile":
        if profile_ts is None:
            raise ValueError("profile_ts is required for mode='profile'")
        prof = profile_ts.reindex(snapshots).ffill().bfill()
        total = prof.sum()
        if total <= 0:
            raise ValueError("profile_ts sums to zero — cannot scale to annual_demand")
        ts = prof / total * annual_demand
        e_nom_max = flexibility_fraction * annual_demand if flexibility_fraction > 0 else None
        return (ts / step_hours).to_frame(col_name), e_nom_max

    # ── Bin modes ─────────────────────────────────────────────────────────────
    if mode not in ("bins_flat", "bins_profile"):
        raise ValueError(
            f"Unknown demand mode '{mode}'. Choose: flat | profile | bins_flat | bins_profile"
        )

    ts = pd.Series(0.0, index=snapshots)

    # Divide snapshot index into n_bins equal parts and snap to actual timestamps
    endpoints = []
    for i in range(n_bins):
        end_idx = min(int(round((i + 1) * n_snap / n_bins)) - 1, n_snap - 1)
        endpoints.append(snapshots[end_idx])
    endpoints[-1] = snapshots[-1]  # guarantee last bin ends at final snapshot

    if mode == "bins_flat":
        delivery = annual_demand / n_bins
        for ep in endpoints:
            ts[ep] += delivery
        e_nom_max = float(delivery)  # store sized to one bin's delivery

    else:  # bins_profile
        if profile_ts is None:
            raise ValueError("profile_ts is required for mode='bins_profile'")
        prof = profile_ts.reindex(snapshots).ffill().bfill()
        total_prof = prof.sum()
        if total_prof <= 0:
            raise ValueError("profile_ts sums to zero — cannot compute bin weights")

        bin_deliveries = []
        prev_idx = 0
        for ep in endpoints:
            ep_idx = snapshots.get_loc(ep)
            bin_prof = prof.iloc[prev_idx : ep_idx + 1].sum()
            delivery = bin_prof / total_prof * annual_demand
            bin_deliveries.append(delivery)
            ts[ep] += delivery
            prev_idx = ep_idx + 1

        max_bin = max(bin_deliveries) if bin_deliveries else annual_demand
        e_nom_max = max_bin * (1.0 + store_buffer)

    return (ts / step_hours).to_frame(col_name), e_nom_max


def build_demands_TS(targets_dict: dict) -> dict:
    """Build demand time series for bioCH₄, H₂ and methanol.

    Demand shape (flat, profile, or periodic bins) and delivery-store sizing are
    controlled by ``targets_dict`` keys set in ``config.yaml``.  No intermediate
    CSV files are written — all values are computed in-memory and returned.

    Seasonal profiles are loaded from CSV files under ``data/common/``.  Each
    product can point to its own profile via the ``*_profile`` key in
    ``targets``; ``null`` uses ``data/common/NG_demand_DK_profile.csv``.

    Parameters
    ----------
    targets_dict : dict
        Demand targets from ``config.yaml`` (``targets`` block).  Required keys:
        ``"demand_CH4"``, ``"demand_H2"``, ``"demand_meoh"``.  Optional shape
        keys: ``"CH4_demand_mode"``, ``"CH4_bins"``, ``"CH4_flexibility"``,
        ``"CH4_profile"``, and their ``H2_*`` / ``MeOH_*`` equivalents, plus
        ``"demand_store_buffer"``.

    Returns
    -------
    dict
        Keys: ``"CH4"``, ``"CH4_e_nom_max"``, ``"H2"``,
        ``"H2_e_nom_max"``, ``"meoh"``, ``"meoh_e_nom_max"``, ``"NG_DK"``.
    """
    snapshots     = p.hours_in_period
    store_buffer  = float(targets_dict.get("demand_store_buffer", 0.0))

    # ── CH4 ────────────────────────────────────────────────────────────────
    CH4_mode = targets_dict.get("CH4_demand_mode", "bins_flat")
    CH4_bins = int(targets_dict.get("CH4_bins", 1))
    CH4_flex = float(targets_dict.get("CH4_flexibility", 0.0))
    CH4_demand, CH4_e_nom_max = build_product_demand_ts(
        annual_demand        = targets_dict["demand_CH4"],
        mode                 = CH4_mode,
        snapshots            = snapshots,
        profile_ts           = _load_profile_ts(targets_dict.get("CH4_profile"), snapshots) if "profile" in CH4_mode else None,
        n_bins               = CH4_bins,
        flexibility_fraction = CH4_flex,
        store_buffer         = store_buffer,
        col_name             = "CH4 demand MWh",
    )

    # ── Methanol ──────────────────────────────────────────────────────────────
    MeOH_mode = targets_dict.get("MeOH_demand_mode", "bins_flat")
    MeOH_bins = int(targets_dict.get("MeOH_bins", 1))
    MeOH_flex = float(targets_dict.get("MeOH_flexibility", 0.0))
    Methanol_demand, Methanol_e_nom_max = build_product_demand_ts(
        annual_demand        = targets_dict["demand_meoh"],
        mode                 = MeOH_mode,
        snapshots            = snapshots,
        profile_ts           = _load_profile_ts(targets_dict.get("MeOH_profile"), snapshots) if "profile" in MeOH_mode else None,
        n_bins               = MeOH_bins,
        flexibility_fraction = MeOH_flex,
        store_buffer         = store_buffer,
        col_name             = "Methanol demand MWh",
    )

    # ── H2 ────────────────────────────────────────────────────────────────────
    H2_mode = targets_dict.get("H2_demand_mode", "bins_flat")
    H2_bins = int(targets_dict.get("H2_bins", 1))
    H2_flex = float(targets_dict.get("H2_flexibility", 0.0))

    H2_input_demand, H2_e_nom_max = build_product_demand_ts(
        annual_demand        = targets_dict["demand_H2"],
        mode                 = H2_mode,
        snapshots            = snapshots,
        profile_ts           = _load_profile_ts(targets_dict.get("H2_profile"), snapshots) if "profile" in H2_mode else None,
        n_bins               = H2_bins,
        flexibility_fraction = H2_flex,
        store_buffer         = store_buffer,
        col_name             = "H2_demand_MWh",
    )

    # ── Default NG_DK profile (kept in inputs_dict for downstream reference) ──
    try:
        NG_DK_h = _load_profile_ts(None, snapshots) / 24.0  # MWh/day -> MW
    except FileNotFoundError:
        NG_DK_h = None

    return {
        "CH4":              CH4_demand,
        "CH4_e_nom_max":    CH4_e_nom_max,
        "H2":               H2_input_demand,
        "H2_e_nom_max":     H2_e_nom_max,
        "meoh":             Methanol_demand,
        "meoh_e_nom_max":   Methanol_e_nom_max,
        "NG_DK":            NG_DK_h,
    }


def load_input_data():
    """Load the native-resolution CSVs and bring them to the model resolution.

    The model time step is read from ``p.hours_in_period``.  Each file goes
    through :func:`_load_native` (``to_resolution`` -> drop Feb 29 -> relabel).
    """

    hours = p.hours_in_period
    GL_inputs = pd.read_excel(p.GL_input_file, sheet_name='Overview_2', index_col=0)
    GL_eff = GL_inputs_to_eff(GL_inputs)
    Elspotprices = _load_native(p.El_price_input_file, hours)  # currency/MWh
    CF_wind = _load_native(p.CF_wind_input_file, hours)  # MWh/h y
    CF_solar = _load_native(p.CF_solar_input_file, hours)  # MWh/h y
    NG_price_year = _load_native(p.NG_price_year_input_file, hours)  # EUR/MWh
    folder = Path(p.El_price_input_file).parent
    link = softlink_settings(folder)
    if link is not None:
        # PyPSA-Eur soft-link: no grid CO2 intensity per node, and the PyPSA-Eur
        # electricity price already contains the CO2 cost -> no electricity markup
        CO2_emiss_El = pd.DataFrame({"CO2PerMWh": 0.0}, index=hours)
        if link["DH_demand"] == PYPSA_EUR:
            DH_external_demand = softlink_dh_demand(folder, hours)
        else:
            DH_external_demand = _load_native(p.DH_external_demand_input_file, hours, year_agnostic=True)
    else:
        # market prices are nominal: express them in the currency year of the cost data
        # (soft-linked prices are already in it, checked in softlink_settings)
        factor = price_currency_factor(p.El_price_input_file)
        Elspotprices = Elspotprices * factor
        NG_price_year = NG_price_year * factor
        CO2_emiss_El = _load_native(p.CO2emis_input_file, hours)  # t/MWh CO2
        DH_external_demand = _load_native(p.DH_external_demand_input_file, hours, year_agnostic=True)  # MW

    return GL_inputs, GL_eff, Elspotprices, CO2_emiss_El, CF_wind, CF_solar, NG_price_year, DH_external_demand


def softlink_dh_demand(folder, hours) -> pd.DataFrame:
    """District heating demand for a soft-linked run (column ``DH demand MWh``).

    Shape of the district heating load at the PyPSA-Eur node (the load on the
    district heating bus named after the bus, i.e. the DH demand without other
    loads such as industrial heat), scaled so that its peak equals
    ``options.DH.peak capacity`` in n_config.
    """
    loads = _load_native(Path(folder) / "DH_load_input.csv", hours)
    bus = link_scalars(folder).get("district_heating_bus")
    col = bus if bus in loads.columns else loads.columns[0]
    shape = loads[col].astype(float)
    if shape.max() <= 0:
        raise ValueError(f"{folder}: district heating load {col!r} is zero")
    peak = float(n_options.at["DH", "peak capacity"])
    return (shape / shape.max() * peak).to_frame("DH demand MWh")


def check_softlink_currency(scalars, folder) -> None:
    """Stop unless the PyPSA-Eur prices are in the currency year of the cost data.

    Soft-linked prices are not converted: PyPSA-Eur gives them in the ``eur_year``
    of its technology-data version, recorded at extraction.
    """
    eur, target = scalars.get("eur_year"), cost_currency_year()
    if eur is None:
        raise ValueError(f"{folder}: pypsa_eur_link.json has no eur_year (extracted before currency years "
                         f"were recorded); rerun extract_pypsa_eur")
    if int(eur) != target:
        raise ValueError(f"{folder}: PyPSA-Eur prices are in {int(eur)} EUR but the GreenBubble cost data in "
                         f"{target} EUR; use technology-data with the same eur_year")


def softlink_settings(folder, main=None) -> dict | None:
    """Resolved ``pypsa_eur_link.overrides`` for this data folder, or None without soft-link.

    ``main`` holds the main-config values used where an override is null
    (``CO2_cost``, ``CO2_cost_ref_year``). See ``pypsa_eur_link.resolve_overrides``.
    """
    if not check_activation(pypsa_eur_link, _run_cfg.get("prefix"), folder):
        return None
    if rfnbos_dict.get("limit") == "emissions":
        raise ValueError("rfnbos_dict.limit: emissions is not available with PyPSA-Eur soft-linked data "
                         "(no grid CO2 intensity per node); use price, unlimited or disconnected")
    scalars = link_scalars(folder)
    check_softlink_currency(scalars, folder)
    settings = resolve_overrides(pypsa_eur_link.get("overrides"), scalars, main or {})
    settings["scalars"] = scalars
    return settings


def softlink_inputs(folder, idx, targets_dict, link, inputs_dict) -> dict:
    """Inputs that the PyPSA-Eur soft-link sets from ``pypsa_eur_link.overrides``.

    CH4 (bio and e) is sold at the node gas price; premiums are added later.
    """
    folder = Path(folder)
    scalars = link["scalars"]
    out = {
        "CO2 cost": link["CO2_cost"],
        "CO2 cost ref year": link["CO2_cost_ref_year"],
        "pypsa_eur_link": {"tariffs": link["tariffs"], "co2_tax_vent": link["co2_tax_vent"],
                           "node": scalars.get("node"), "planning_year": scalars.get("planning_year")},
    }

    def series(filename):
        return _load_native(folder / filename, idx).iloc[:, 0]

    def value(setting, filename):
        """Price series (EUR/MWh, positive) from the extracted data, or None to keep the main entry."""
        return series(filename) if setting == PYPSA_EUR else None

    dh = value(link["DH_price"], "DH_price_input.csv")
    if dh is not None:
        out["DH_price_ts"] = dh

    if targets_dict["driver"] == "price":
        for key, filename in (("price_H2", "H2_price_input.csv"), ("price_meoh", "Methanol_price_input.csv")):
            s = value(link[key], filename)
            if s is not None:
                out[key] = (-s).to_frame(key)
        gas = inputs_dict["NG_price_year"].iloc[:, 0]       # gas price, the same as buying
        out["price_CH4"] = (-gas.reindex(idx)).to_frame("price_CH4")

    print(f"[pypsa_eur_link] {folder}: node {scalars.get('node')} | CO2 cost {link['CO2_cost']:.1f} EUR/t | "
          f"tariffs {link['tariffs']} | vent taxed {link['co2_tax_vent']} | "
          f"H2 {link['price_H2']} | MeOH {link['price_meoh']} | CH4 gas price | "
          f"DH price {link['DH_price']} | DH demand {link['DH_demand']}")
    return out


def rfnbo_grid_share(snapshots, rules=None):
    """Share of each snapshot in which RFNBO grid import is allowed.

    The price or emission threshold is applied at the data's native resolution
    and the 0/1 result is then averaged to the model step.  At 8 h, a step with
    three allowed hours gets 3/8, instead of a yes/no on the 8 h average.
    Returns None for the ``unlimited`` and ``disconnected`` rules.
    """
    rules = rfnbos_dict if rules is None else rules
    limit = rules.get("limit", "unlimited")
    if limit not in ("price", "emissions"):
        return None
    path = p.El_price_input_file if limit == "price" else p.CO2emis_input_file
    return _load_native(path, snapshots, transform=lambda df: rfnbo_grid_allowed(df, rules))


# ---- DEMANDS for H2, MeOH and El_DK1_GLS

# ----- EXTERNAL ENERGY MARKETS

def remove_feb_29(df):
    # Function to remove February 29 if it's a leap year, works on df and series
    # (tz-naive local dates only; tz-aware data is handled by _drop_local_feb_29)
    # Check if the year is a leap year
    if any((df.index.month == 2) & (df.index.day == 29)):
        # Remove rows where the date is February 29
        df = df[~((df.index.month == 2) & (df.index.day == 29))]
    return df


BASE = "https://api.energidataservice.dk/dataset"

def download_energidata(dataset_name, start_date, end_date, sort_val=None, price_area=None,
                        limit=None, offset=None, timeout=60):
    """
    Robust download from energidataservice.dk returning a DataFrame.
    start_date/end_date formats allowed: yyyy, yyyy-MM, yyyy-MM-dd, yyyy-MM-ddTHH:mm  (DK local time) :contentReference[oaicite:2]{index=2}
    """
    url = f"{BASE}/{dataset_name}"
    params = {"start": start_date, "end": end_date}

    if sort_val:
        # pass without "sort=" prefix
        params["sort"] = sort_val

    if price_area:
        # API expects JSON object, values as arrays is the documented format :contentReference[oaicite:3]{index=3}
        params["filter"] = json.dumps({"PriceArea": [price_area]})

    if limit is not None:
        params["limit"] = int(limit)
    if offset is not None:
        params["offset"] = int(offset)

    r = requests.get(url, params=params, headers={"Accept": "application/json"}, timeout=timeout)

    # If this raises, you'll see the HTTP code (e.g. 429, 502, 504, 400, ...)
    try:
        r.raise_for_status()
    except requests.HTTPError as e:
        # Print a short snippet so you can see what the server actually returned (often HTML)
        snippet = (r.text or "")[:500]
        raise RuntimeError(f"HTTP {r.status_code} from Energi Data Service.\nURL: {r.url}\nBody snippet:\n{snippet}") from e

    # Only parse JSON if it looks like JSON
    ctype = r.headers.get("Content-Type", "")
    if "json" not in ctype.lower():
        snippet = (r.text or "")[:500]
        raise RuntimeError(f"Expected JSON but got Content-Type={ctype}\nURL: {r.url}\nBody snippet:\n{snippet}")

    payload = r.json()
    records = payload.get("records", [])
    return pd.json_normalize(records)


def download_dk_day_ahead_prices(
    start_date,
    end_date,
    price_area="DK1",
    timeout=60,
):
    """
    Downloads day-ahead prices across the dataset switch, at NATIVE resolution:
    - Elspotprices   (hourly)  up to 2025-09-30
    - DayAheadPrices (15-min)  from 2025-10-01

    No resampling is done: a year spanning the switch (2025) simply contains
    hourly rows followed by 15-min rows; :func:`to_resolution` handles that when
    the data is loaded.

    Returns a DF with TimeUTC (tz-aware UTC), PriceArea, SpotPriceEUR,
    SpotPriceDKK, sorted by TimeUTC.  (Sorting is on UTC: local time labels
    repeat during the autumn DST change.)
    """
    cutoff = "2025-10-01T00:00"
    cols = ["TimeUTC", "PriceArea", "SpotPriceEUR", "SpotPriceDKK"]
    dfs = []

    # part A: old dataset (hourly)
    if start_date < cutoff:
        df_a = download_energidata(
            dataset_name="Elspotprices",
            start_date=start_date,
            end_date=min(end_date, cutoff),
            sort_val="HourUTC asc",
            price_area=price_area,
            limit=0,
            timeout=timeout,
        )
        if not df_a.empty:
            dfs.append(df_a.rename(columns={"HourUTC": "TimeUTC"})[cols])

    # part B: new dataset (15-min from Oct 2025)
    if end_date > cutoff:
        df_b = download_energidata(
            dataset_name="DayAheadPrices",
            start_date=max(start_date, cutoff),
            end_date=end_date,
            sort_val="TimeUTC asc",
            price_area=price_area,
            limit=0,
            timeout=timeout,
        )
        if not df_b.empty:
            dfs.append(df_b.rename(columns={
                "DayAheadPriceEUR": "SpotPriceEUR",
                "DayAheadPriceDKK": "SpotPriceDKK",
            })[cols])

    if not dfs:
        return pd.DataFrame()

    out = pd.concat(dfs, ignore_index=True)
    out["TimeUTC"] = pd.to_datetime(out["TimeUTC"], utc=True)
    return (out.drop_duplicates("TimeUTC", keep="last")
               .sort_values("TimeUTC")
               .reset_index(drop=True))


def download_ecb_exchange_rate(currency, start_date, end_date, timeout=60):
    """Daily ECB reference rate, units of ``currency`` per EUR (e.g. GBP/EUR).

    Source: ECB Data Portal (no API key). Rates exist on business days only.
    """
    url = f"https://data-api.ecb.europa.eu/service/data/EXR/D.{currency}.EUR.SP00.A"
    r = requests.get(url, params={"startPeriod": start_date, "endPeriod": end_date, "format": "csvdata"},
                     timeout=timeout)
    r.raise_for_status()
    df = pd.read_csv(StringIO(r.text), usecols=["TIME_PERIOD", "OBS_VALUE"])
    return df.set_index(pd.to_datetime(df["TIME_PERIOD"]))["OBS_VALUE"].sort_index()


def download_gb_day_ahead_prices(year, tz="Europe/London", timeout=60):
    """GB wholesale electricity prices for one local calendar year, in EUR/MWh.

    Source: Elexon BMRS Market Index Data (MID, provider APXMIDP), free and
    without API key. ENTSO-E stopped publishing GB prices after 2020. MID is
    half-hourly and in GBP; it is kept half-hourly (native) and converted to
    EUR with the daily ECB GBP/EUR rate of the local day.

    The window is local 1 January 00:00 to local 1 January 00:00 of the next
    year, so the first and last periods of the local year are included.

    Returns
    -------
    pandas.DataFrame
        Column ``SpotPrice`` (EUR/MWh), half-hourly, indexed by tz-aware UTC
        period starts.
    """
    start_utc = pd.Timestamp(f"{year}-01-01", tz=tz).tz_convert("UTC")
    end_utc = pd.Timestamp(f"{year + 1}-01-01", tz=tz).tz_convert("UTC")

    url = "https://data.elexon.co.uk/bmrs/api/v1/balancing/pricing/market-index"
    parts, t0 = [], start_utc
    while t0 < end_utc:
        t1 = min(t0 + pd.Timedelta(days=6), end_utc)  # API accepts at most 7 days per request
        r = requests.get(url, params={"from": t0.strftime("%Y-%m-%dT%H:%MZ"),
                                      "to": t1.strftime("%Y-%m-%dT%H:%MZ"),
                                      "dataProviders": "APXMIDP"}, timeout=timeout)
        r.raise_for_status()
        parts.append(pd.DataFrame(r.json()["data"]))
        t0 = t1
    mid = pd.concat(parts, ignore_index=True).drop_duplicates("startTime")
    mid["startTime"] = pd.to_datetime(mid["startTime"], utc=True)
    mid.loc[mid["volume"] <= 0, "price"] = np.nan  # no trades -> no price
    price_gbp = mid.set_index("startTime")["price"].sort_index()

    # native half-hourly periods of the local year (continuous UTC axis)
    periods = pd.date_range(start_utc, end_utc, freq="30min", inclusive="left")
    price_gbp = price_gbp.reindex(periods)
    n_missing = int(price_gbp.isna().sum())
    if n_missing > 0.05 * len(price_gbp):
        raise RuntimeError(f"Elexon MID {year}: {n_missing} of {len(price_gbp)} half-hours missing.")
    if n_missing:
        print(f"[preprocess] Elexon MID {year}: interpolating {n_missing} missing half-hours.")
        price_gbp = price_gbp.interpolate("time").ffill().bfill()

    # GBP -> EUR with the ECB rate of the local day (weekends/holidays: last rate)
    local = periods.tz_convert(tz)
    rate = download_ecb_exchange_rate("GBP", f"{year - 1}-12-01", f"{year}-12-31", timeout=timeout)
    days = pd.date_range(rate.index.min(), local[-1].tz_localize(None).normalize(), freq="D")
    rate = rate.reindex(days).ffill()
    gbp_per_eur = rate.reindex(local.tz_localize(None).normalize()).to_numpy()

    return pd.DataFrame({"SpotPrice": price_gbp.to_numpy() / gbp_per_eur}, index=periods)


def download_gb_co2_intensity(year, tz="Europe/London", timeout=60):
    """GB grid CO2 intensity for one local calendar year, in t/MWh.

    Source: NESO Carbon Intensity API (national, Great Britain), free and
    without API key, available from 2018. Values are half-hourly in gCO2/kWh;
    the ``actual`` value is used, the ``forecast`` where ``actual`` is missing.
    Kept half-hourly (native).

    The window is the same as for :func:`download_gb_day_ahead_prices`.

    Returns
    -------
    pandas.DataFrame
        Column ``CO2PerMWh`` (t/MWh), half-hourly, indexed by tz-aware UTC
        period starts.
    """
    start_utc = pd.Timestamp(f"{year}-01-01", tz=tz).tz_convert("UTC")
    end_utc = pd.Timestamp(f"{year + 1}-01-01", tz=tz).tz_convert("UTC")

    rows, t0 = [], start_utc
    while t0 < end_utc:
        t1 = min(t0 + pd.Timedelta(days=30), end_utc)  # API accepts at most 31 days per request
        url = (f"https://api.carbonintensity.org.uk/intensity/"
               f"{t0.strftime('%Y-%m-%dT%H:%MZ')}/{t1.strftime('%Y-%m-%dT%H:%MZ')}")
        r = requests.get(url, headers={"Accept": "application/json"}, timeout=timeout)
        r.raise_for_status()
        for d in r.json()["data"]:
            ci = d["intensity"]
            rows.append((d["from"], ci["actual"] if ci["actual"] is not None else ci["forecast"]))
        t0 = t1
    ci = pd.DataFrame(rows, columns=["from", "gCO2_kWh"]).drop_duplicates("from")
    ci = ci.set_index(pd.to_datetime(ci["from"], utc=True))["gCO2_kWh"].astype(float).sort_index()

    # native half-hourly periods of the local year (continuous UTC axis)
    periods = pd.date_range(start_utc, end_utc, freq="30min", inclusive="left")
    ci = ci.reindex(periods)
    n_missing = int(ci.isna().sum())
    if n_missing > 0.05 * len(ci):
        raise RuntimeError(f"Carbon Intensity API {year}: {n_missing} of {len(ci)} half-hours missing.")
    if n_missing:
        print(f"[preprocess] Carbon Intensity API {year}: interpolating {n_missing} missing half-hours.")
        ci = ci.interpolate("time").ffill().bfill()

    return pd.DataFrame({"CO2PerMWh": ci.to_numpy() / 1000.0},  # g/kWh -> t/MWh
                        index=periods)



tf = TimezoneFinder()

RN_MAX_DATE = pd.Timestamp("2024-12-31").date()
RN_LAST_END_EXCL_UTC = pd.Timestamp("2025-01-01 00:00", tz="UTC")  # end-exclusive


def _rn_get(session, url, params, max_retries=5):
    """GET with automatic retry/backoff on RN 429 rate-limit responses."""
    for attempt in range(max_retries):
        r = session.get(url, params=params)
        if r.status_code == 429:
            wait = 2 ** attempt  # 1, 2, 4, 8, 16 s
            time.sleep(wait)
            continue
        return r
    return r  # return last response if all retries exhausted


def retrieve_renewable_capacity_factors(
    token,
    start_date,
    end_date,
    latitude,
    longitude,
    dataset="merra2",
    return_tz="UTC",  # "UTC" or "local"
):
    """
    Call RN for PV and wind.
    Inputs start_date/end_date are LOCAL time for the location timezone.

    RN API only supports date_to <= 2024-12-31, and date_from must also be <= 2024-12-31.
    We clamp date_to; if date_from is beyond RN_MAX_DATE we raise (wrapper should avoid calling).
    """
    api_base = "https://www.renewables.ninja/api/"
    s = requests.session()
    s.headers = {"Authorization": "Token " + token}

    tzname = tf.timezone_at(lat=latitude, lng=longitude)
    if tzname is None:
        raise ValueError(f"Could not determine timezone for lat={latitude}, lon={longitude}")

    # Inputs are LOCAL time (safe parsing)
    start_local = pd.Timestamp(start_date)
    end_local = pd.Timestamp(end_date)

    if start_local.tzinfo is None:
        start_local = start_local.tz_localize(tzname)
    else:
        start_local = start_local.tz_convert(tzname)

    if end_local.tzinfo is None:
        end_local = end_local.tz_localize(tzname)
    else:
        end_local = end_local.tz_convert(tzname)

    # RN date window (date-based). Clamp to RN coverage.
    date_from_d = start_local.date()
    date_to_d = end_local.date()

    if date_from_d > RN_MAX_DATE:
        raise ValueError(f"RN cannot serve date_from after {RN_MAX_DATE} (got {date_from_d})")
    if date_to_d > RN_MAX_DATE:
        date_to_d = RN_MAX_DATE

    date_from = pd.Timestamp(date_from_d).strftime("%Y-%m-%d")
    date_to = pd.Timestamp(date_to_d).strftime("%Y-%m-%d")

    # --- PV ---
    optimal_tilt = latitude * 0.87 + 3.1
    r = _rn_get(s, api_base + "data/pv", params={
        "lat": latitude,
        "lon": longitude,
        "date_from": date_from,
        "date_to": date_to,
        "dataset": dataset,
        "capacity": 1.0,
        "system_loss": 0.1,
        "tracking": 0,
        "tilt": optimal_tilt,
        "azim": 180,
        "format": "json",
    })
    if r.status_code != 200:
        raise RuntimeError(f"RN pv failed {r.status_code}: {r.text[:2000]}")
    parsed = r.json()
    CF_solar = pd.read_json(StringIO(json.dumps(parsed["data"])), orient="index")
    CF_solar.rename(columns={CF_solar.columns[0]: "CF solar"}, inplace=True)

    # --- Wind ---
    r = _rn_get(s, api_base + "data/wind", params={
        "lat": latitude,
        "lon": longitude,
        "date_from": date_from,
        "date_to": date_to,
        "capacity": 1.0,
        "height": 100,
        "turbine": "Vestas V80 2000",
        "format": "json",
    })
    if r.status_code != 200:
        raise RuntimeError(f"RN wind failed {r.status_code}: {r.text[:2000]}")
    parsed = r.json()
    CF_wind = pd.read_json(StringIO(json.dumps(parsed["data"])), orient="index")
    CF_wind.rename(columns={CF_wind.columns[0]: "CF wind"}, inplace=True)

    # RN timestamps are UTC
    CF_solar.index = pd.to_datetime(CF_solar.index).tz_localize("UTC")
    CF_wind.index = pd.to_datetime(CF_wind.index).tz_localize("UTC")

    # Clip in UTC using local intent converted to UTC
    start_utc = start_local.tz_convert("UTC")
    end_utc = end_local.tz_convert("UTC")
    CF_solar = CF_solar.loc[(CF_solar.index >= start_utc) & (CF_solar.index < end_utc)]
    CF_wind = CF_wind.loc[(CF_wind.index >= start_utc) & (CF_wind.index < end_utc)]

    if return_tz == "local":
        CF_solar.index = CF_solar.index.tz_convert(tzname)
        CF_wind.index = CF_wind.index.tz_convert(tzname)

    return CF_solar, CF_wind


def retrieve_renewable_capacity_factors_with_fallback(
    RN_token,
    start_date,
    end_date,
    latitude,
    longitude,
    dataset="merra2",
    out_timezone=None,
):
    """
    Wrapper when inputs are ALWAYS LOCAL time for the location.

    Rule:

    - If start_local.date() >= 2025-01-01, do NOT call RN at all (RN would reject).
      Instead replay all hours from 2024 and shift forward.
    - If start_local.date() <= 2024-12-31, fetch that portion from RN (clamped),
      and replay the rest if needed.

    Output:

    - Complete hourly series on an expected UTC grid, then converted to out_timezone
      (default: the local time zone of the site).
    """
    tzname = tf.timezone_at(lat=latitude, lng=longitude)
    if tzname is None:
        raise ValueError(f"Could not determine timezone for lat={latitude}, lon={longitude}")
    if out_timezone is None:
        out_timezone = tzname

    # Inputs are LOCAL time
    start_local = pd.Timestamp(start_date)
    end_local = pd.Timestamp(end_date)

    if start_local.tzinfo is None:
        start_local = start_local.tz_localize(tzname)
    else:
        start_local = start_local.tz_convert(tzname)

    if end_local.tzinfo is None:
        end_local = end_local.tz_localize(tzname)
    else:
        end_local = end_local.tz_convert(tzname)

    # Expected hourly UTC index for [start, end)
    start_utc = start_local.tz_convert("UTC")
    end_utc = end_local.tz_convert("UTC")
    expected_utc = pd.date_range(start_utc, end_utc, freq="h", inclusive="left", tz="UTC")

    parts_solar, parts_wind = [], []

    # ---------- Supported part: only if local start date is within RN coverage ----------
    if start_local.date() <= RN_MAX_DATE:
        # cap the RN portion to end of RN coverage in local time
        rn_end_local = RN_LAST_END_EXCL_UTC.tz_convert(tzname)
        end_ok_local = min(end_local, rn_end_local)

        if start_local < end_ok_local:
            CF_s, CF_w = retrieve_renewable_capacity_factors(
                RN_token,
                start_local.strftime("%Y-%m-%d %H:%M"),
                end_ok_local.strftime("%Y-%m-%d %H:%M"),
                latitude,
                longitude,
                dataset=dataset,
                return_tz="UTC",
            )
            parts_solar.append(CF_s)
            parts_wind.append(CF_w)

    # ---------- Overflow: anything beyond RN coverage (or all of it if start is 2025+) ----------
    # Determine overflow in UTC
    overflow_start_utc = max(start_utc, RN_LAST_END_EXCL_UTC)
    if end_utc > overflow_start_utc:
        overflow_idx = pd.date_range(overflow_start_utc, end_utc, freq="h", inclusive="left", tz="UTC")
        n = len(overflow_idx)

        mapped_end_utc = RN_LAST_END_EXCL_UTC
        mapped_start_utc = mapped_end_utc - pd.Timedelta(hours=n)

        mapped_start_local = mapped_start_utc.tz_convert(tzname).strftime("%Y-%m-%d %H:%M")
        mapped_end_local = mapped_end_utc.tz_convert(tzname).strftime("%Y-%m-%d %H:%M")

        CF_s_24, CF_w_24 = retrieve_renewable_capacity_factors(
            RN_token,
            mapped_start_local,
            mapped_end_local,
            latitude,
            longitude,
            dataset=dataset,
            return_tz="UTC",
        )

        shift = overflow_start_utc - mapped_start_utc
        CF_s_24 = CF_s_24.copy()
        CF_w_24 = CF_w_24.copy()
        CF_s_24.index = CF_s_24.index + shift
        CF_w_24.index = CF_w_24.index + shift

        parts_solar.append(CF_s_24)
        parts_wind.append(CF_w_24)

    # Combine + force complete grid
    CF_solar_utc = pd.concat(parts_solar).sort_index().reindex(expected_utc)
    CF_wind_utc = pd.concat(parts_wind).sort_index().reindex(expected_utc)

    # Fix edge NaNs from date-based RN windows
    CF_solar_utc = CF_solar_utc.ffill().bfill()
    CF_wind_utc = CF_wind_utc.ffill().bfill()

    # Convert to requested output timezone
    CF_solar = CF_solar_utc.copy()
    CF_wind = CF_wind_utc.copy()
    CF_solar.index = CF_solar.index.tz_convert(out_timezone)
    CF_wind.index = CF_wind.index.tz_convert(out_timezone)

    return CF_solar, CF_wind


def retrive_entsoe_el_demand(API_KEY, start_day, end_day, country_code):
    """function that retrives historical el demand with hourly resolution from a specific bidding zone"""
    # NOTE: list of country codes available here: https://github.com/EnergieID/entsoe-py/blob/master/entsoe/mappings.py

    client = EntsoePandasClient(api_key= API_KEY)

    start = pd.Timestamp(start_day, tz='Europe/Brussels')
    end = pd.Timestamp(end_day, tz='Europe/Brussels')

    ts = client.query_load(country_code, start=start, end=end)

    return ts


def build_dh_profile(dh_peak_capacity: float = None, path=None):
    """Build the district-heating demand profile from DMI temperature data.

    The profile is derived from fixed 2019 Skive weather data, so it is
    year-agnostic and lives in ``data/common/``.  It is stored hourly (the
    native resolution of the DMI data) on wall clocked index; :func:`load_input_data`
    brings it to the model resolution.  Skipped if the file already exists, to
    avoid re-reading the local DMI files on non-EU (e.g. California) machines
    where ``p.DH_data_folder`` may be absent.

    Parameters
    ----------
    dh_peak_capacity : float, optional
        Reference peak DH demand (MW).  Defaults to ``p.DH_Skive_Capacity``.
    path : str or Path, optional
        Output file; defaults to ``data/common/DH_external_demand_input.csv``.

    Returns
    -------
    pathlib.Path
        Location of the DH profile CSV.

    Notes
    -----
    The ``"DH demand MWh"`` column is a power in MW (capacity factor x peak
    capacity), so its value does not depend on the model time step.
    """
    path = Path(path) if path else _DH_PROFILE_PATH
    if path.exists():
        print(f"[preprocess] Skipping DH demand — {path} already exists.")
        return path

    # https://www.dmi.dk/friedata/observationer/
    data_folder = p.DH_data_folder
    name_files = os.listdir(data_folder)
    DH_Skive = pd.DataFrame()

    for name in name_files:
        df_temp_2 = pd.read_csv(os.path.join(data_folder, name), sep=';', usecols=['DateTime', 'Middeltemperatur'])
        DH_Skive = pd.concat([DH_Skive, df_temp_2])

    DH_Skive = DH_Skive.drop_duplicates(subset='DateTime', keep='first')
    DH_Skive = DH_Skive.sort_values(by=['DateTime'], ascending=True)
    DH_Skive['DateTime'] = pd.to_datetime(DH_Skive['DateTime'])
    DH_Skive['DateTime'] = pd.to_datetime(DH_Skive['DateTime'].dt.strftime("%Y-%m-%d %H:%M:%S+00:00"))
    hours_in_2019 = pd.date_range('2019-01-01T00:00' + 'Z', '2020-01-01T00:00' + 'Z', freq='h')
    hours_in_2019 = hours_in_2019.drop(hours_in_2019[-1])
    DH_Skive = DH_Skive.set_index("DateTime").reindex(hours_in_2019)

    DH_max_capacity = dh_peak_capacity if dh_peak_capacity is not None else p.DH_Skive_Capacity  # MW
    # source: https://ens.dk/sites/ens.dk/files/Statistik/denmarks_heat_supply_2020_eng.pdf
    DH_Tamb_min = p.DH_Tamb_min  # minimum outdoor temp --> maximum Capacity Factor
    DH_Tamb_max = p.DH_Tamb_max  # maximum outdoor temp--> capacity Factor = 0
    CF_DH = (DH_Tamb_max - DH_Skive['Middeltemperatur'].values) / (DH_Tamb_max - DH_Tamb_min)
    CF_DH[CF_DH < 0] = 0
    DH_Skive['Capacity Factor DH'] = CF_DH
    # adjust for base load in summer months due to sanitary water
    # assumption: mean heat load in January/July = 6 (from Aarhus data).
    DH_CFmean_Jan = np.mean(DH_Skive.loc['2019-01', 'Capacity Factor DH'])
    DH_CFbase_load = DH_CFmean_Jan / 4
    DH_Skive['Capacity Factor DH'] = DH_Skive['Capacity Factor DH'] + DH_CFbase_load
    DH_Skive['DH demand MWh'] = DH_Skive['Capacity Factor DH'] * DH_max_capacity
    DH_Skive = DH_Skive.interpolate(method='linear')

    _COMMON_DIR.mkdir(parents=True, exist_ok=True)
    _write_native(DH_Skive, path)  # MW, hourly, UTC index
    return path


def preprocess_energy_data(year: int = None, dh_peak_capacity: float = None) -> None:
    """Download and preprocess all energy-market inputs for one price year.

    Fetches data from the Energi Data Service API (electricity spot prices,
    CO₂ emission intensities, natural gas prices, district-heating demand)
    and from the Renewables.ninja API (wind and solar capacity factors), then
    writes all results as semicolon-delimited CSV files to
    the folder given by :func:`scripts.parameters.input_data_folder`.

    Electricity prices come from Energi Data Service for DK_1/DK_2 and from
    Elexon for GB. Grid CO₂ intensity comes from Energi Data Service for
    DK_1/DK_2 and from the NESO Carbon Intensity API for GB; other zones raise
    ``NotImplementedError`` unless the CSV is provided by hand.
    All series cover the local calendar year of the bidding zone.

    Every series is stored at its native resolution on a unique, tz-aware UTC
    index (including Feb 29 in leap years).  Nothing is resampled here;
    :func:`load_input_data` brings the series to the model resolution and drops
    Feb 29.

    Parameters
    ----------
    year : int, optional
        Energy-price year to preprocess (e.g. ``2023``).  Defaults to
        ``En_price_year`` from ``config.yaml`` when *None*.
    dh_peak_capacity : float, optional
        Reference peak DH demand (MW) used to scale the temperature-based
        capacity-factor profile.  Overrides ``parameters.DH_Skive_Capacity``
        when provided; read from ``n_config.default.yaml → options.DH.peak
        capacity`` by the Snakemake wrapper.

    Returns
    -------
    None
        All outputs are written to CSV files; nothing is returned.

    Raises
    ------
    requests.HTTPError
        If an API request fails after retries.

    Notes
    -----
    * DK electricity prices are downloaded in DKK and converted to EUR
      using ``EUR_to_DKK`` from ``config.yaml``.
    * Some CSV outputs are not used by every network configuration but are
      always written to avoid downstream ``FileNotFoundError`` exceptions.
    """
    # --- Year-specific setup (supports multi-year stochastic preprocessing) ---
    _year = int(year) if year is not None else En_price_year
    _zone = p.market_zone(_year)  # can change between years (e.g. Italy 2021)
    _folder = p.input_data_folder(_year, _zone)
    os.makedirs(_folder, exist_ok=True)
    El_price_input_file           = f'{_folder}/Elspotprices_input.csv'
    CO2emis_input_file            = f'{_folder}/CO2emis_input.csv'
    NG_price_year_input_file      = f'{_folder}/NG_price_year_input.csv'
    CF_wind_input_file            = f'{_folder}/CF_wind.csv'
    CF_solar_input_file           = f'{_folder}/CF_solar.csv'
    # -------------------------------------------------------------------------
    """ Dates (local calendar year, end exclusive)"""
    start_date = f"{_year}-01-01"
    end_date = f"{_year + 1}-01-01"

    '''El spot prices - EUR/MWh, native resolution, UTC index'''
    if not Path(El_price_input_file).exists() and _zone == 'GB':
        Elspotprices = download_gb_day_ahead_prices(_year)
        _write_native(Elspotprices, El_price_input_file)  # EUR/MWh, half-hourly
    elif not Path(El_price_input_file).exists():
        if _zone not in ('DK_1', 'DK_2'):
            raise NotImplementedError(
                f"No electricity price source for bidding zone {_zone!r}. "
                f"Available: DK_1, DK_2 (Energi Data Service) and GB (Elexon).")
        Elspotprices_data = download_dk_day_ahead_prices(
            start_date=start_date,
            end_date=end_date,
            price_area=_zone.replace('_', ''),
            timeout=60)

        Elspotprices = Elspotprices_data.set_index('TimeUTC')[['SpotPriceEUR']]
        Elspotprices = Elspotprices.rename(columns={'SpotPriceEUR': 'SpotPrice'})
        _write_native(Elspotprices, El_price_input_file)  # EUR/MWh, hourly then 15-min (2025)
    else:
        print(f"[preprocess] Skipping Elspotprices download — {El_price_input_file} already exists.")

    '''CO2 emission from El Grid (Energi Data Service for DK1/DK2, NESO for GB)'''
    # DeclarationEmissionHour was removed from the API; DeclarationGridEmission covers all years
    if not Path(CO2emis_input_file).exists() and _zone == 'GB':
        CO2_emiss_El = download_gb_co2_intensity(_year)
        _write_native(CO2_emiss_El, CO2emis_input_file)  # t/MWh, half-hourly
    elif not Path(CO2emis_input_file).exists():
        if _zone not in ('DK_1', 'DK_2'):
            raise NotImplementedError(
                f"No grid CO2 intensity source for bidding zone {_zone!r} (DK_1, DK_2, GB). "
                f"Provide {CO2emis_input_file} by hand.")
        CO2emis_data = download_energidata(
            dataset_name='DeclarationGridEmission',
            start_date=start_date,
            end_date=end_date,
            sort_val="HourUTC asc",
            price_area=_zone.replace('_', ''),
            limit=0
        )
        # Stored as downloaded (hourly) on the UTC axis, the same convention as the
        # electricity prices.  Only NaN values are interpolated; missing hours are
        # held by to_resolution when the file is loaded.
        co = CO2emis_data.query("FuelAllocationMethod == '125%'")[['HourUTC', 'CO2PerkWh']].copy()
        co['HourUTC'] = pd.to_datetime(co['HourUTC'], utc=True)
        co = (co.sort_values('HourUTC')
                .drop_duplicates('HourUTC', keep='first')
                .set_index('HourUTC')['CO2PerkWh'])
        co = co.interpolate('time').ffill().bfill()
        co = co / 1000.0  # t/MWh
        CO2_emiss_El = pd.DataFrame({'CO2PerMWh': co.values}, index=co.index)
        _write_native(CO2_emiss_El, CO2emis_input_file)
    else:
        print(f"[preprocess] Skipping CO2 emissions download — {CO2emis_input_file} already exists.")

    # NG prices depending on the year
    ''' NG prices prices in DKK/kWh or EUR/kWH'''
    if not Path(NG_price_year_input_file).exists():
        if _zone not in ('DK_1', 'DK_2'):
            print(f"[preprocess] WARNING: NG prices are the Danish / THE hub series; "
                  f"used as a proxy for bidding zone {_zone}.")
        if _year <= 2022:
            # due to different structure of Energinet dataset for the year 2019 and 2022
            # (monthly prices, stored as one row per month start)
            dataset_name = 'GasMonthlyNeutralPrice'
            sort_val = "Month ASC"
            NG_price_year = download_energidata(
                dataset_name=dataset_name,
                start_date=start_date,
                end_date=end_date,
                sort_val=sort_val,
                price_area='',
                limit=0
            )
            NG_price_col_name = 'Neutral gas price ' + 'EUR' + '/MWh'
            NG_price_year.rename(columns={'MonthlyNeutralGasPriceDKK_kWh': NG_price_col_name}, inplace=True)
            NG_price_year.index = _local_to_utc(NG_price_year['Month']) # or , tz="Etc/GMT-1") to keep same as old code?
            NG_price_year = NG_price_year.drop(columns='Month')
            NG_price_year[NG_price_col_name] = NG_price_year[NG_price_col_name] * 1000 / EUR_to_DKK  # coversion to €/MWh

        elif _year > 2022:
            # due to different structure of Energinet dataset for the year 2019 and 2022
            # (daily prices, stored as one row per gas day)
            dataset_name = 'GasDailyBalancingPrice'
            sort_val = "GasDay ASC"
            THE_daily_NG_prices = download_energidata(
                dataset_name=dataset_name,
                start_date=start_date,
                end_date=end_date,
                sort_val=sort_val,
                price_area='',
                limit=0
            )

            # --- Compute EUR/MWh
            THE_daily_NG_prices["THE_NG_pricesEUR_MWh"] = (
                    THE_daily_NG_prices["THEPriceDKK_kWh"] * 1000
                    / THE_daily_NG_prices["ExchangeRateEUR_DKK"] * 100
            )

            # --- GasDay is a local (Danish) date: parse, normalize to midnight, convert to UTC
            gas_day = pd.to_datetime(THE_daily_NG_prices["GasDay"], errors="coerce").dt.floor("D")
            THE_daily_NG_prices.index = _local_to_utc(gas_day) # or , tz="Etc/GMT-1") to keep same as old code?
            THE_daily_NG_prices = THE_daily_NG_prices.sort_index()

            # --- Final series
            NG_price_year = THE_daily_NG_prices[["THE_NG_pricesEUR_MWh"]].copy()

        NG_price_year = NG_price_year.interpolate(method='time')
        _write_native(NG_price_year, NG_price_year_input_file)  # €/MWh, monthly or daily
    else:
        print(f"[preprocess] Skipping NG price download — {NG_price_year_input_file} already exists.")

    '''  Estimated NG Demand DK '''
    # source: https://www.energidataservice.dk/tso-gas/Gasflow
    # used to create a profile for H2 demand - if required.
    _COMMON_DIR.mkdir(parents=True, exist_ok=True)
    if not _DEFAULT_PROFILE_PATH.exists():
        dataset_name = 'Gasflow'
        sort_val = "GasDay"  # 'sort=HourDK%20asc'
        NG_demand_DK_data = download_energidata(
            dataset_name=dataset_name,
            start_date=start_date,  # "2025-01-01",
            end_date=end_date,  # "2026-01-01",
            sort_val=sort_val,
            price_area='',
            limit=0
        )
        #NG_demand_DK_data = download_energidata(dataset_name, start_date, end_date, sort_val, filter_area)
        NG_demand_DK = NG_demand_DK_data[['GasDay', 'KWhToDenmark']].copy()
        NG_demand_DK['KWhToDenmark'] = NG_demand_DK['KWhToDenmark'] / -1000  # kWh-> MWh
        NG_demand_DK.rename(columns={'KWhToDenmark': 'NG Demand DK MWh'}, inplace=True)
        NG_demand_DK['GasDay'] = pd.to_datetime(NG_demand_DK['GasDay'])
        NG_demand_DK['GasDay'] = pd.to_datetime(NG_demand_DK['GasDay']).dt.tz_localize(None)
        NG_demand_DK.set_index('GasDay', inplace=True)
        NG_demand_DK = remove_feb_29(NG_demand_DK)
        # Save to data/common/ as the year-agnostic seasonal demand profile (daily)
        NG_demand_DK.to_csv(_DEFAULT_PROFILE_PATH, sep=';')
    else:
        print(f"[preprocess] Skipping NG demand download — {_DEFAULT_PROFILE_PATH} already exists.")

    '''District heating data'''
    build_dh_profile(dh_peak_capacity)

    '''Onshore Wind and Solar Capacity Factors'''
    # Download CF for wind and solar corresponding to the energy year
    if not (Path(CF_wind_input_file).exists() and Path(CF_solar_input_file).exists()):
        if not p.RN_token:
            raise RuntimeError(
                f"CF_wind.csv / CF_solar.csv are missing for year {_year} and RN_TOKEN is not set.\n"
                f"Either copy .env.example → .env and add your Renewables.ninja token,\n"
                f"or place pre-downloaded CF files in {_folder}/"
            )
        # TODO remove fallback function: when RN data for 2025 are available
        #CF_solar, CF_wind = retrieve_renewable_capacity_factors(p.RN_token, start_date, end_date, latitude, longitude)
        CF_solar, CF_wind = retrieve_renewable_capacity_factors_with_fallback(
            p.RN_token,
            start_date,
            end_date,
            latitude,
            longitude,
            out_timezone="UTC",
        )
        _write_native(CF_wind, CF_wind_input_file)  # hourly (RN native)
        _write_native(CF_solar, CF_solar_input_file)
    else:
        print(f"[preprocess] Skipping CF download — {CF_wind_input_file} and {CF_solar_input_file} already exist.")

    return


# ---- Pre-processing for PyPSA network

def prepare_all_inputs(targets_dict: dict, CO2_cost: float,
                       CO2_cost_ref_year: float, max_RE_to_grid: float) -> dict:
    """Load preprocessed CSVs and assemble the network input dictionary.

    Calls all lower-level loaders and demand builders and packages their
    outputs into the single ``inputs_dict`` consumed by
    :func:`scripts.prepare_network.build_network`.

    Parameters
    ----------
    targets_dict : dict
        Demand targets keyed by carrier name (``"demand_H2"``,
        ``"demand_CH4"``, ``"demand_meoh"``) and demand driver
        (``"driver"``).  Corresponds to the ``targets`` block in
        ``config.yaml``.
    CO2_cost : float
        CO₂ price in EUR/t used for the current optimisation scenario.
    CO2_cost_ref_year : float
        CO₂ price in the reference (historical) year, used to scale
        time-series cost signals.
    max_RE_to_grid : float
        Maximum fraction of renewable electricity that may be exported to
        the grid (0–1).

    Returns
    -------
    dict
        ``inputs_dict`` with the following keys (each value is a
        :class:`pandas.DataFrame` or scalar), all on the model snapshot index:

        * ``"GL_inputs"`` — GreenLab energy/material flow table
        * ``"GL_eff"`` — bus-to-bus efficiency DataFrame
        * ``"Elspotprices"`` — electricity spot prices (EUR/MWh)
        * ``"CO2_emiss_El"`` — CO₂ emission intensity (t/MWh)
        * ``"CF_wind"`` — wind capacity factors
        * ``"CF_solar"`` — solar capacity factors
        * ``"NG_price_year"`` — natural gas price (EUR/MWh)
        * ``"DH_external_demand"`` — district-heating demand (MW)
        * ``"demands"`` — sub-dict with H₂, bioCH₄ and MeOH demand series
        * ``"CO2_cost"`` — CO₂ price scalar (EUR/t)
        * ``"max_RE_to_grid"`` — grid export fraction scalar
    """

    # load the inputs from CSV files
    GL_inputs, GL_eff, Elspotprices, CO2_emiss_El, CF_wind, CF_solar, NG_price_year, DH_external_demand = load_input_data()

    '''Build all demands'''
    # build demands TS (considers targets_dict['driver'])
    demands = build_demands_TS(targets_dict)
    NG_DK = demands['NG_DK']

    H2_input_demand   = demands['H2']
    CH4_demand        = demands['CH4']
    Methanol_demand   = demands['meoh']

    inputs_dict = {
        'GL_inputs':               GL_inputs,
        'GL_eff':                  GL_eff,
        'Elspotprices':            Elspotprices,
        'CO2_emiss_El':            CO2_emiss_El,
        'RFNBO_grid_share':        rfnbo_grid_share(p.hours_in_period),
        'CH4_demand':              CH4_demand,
        'CH4_store_e_nom_max':     demands['CH4_e_nom_max'],
        'CF_wind':                 CF_wind,
        'CF_solar':                CF_solar,
        'NG_price_year':           NG_price_year,
        'Methanol_input_demand':   Methanol_demand,
        'Methanol_store_e_nom_max': demands['meoh_e_nom_max'],
        'NG_demand_DK':            NG_DK,
        'DH_external_demand':      DH_external_demand,
        'H2_input_demand':         H2_input_demand,
        'H2_store_e_nom_max':      demands['H2_e_nom_max'],
        'CO2 cost':                CO2_cost,
        'CO2 cost ref year':       CO2_cost_ref_year,
        'max_RE_to_grid':          max_RE_to_grid,
    }

    if targets_dict["driver"] == "price":
        idx = Elspotprices.index  # <- align with scenario/year data

        prices = {
            "price_H2": targets_dict["price_H2"],
            "price_meoh": targets_dict["price_meoh"],
            "price_CH4": targets_dict["price_CH4"],
        }

        price_ts = {
            k: pd.Series(-float(v), index=idx).to_frame(k)
            for k, v in prices.items()
            if isinstance(v, (int, float))
        }
        inputs_dict.update(price_ts)

    # PyPSA-Eur soft-link: entries replaced by pypsa_eur_link.overrides
    folder = Path(p.El_price_input_file).parent
    link = softlink_settings(folder, main={"CO2_cost": CO2_cost, "CO2_cost_ref_year": CO2_cost_ref_year})
    if link is not None:
        inputs_dict.update(softlink_inputs(folder, Elspotprices.index, targets_dict, link, inputs_dict))

    # Premiums
    inputs_dict['premium_bioCH4'] = float(targets_dict.get('premium_bioCH4', 0.0))
    inputs_dict['premium_eCH4']   = float(targets_dict.get('premium_eCH4', 0.0))
    inputs_dict['premium_eMeOH']  = float(targets_dict.get('premium_eMeOH', 0.0))

    return inputs_dict

# if __name__ == "__main__":
#     print("Starting preprocessing...")
#     prepare_all_inputs()
#     print("Finished preprocessing.")