# SPDX-License-Identifier: MIT
"""General-purpose helper functions for the GreenBubble model.

This module provides utilities used across the network-building, solving and
post-processing stages:

* **Snapshot utilities** — :func:`build_snapshots` constructs the UTC-naive
  hourly index shared by all components.
* **Techno-economic helpers** — :func:`annuity`, :func:`read_costs`,
  :func:`prepare_costs` and related functions build the cost DataFrame
  consumed by :func:`scripts.prepare_network.build_network`.
* **Location helpers** — :func:`is_eu_or_us` resolves the project site to a
  cost region (EU or US) via reverse geocoding.
* **Network solve helpers** — :func:`build_model_solve_network`,
  :func:`export_network` and related functions wrap the Linopy optimisation
  call and handle solver profiles.
* **Stochastic consistency checks** — :func:`assert_stochastic_schema_consistent`
  validates multi-scenario network structure after scenario coupling.

.. note::
   This module intentionally imports ``scripts.config`` at the top level.
   Any call that changes ``config`` variables before importing ``helpers``
   (e.g. in Snakemake wrappers) will see the updated values.
"""

import pandas as pd
import numpy as np
import pypsatopo
from scripts.config import En_price_year, n_flags, discount_rate, outputs_folder, CO2_cost_ref_year, max_RE_to_grid, tariffs_dict, stochastic
import pickle as pkl
from scripts.solver_profiles import SOLVER_PROFILES
import yaml
from copy import deepcopy
import inspect, datetime as dt
from pathlib import Path
import xarray as xr
import calendar
import os
import time
import reverse_geocoder as rg
import warnings
import pypsa
import re


def assert_stochastic_schema_consistent(n: "pypsa.Network", where: str = "") -> None:
    """Assert that stochastic network time-varying DataFrames have valid column keys.

    For stochastic networks the time-series attributes (``buses_t``,
    ``generators_t``, etc.) use a :class:`pandas.MultiIndex` with
    ``(scenario, component_name)`` levels.  This function verifies that every
    component name referenced in those DataFrames exists in the corresponding
    static component table.

    Parameters
    ----------
    n : pypsa.Network
        The (possibly stochastic) PyPSA network to validate.
    where : str, optional
        Descriptive label included in error messages to identify the call
        site (e.g. ``"after create_scenarios"``).

    Raises
    ------
    RuntimeError
        If any time-series column references a component that is not present
        in the corresponding static table index.
    """
    # For stochastic networks, every *_t DataFrame with (scenario,name) columns
    # must reference entries that exist in the corresponding component table index.
    checks = [
        ("buses",      getattr(getattr(n, "buses_t", None), "marginal_price", None)),
        ("generators", getattr(getattr(n, "generators_t", None), "p_max_pu", None)),
        ("generators", getattr(getattr(n, "generators_t", None), "p", None)),
        ("loads",      getattr(getattr(n, "loads_t", None), "p_set", None)),
        ("links",      getattr(getattr(n, "links_t", None), "marginal_cost", None)),
        ("links",      getattr(getattr(n, "links_t", None), "p_max_pu", None)),
    ]

    for comp, df in checks:
        if df is None or not hasattr(df, "columns"):
            continue
        if not isinstance(df.columns, pd.MultiIndex):
            continue

        comp_idx = getattr(getattr(n, comp), "index", None)
        if comp_idx is None:
            continue

        # Must be same key space: df.columns ⊆ component index
        missing = df.columns.difference(comp_idx)
        if len(missing):
            ex = missing[:10].tolist()
            raise RuntimeError(
                f"[{where}] {comp}_t has columns not in n.{comp}.index. "
                f"Example missing keys: {ex}\n"
                f"df.columns.names={df.columns.names}, n.{comp}.index.names={getattr(comp_idx,'names',None)}"
            )
####



# -------NETWORK ----
def build_snapshots(year: int, freq: str = "1h"):
    """Build the UTC-naive hourly snapshot index for a calendar year.

    Leap days (Feb 29) are dropped so that all years share the same
    8 760-hour structure and downstream array operations stay consistent.

    Parameters
    ----------
    year : int
        Calendar year (e.g. ``2023``).

    Returns
    -------
    snapshots : pandas.DatetimeIndex
        given freq, tz-naive index from ``{year}-01-01 00:00`` to
        ``{year}-12-31 23:00`` (inclusive), with Feb 29 removed for
        leap years.
    start : str
        ISO start string ``"{year}-01-01 00:00"``.
    end : str
        ISO end string ``"{year+1}-01-01 00:00"`` (exclusive upper bound).
    """
    step = pd.Timedelta(freq)
    # Must be an integer multiple of 15 min
    if step % pd.Timedelta("15min") != pd.Timedelta(0):
        raise ValueError(
            f"freq={freq!r} must be a multiple of 15 minutes."
        )
    # Must divide evenly into 24 h
    if pd.Timedelta("24h") % step != pd.Timedelta(0):
        raise ValueError(
            f"freq={freq!r} must divide evenly into 24 hours."
        )

    start = f"{year}-01-01 00:00"
    end = f"{year+1}-01-01 00:00"

    snapshots = pd.date_range(start, end, freq=freq, inclusive="left")

    if calendar.isleap(year):
        snapshots = snapshots[
            ~((snapshots.month == 2) & (snapshots.day == 29))
        ]

    return snapshots, start, end

def rfnbo_grid_allowed(values, rfnbos_dict):
    """1.0 where grid electricity counts as renewable under the RFNBO rule, else 0.0.

    ``values`` are spot prices (limit ``price``) or grid emission factors
    (limit ``emissions``).  Missing values count as not allowed.
    """
    limit = rfnbos_dict.get("limit", "unlimited")
    thr = rfnbos_dict["price_threshold" if limit == "price" else "emission_threshold"]
    return (values <= thr).astype(float)


def add_el_grid_import_RFNBOs(inputs_dict, rfnbos_dict):
    """
    Return a 1-col DataFrame (0/1) limiting grid electricity for RFNBO compliance.

    inputs_dict must contain:
      - "Elspotprices": pd.Series or 1-col DataFrame
      - "CO2_emiss_El": pd.Series or 1-col DataFrame
    and may contain:
      - "RFNBO_grid_share": share of each snapshot in which grid import is
        allowed, with the threshold applied at the data's native resolution
        (see ``preprocessing.rfnbo_grid_share``).  Without it, the threshold is
        applied to the snapshot averages.
    """

    Elspotprices   = inputs_dict["Elspotprices"]            # DataFrame
    CO2_emiss_El = inputs_dict['CO2_emiss_El']
    idx= Elspotprices.index

    # RFNBO rule
    limit = rfnbos_dict.get("limit", "unlimited")

    if limit == "unlimited":
        p_max_pu = pd.Series(1.0, index=idx)

    elif limit in ("price", "emissions"):
        share = inputs_dict.get("RFNBO_grid_share")
        if share is None:
            share = rfnbo_grid_allowed(Elspotprices if limit == "price" else CO2_emiss_El,
                                       rfnbos_dict)
        p_max_pu = share.iloc[:, 0] if isinstance(share, pd.DataFrame) else share

    elif limit == "disconnected" :
        p_max_pu = pd.Series(0.0, index=idx)

    else:
        raise ValueError(f"Unknown RFNBO limit rule: {limit!r}")

    return p_max_pu

def ensure_bus(n, name, *, carrier="Heat", unit="MW"):
    if name not in n.buses.index:
        n.add("Bus", name, carrier=carrier, unit=unit)


def ensure_carrier(n, name):
    if name not in n.carriers.index:
        n.add("Carrier", name)
# -------TECHNO-ECONOMIC DATA & ANNUITY
def annuity(n: float, r: float) -> float:
    """Calculate the annuity factor for a capital investment.

    Parameters
    ----------
    n : float
        Asset lifetime in years.
    r : float
        Annual discount rate as a fraction (e.g. ``0.05`` for 5 %).

    Returns
    -------
    float
        Annuity factor.  Multiply by investment cost to get the annualised
        capital cost, e.g. ``annuity(20, 0.05) * 1000`` → EUR/kW/year.

    Examples
    --------
    >>> annuity(20, 0.05) * 20
    1.5976...
    """

    if r > 0:
        return r / (1. - 1. / (1. + r) ** n)
    else:
        return 1 / n

def dict_to_costs_df(tech_inputs: dict, target_columns=None) -> pd.DataFrame:
    """
    Convert a dict like::

        {('technology','parameter'): {'value':..., 'unit':..., ...}, ...}

    into a MultiIndex DataFrame with index names ['technology','parameter'].

    Any missing target columns are added as NaN; extra keys are kept unless
    target_columns is provided (then we align to that set).
    """
    # Build DF from the inner dicts
    df_new = pd.DataFrame.from_dict(tech_inputs, orient='index')
    # Ensure a proper MultiIndex with names
    df_new.index = pd.MultiIndex.from_tuples(df_new.index, names=['technology', 'parameter'])

    if target_columns is not None:
        # add any missing columns from target
        for col in target_columns:
            if col not in df_new.columns:
                df_new[col] = np.nan
        # drop extra columns not in target (comment this if you want to keep them)
        df_new = df_new[target_columns]

    return df_new


def is_eu_or_us(lat: float, lon: float) -> str:
    """Determine whether a geographic location is in the EU or the US.

    Uses reverse geocoding to look up the ISO country code and classifies
    it as ``"EU"``, ``"US"``, or ``"OTHER"``.  ``"EU"`` means a European site
    that uses the European technology data: the 27 member states plus the
    other European countries in the ENTSO-E area (GB, Norway, Switzerland, ...).

    Parameters
    ----------
    lat : float
        Latitude in decimal degrees.
    lon : float
        Longitude in decimal degrees.

    Returns
    -------
    str
        ``"EU"`` if the location is in Europe (see above),
        ``"US"`` if in the United States, or ``"OTHER"`` otherwise.
    """
    # small function to merge EU and US costs based on cordinares:
    EU_COUNTRIES = {
        "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR", "HU", "IE",
        "IT", "LV", "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK", "SI", "ES", "SE",
        # European, non-EU, in the ENTSO-E area
        "GB", "NO", "CH", "IS", "LI", "RS", "BA", "ME", "MK", "AL", "XK", "MD",
    }
    res = rg.search((lat, lon), mode=1)[0]
    cc = res["cc"]   # ISO country code

    if cc == "US":
        return "US"
    elif cc in EU_COUNTRIES:
        return "EU"
    else:
        return "OTHER"


# ISO country code -> ENTSO-E zone, for single-zone countries without shapes in entsoe-py
_SINGLE_ZONE_COUNTRIES = {
    "GB": "GB", "IE": "IE_SEM", "AL": "AL", "BA": "BA", "CY": "CY", "MT": "MT",
    "ME": "ME", "MK": "MK", "XK": "XK", "MD": "MD", "UA": "UA", "TR": "TR",
}


def find_bidding_zone(lat: float, lon: float, year: int, max_distance_km: float = 20.0):
    """Find the ENTSO-E bidding zone of a location for a given year.

    Uses the bidding-zone shapes shipped with ``entsoe-py``, loaded with
    :func:`entsoe.geo.utils.load_zones`. That function selects the Italian
    zone shapes valid before 2021 when ``year < 2021``. ``IT_CALA`` did not
    exist before 2021 and is excluded for those years.

    The zone closest to the point is returned, so coastal sites that fall just
    outside the simplified shapes are still assigned. Distances are measured
    in EPSG:3035 (metres). Countries with a single zone and no shape in
    ``entsoe-py`` (GB, Ireland, the western Balkans, ...) are found from the
    country code of the nearest place.

    Parameters
    ----------
    lat : float
        Latitude in decimal degrees.
    lon : float
        Longitude in decimal degrees.
    year : int
        Year of the market data. Selects the zone boundaries valid in that year.
    max_distance_km : float
        Largest accepted distance from the point to the nearest zone.

    Returns
    -------
    str or None
        ENTSO-E zone code, e.g. ``"DK_1"`` or ``"IT_NORD"``. ``None`` if no zone
        lies within ``max_distance_km`` and the site is not in a single-zone
        country listed in ``_SINGLE_ZONE_COUNTRIES`` (e.g. GB, Ireland).
    """
    import entsoe
    import geopandas as gpd
    from shapely.geometry import Point
    from entsoe.geo.utils import load_zones

    geo_dir = Path(entsoe.__file__).parent / "geo" / "geojson"
    zones = sorted(f.stem for f in geo_dir.glob("*.geojson") if not f.stem.endswith("_2020"))
    if year < 2021:
        zones = [z for z in zones if z != "IT_CALA"]

    shapes = load_zones(zones, pd.Timestamp(f"{year}-01-01")).to_crs(3035)
    point = gpd.GeoSeries([Point(lon, lat)], crs=4326).to_crs(3035).iloc[0]
    distance_km = shapes.distance(point) / 1000

    zone = distance_km.idxmin()
    if distance_km[zone] <= max_distance_km:
        # load_zones indexes the pre-2021 Italian shapes as e.g. "IT_CNOR_2020"
        return zone.removesuffix("_2020")

    # No shape nearby: entsoe-py ships no shapes for single-zone countries such as
    # GB or Ireland. Fall back to the country of the nearest place.
    place = rg.search((lat, lon), mode=1)[0]
    if place["cc"] == "GB" and place["admin1"] == "Northern Ireland":
        return "IE_SEM"  # Northern Ireland is in the all-island Single Electricity Market
    return _SINGLE_ZONE_COUNTRIES.get(place["cc"])


def merge_EU_US_tech_costs(tech_costs_EU, tech_costs_US, dict_tech_US_EU):
    tech_costs = tech_costs_EU.copy()
    key_list=[]
    for key in dict_tech_US_EU:
        if dict_tech_US_EU[key] != '':
            tech_costs.loc[key,:] = tech_costs_US.loc[key,:]
            key_list.append(key)
    print(key_list)

    return tech_costs


def merge_into_costs(costs: pd.DataFrame, tech_inputs: dict, currency_year=None) -> pd.DataFrame:
    """
    Convert tech_inputs to DF and merge into 'costs':

    - overwrite existing rows for same (technology, parameter)
    - append brand new rows

    Optionally set currency_year for all new/updated rows.
    """
    target_cols = list(costs.columns)  # ['value','unit','source','further description','currency_year']
    df_new = dict_to_costs_df(tech_inputs, target_columns=target_cols)

    if currency_year is not None:
        df_new['currency_year'] = currency_year

    costs_out = costs.copy()

    # Append rows that are new (index not present in costs)
    new_idx = df_new.index.difference(costs_out.index)
    if len(new_idx) > 0:
        costs_out = pd.concat([costs_out, df_new.loc[new_idx]], axis=0)

    # Overwrite values for rows that already exist
    costs_out.update(df_new)

    # Ensure column order and types stay consistent
    costs_out = costs_out[target_cols]

    return costs_out


def read_costs(cost_path: str, tech_inputs: dict, USD_to_EUR: float,
               discount_rate: float, Nyears: int = 1, lifetime: int = 25) -> "pandas.DataFrame":
    """Read the technology-data cost CSV and build the model cost DataFrame.

    Loads the CSV downloaded from the
    `technology-data <https://github.com/BertoGBG/technology-data>`_
    repository, merges any project-specific overrides from *tech_inputs*,
    converts units to EUR/MW, annualises investment costs and returns a
    wide-format DataFrame indexed by technology name.

    Parameters
    ----------
    cost_path : str
        Path to the cost CSV file (e.g. ``"data/technology-data/outputs/costs_2030.csv"``).
    tech_inputs : dict
        Project-specific technology parameters keyed as
        ``("technology", "parameter")`` tuples.  These overwrite or extend
        entries from *cost_path*.  Pass ``{}`` or ``None`` to use only the
        technology-data values.
    USD_to_EUR : float
        Exchange rate applied to all rows with ``"USD"`` in the unit column.
    discount_rate : float
        Project discount rate as a fraction (e.g. ``0.05``).
    Nyears : int, optional
        Number of years per optimisation period for myopic planning.
        Use ``1`` (default) for annual optimisation.
    lifetime : int, optional
        Default asset lifetime in years used when the cost CSV does not
        specify one (default ``25``).

    Returns
    -------
    pandas.DataFrame
        Wide-format cost table indexed by technology name with columns:
        ``investment``, ``FOM``, ``VOM``, ``efficiency``, ``lifetime``,
        ``discount rate``, ``CO2 intensity``, ``fuel``, ``fixed``
        (annualised capital cost in EUR/MW/year).
    """

    # Nyear = nyear in the interval for myoptic optimization--> set to 1 for annual optimization

    # set all asset costs and other parameters

    costs_from_technology_data = pd.read_csv(cost_path, index_col=[0, 1]).sort_index()

    # add extra technologies and parameters
    if tech_inputs:
        costs= merge_into_costs(costs_from_technology_data, tech_inputs, currency_year=None)
    else:
        costs = costs_from_technology_data

    # correct units to MW and EUR
    costs.loc[costs.unit.str.contains("/kW"), "value"] *= 1e3
    costs.loc[costs.unit.str.contains("USD"), "value"] *= USD_to_EUR

    # min_count=1 is important to generate NaNs which are then filled by fillna
    costs = costs.loc[:, "value"].unstack(level=1).groupby("technology").sum(min_count=1)
    costs = costs.fillna({"CO2 intensity": 0,
                          "FOM": 0,
                          "VOM": 0,
                          "discount rate": discount_rate,
                          "efficiency": 1,
                          "fuel": 0,
                          "investment": 0,
                          "lifetime": lifetime
                          })
    annuity_factor = lambda v: annuity(v["lifetime"], v["discount rate"]) + v["FOM"] / 100
    costs["fixed"] = [annuity_factor(v) * v["investment"] * Nyears for i, v in costs.iterrows()]
    return costs


TECH_DATA_YEARS = [2020, 2025, 2030, 2035, 2040, 2045, 2050]
_COSTS_YEAR_CACHE: dict = {}  # {(year, costs_dir): pd.DataFrame}


def read_costs_at_year(year: int, costs_dir: str, tech_inputs: dict,
                       USD_to_EUR: float, discount_rate: float) -> "pandas.DataFrame":
    """Return a tech-costs DataFrame interpolated to *year*.

    Loads the two adjacent CSVs from *costs_dir* (e.g. ``costs_2025.csv`` and
    ``costs_2030.csv`` for year 2027) and linearly interpolates the ``investment``
    and ``FOM`` columns.  Results are cached so repeated calls for the same year
    do not re-read disk.  Years before 2020 are capped to 2020; years after 2050
    are capped to 2050.

    Parameters
    ----------
    year : int
        Construction year for which to retrieve investment costs.
    costs_dir : str
        Directory containing ``costs_{year}.csv`` files.
    tech_inputs : dict
        Project-specific technology overrides (see :func:`read_costs`).
    USD_to_EUR : float
        Exchange rate for USD-denominated entries.
    discount_rate : float
        Project real discount rate (used when filling missing values).

    Returns
    -------
    pandas.DataFrame
        Wide-format cost table (same layout as :func:`read_costs`).
    """
    cache_key = (year, str(costs_dir))
    if cache_key in _COSTS_YEAR_CACHE:
        return _COSTS_YEAR_CACHE[cache_key]

    year_capped = max(min(year, max(TECH_DATA_YEARS)), min(TECH_DATA_YEARS))

    if year_capped in TECH_DATA_YEARS:
        path = os.path.join(costs_dir, f"costs_{year_capped}.csv")
        result = read_costs(path, tech_inputs, USD_to_EUR, discount_rate)
    else:
        lower = max(y for y in TECH_DATA_YEARS if y <= year_capped)
        upper = min(y for y in TECH_DATA_YEARS if y >= year_capped)
        lo = read_costs(os.path.join(costs_dir, f"costs_{lower}.csv"), tech_inputs, USD_to_EUR, discount_rate)
        hi = read_costs(os.path.join(costs_dir, f"costs_{upper}.csv"), tech_inputs, USD_to_EUR, discount_rate)
        t = (year_capped - lower) / (upper - lower)
        result = lo.copy()
        for col in ["investment", "FOM"]:
            if col in lo.columns and col in hi.columns:
                result[col] = lo[col] + t * (hi[col] - lo[col])
        # Recompute annualised fixed cost after interpolation
        af = lambda v: annuity(v["lifetime"], v["discount rate"]) + v["FOM"] / 100
        result["fixed"] = [af(v) * v["investment"] for _, v in result.iterrows()]

    _COSTS_YEAR_CACHE[cache_key] = result
    return result


def prepare_costs(latitude: float, longitude: float, tech_inputs: dict,
                  USD_to_EUR: float, discount_rate: float,
                  cost_path_EU: str, cost_path_US: str = None,
                  dict_tech_US_EU: dict = None) -> "pandas.DataFrame":
    """Build the technology cost DataFrame for the project location.

    Resolves the project site to EU or US using :func:`is_eu_or_us`.
    For EU sites, loads only the EU cost CSV.  For US sites, loads both
    EU and US CSVs and merges them using *dict_tech_US_EU* (US values
    take precedence for technologies listed in that mapping).

    Parameters
    ----------
    latitude : float
        Site latitude in decimal degrees.
    longitude : float
        Site longitude in decimal degrees.
    tech_inputs : dict
        Project-specific technology parameters (see :func:`read_costs`).
    USD_to_EUR : float
        Exchange rate for USD-denominated cost entries.
    discount_rate : float
        Project discount rate as a fraction.
    cost_path_EU : str
        Path to the EU technology-data cost CSV.
    cost_path_US : str, optional
        Path to the US technology-data cost CSV.  Required for US sites.
    dict_tech_US_EU : dict, optional
        Mapping of technology names to their US equivalents.  Technologies
        mapped to ``""`` retain their EU values.

    Returns
    -------
    pandas.DataFrame
        Merged cost DataFrame (see :func:`read_costs` for column layout).
    """

    if is_eu_or_us(latitude, longitude) == 'EU':
        tech_costs = read_costs(
            cost_path=cost_path_EU,
            tech_inputs=tech_inputs,
            USD_to_EUR=USD_to_EUR,
            discount_rate=discount_rate
        )

    elif is_eu_or_us(latitude, longitude) == 'US' and (cost_path_US is not None):
        tech_costs_EU = read_costs(
            cost_path=cost_path_EU,
            tech_inputs=tech_inputs,
            USD_to_EUR=USD_to_EUR,
            discount_rate=discount_rate
        )
        tech_costs_US = read_costs(
            cost_path=cost_path_US,
            tech_inputs=tech_inputs,
            USD_to_EUR=USD_to_EUR,
            discount_rate=discount_rate
        )
        tech_costs = merge_EU_US_tech_costs(
            tech_costs_EU=tech_costs_EU,
            tech_costs_US=tech_costs_US,
            dict_tech_US_EU=dict_tech_US_EU
        )

    else:  # fallback on EU costs (for future modifications)
        tech_costs = read_costs(
            cost_path=cost_path_EU,
            tech_inputs=tech_inputs,
            USD_to_EUR=USD_to_EUR,
            discount_rate=discount_rate
        )

    return tech_costs


def cost_add_technology(discount_rate, tech_costs, technology, investment, lifetime, FOM):
    '''function to calculate annualized fixed cost for any technology from inpits
    and adds it to the tech_costs dataframe '''
    annuity_factor = annuity(lifetime, discount_rate) + FOM / 100
    tech_costs.at[technology, "fixed"] = annuity_factor * investment
    tech_costs.at[technology, "lifetime"] = lifetime
    tech_costs.at[technology, "FOM"] = FOM
    tech_costs.at[technology, "investment"] = investment
    return tech_costs


def add_technology_cost(tech_costs, other_tech_costs):
    """Function that adds the tehcnology costs not present in the original cost file"""
    for idx in other_tech_costs.index.values:
        investment = other_tech_costs.at[idx, 'investment']
        FOM = other_tech_costs.at[idx, 'FOM']
        lifetime = other_tech_costs.at[idx, 'lifetime']
        cost_add_technology(discount_rate, tech_costs, idx, investment, lifetime, FOM)

    return tech_costs


def _net_tariff_values(ts, tariffs_dict):
    """Grid net tariff for tz-naive local timestamps *ts* (vectorised, any resolution)."""
    month, wd, hr = ts.month, ts.weekday, ts.hour
    summer = (month >= 4) & (month <= 9)          # 1 Apr 00:00 - 1 Oct 00:00
    weekend = wd >= 5
    low, high, peak = (tariffs_dict["el_net_tariff_low"],
                       tariffs_dict["el_net_tariff_high"],
                       tariffs_dict["el_net_tariff_peak"])
    t = np.full(len(ts), float(low))
    t[~summer & weekend & (hr >= 7)] = high                          # winter weekend 07-24
    t[~summer & ~weekend & (hr >= 7) & (hr <= 21)] = peak            # winter weekday 07-22
    t[~summer & ~weekend & (hr >= 22)] = high                        # winter weekday 22-24
    t[summer & ~weekend & (hr >= 7)] = high                          # summer weekday 07-24
    return t


def build_electricity_grid_price_w_tariff(Elspotprices, En_price_year, tariffs_dict):
    """this function creates the Electricity grid price including the all the tariffs
    Note that CO2 tax is added separately
    Tariff system valid for customer conected to 60kV grid via a 60/10kV transformer
    Tariff system in place from 2025"""
 
    # for tariff reference check the parameter file
    # Grid tariff are based on hour of the day, day of the week and season:
    # high tariff in summer + weekdays + 06:00 to 24.00
    # high tariff in winter + weekends + 06:00 to 24.00
    # high tariff in winter + weekdays + 21:00 to 24.00
    # peak tariff in winter + weekdays + 06:00 to 21.00
    # Low tariff the rest of the time
    #
    # Works at any snapshot resolution: the net tariff is evaluated per
    # quarter-hour and averaged over the quarter-hours inside each step (equal to
    # the hourly value for steps of 1 h or less).  En_price_year is kept for
    # backwards compatibility and is not used.
    idx = pd.DatetimeIndex(Elspotprices.index)
    step = idx[1] - idx[0]
    m = max(int(step / pd.Timedelta(minutes=15)), 1)          # quarter-hours per step
    sub = pd.DatetimeIndex(
        (idx.values[:, None] + (np.arange(m) * np.timedelta64(15, "m"))[None, :]).ravel())
    net = _net_tariff_values(sub, tariffs_dict).reshape(len(idx), m).mean(axis=1)
 
    el_grid_price = (Elspotprices + tariffs_dict['el_transmission_tariff']
                     + tariffs_dict['el_system_tariff'] + tariffs_dict['el_afgift'])
    el_grid_price = el_grid_price.add(pd.Series(net, index=Elspotprices.index), axis=0)
    el_grid_sell_price = -Elspotprices + tariffs_dict['el_tariff_sell']
 
    return el_grid_price, el_grid_sell_price


def build_NG_grid_price_w_tariff(NG_price_year):
    ### function that adds NG TSO and DSO tariffs to the NG purchase price
    NG_grid_price = NG_price_year + tariffs_dict['NG_tso_tariff']  + tariffs_dict['NG_dso_tariff']
    NG_sell_price = NG_price_year
    return NG_grid_price, NG_sell_price


def en_market_prices_w_CO2(inputs_dict, tech_costs, n_options):
    """Build market prices for electricity, natural gas, and district heating including CO₂ cost adjustments."""

    # --- 1. Base data from inputs_dict ---
    CO2_cost       = inputs_dict["CO2 cost"]
    CO2_cost_ref_year = inputs_dict["CO2 cost ref year"]
    CO2_emiss_El   = inputs_dict["CO2_emiss_El"]            # tCO2/MWh_el
    NG_price_year  = inputs_dict["NG_price_year"]           # €/MWh
    Elspotprices   = inputs_dict["Elspotprices"]            # Series or DataFrame

    # --- 2. Electricity grid prices (buy/sell) ---
    el_grid_price, el_grid_sell_price = build_electricity_grid_price_w_tariff(Elspotprices, En_price_year, tariffs_dict)

    # → FIX: both are DataFrames with one column, so flatten
    el_grid_price = el_grid_price.iloc[:, 0]
    el_grid_sell_price = el_grid_sell_price.iloc[:, 0]

    # --- 3. Apply CO₂ adjustment to electricity purchase price ---
    if isinstance(CO2_emiss_El, pd.DataFrame):
        CO2_emiss_El = CO2_emiss_El.iloc[:, 0]

    mk_el_grid_price = el_grid_price + CO2_emiss_El * (CO2_cost - CO2_cost_ref_year)
    mk_el_grid_sell_price = el_grid_sell_price.copy()

    # --- 4. Natural gas price ---
    # The historical commodity price carries no combustion-carbon tax: under
    # ETS/carbon-tax rules that liability sits with the combusting plant
    # (the boiler), not baked into the gas price like it is for electricity
    # spot prices. So the full CO2_cost applies here, not net of a reference
    # year — there is nothing already embedded to net out.
    co2_intensity_ng = tech_costs.at["gas", "CO2 intensity"]  # tCO₂/MWh_th

    NG_grid_price, NG_sell_price = build_NG_grid_price_w_tariff(NG_price_year)

    if isinstance(NG_grid_price, pd.DataFrame):
        NG_grid_price = NG_grid_price.iloc[:, 0]
    mk_NG_grid_price = NG_grid_price + co2_intensity_ng * CO2_cost
    mk_NG_grid_price = pd.Series(mk_NG_grid_price, index=el_grid_price.index)

    # bioCH4 market value = NG spot price + the CO2 tax a buyer avoids by
    # burning biomethane instead of fossil gas — same full-tax logic as the
    # boiler purchase price above, no reference-year netting.
    if isinstance(NG_sell_price, pd.DataFrame):
        NG_sell_price = NG_sell_price.iloc[:, 0]
    mk_NG_grid_sell_price = -1 * (NG_sell_price + co2_intensity_ng * CO2_cost)
    mk_NG_grid_sell_price = pd.Series(mk_NG_grid_sell_price, index=el_grid_price.index)



    # --- 5. District heating price ---
    DH_price = pd.Series(
        -float(n_options.at["DH", "price"]),
        index=el_grid_price.index,
        name="DH_price",
    )

    # --- 6. Package results ---
    en_market_prices = {
        "el_grid_price": mk_el_grid_price,
        "el_grid_sell_price": mk_el_grid_sell_price,
        "NG_grid_price": mk_NG_grid_price,
        "CH4_grid_sell_price" : mk_NG_grid_sell_price ,
        "DH_price": DH_price,
    }

    return en_market_prices

# --- Build Reference Cost for Shapley Values on Demand driven Optimization


def add_market_import_fallback(n, targets_dict: dict, verbose=True):
    if not hasattr(n, "snapshots") or len(n.snapshots) == 0:
        raise RuntimeError("Network has no snapshots; cannot add time-series loads/imports.")

    specs = [
        dict(bus="H2",       load="H2 grid",  demand_key="demand_H2",  price_key="price_H2",     carrier="H2"),
        dict(bus="Methanol", load="Methanol", demand_key="demand_meoh", price_key="price_meoh",   carrier="Methanol"),
        dict(bus="CH4",   load="CH4",   demand_key="demand_CH4", price_key="price_CH4", carrier="gas"),
    ]

    def _to_float(x):
        try:
            return None if x is None else float(x)
        except Exception:
            return None

    def _ensure_carrier(car):
        if car and car not in n.carriers.index:
            n.add("Carrier", car)

    def uniform_load_series(annual_mwh: float) -> pd.Series:
        return pd.Series(annual_mwh / n.snapshot_weightings.objective.sum(), index=n.snapshots)

    for s in specs:
        bus, load_name, car = s["bus"], s["load"], s["carrier"]
        demand = _to_float(targets_dict.get(s["demand_key"]))
        price  = _to_float(targets_dict.get(s["price_key"]))

        need_anything = (demand is not None and demand > 0) or (price is not None)
        if not need_anything:
            continue

        _ensure_carrier(car)

        # 1) Bus
        if bus not in n.buses.index:
            n.add("Bus", bus, carrier=car, unit="MW")
            if verbose:
                print(f"[market fallback] Added Bus '{bus}'")

        # 2) Load (only if no load on that bus)
        if demand is not None and demand > 0:
            has_load_on_bus = (len(n.loads.index) > 0) and (n.loads.bus == bus).any()

            if not has_load_on_bus and load_name not in n.loads.index:
                n.add("Load", load_name, bus=bus)  # carrier optional
                n.loads_t.p_set[load_name] = uniform_load_series(demand)
                print(f'load_{load_name} added')
                if verbose:
                    print(f"[market fallback] Added Load '{load_name}' on bus '{bus}' (annual {demand:g} MWh/y)")

        # 3) Market import generator
        if price is not None:
            gen_name = f"MARKET_IMPORT::{bus}"
            if gen_name not in n.generators.index:
                n.add(
                    "Generator",
                    gen_name,
                    bus=bus,
                    carrier=car,
                    p_nom_extendable=True,
                    marginal_cost=float(price),
                )

                if verbose:
                    print(f"[market fallback] Added {gen_name} at bus '{bus}' with MC={price:g} €/MWh")


# --- Add CUSTOM CONSTRAINTS ----

def add_custom_constraints_stores(n, m, n_config=None, case_insensitive=True):

    # -----------------------
    # helpers: canonical names
    # -----------------------
    def _canon(x):
        return x[-1] if isinstance(x, tuple) else x

    def _norm(s):
        s = str(s)
        return s.strip().casefold() if case_insensitive else s

    def _index_keys_matching(idx, base_name):
        """
        Return list of keys in idx whose canonical name matches base_name.
        Works for Index and MultiIndex.
        """
        target = _norm(base_name)
        keys = []
        for k in idx:
            if _norm(_canon(k)) == target:
                keys.append(k)
        return keys

    # -----------------------------------------
    # helpers: resolve selection key in variables
    # -----------------------------------------
    def _var_uses_tuple_names(var, dim="name"):
        """True if var.coords[dim] contains tuple-like entries."""
        if dim not in var.dims:
            return False
        vals = list(var.coords[dim].values)
        return any(isinstance(v, tuple) for v in vals)

    def _resolve_name_in_var(var, key, dim="name"):
        """
        - if variable uses tuple keys -> use full key (tuple)
        - else -> use canonical string
        """
        return key if _var_uses_tuple_names(var, dim=dim) else _canon(key)

    def _safe_sel(var, dim, key):
        """Select only if key exists in coord."""
        if dim not in var.dims:
            return None
        coord_vals = set(var.coords[dim].values)
        if key not in coord_vals:
            return None
        # drop the scalar coordinate: two selections with different names would
        # otherwise carry conflicting coordinates, which linopy v1 rejects
        return var.sel({dim: key}, drop=True)

    # -----------------------
    # expressions for p_nom/e_nom
    # -----------------------
    def _link_p_nom_expr(link_key):
        if "Link-p_nom" in m.variables:
            v = m.variables["Link-p_nom"]
            k = _resolve_name_in_var(v, link_key, dim="name")
            out = _safe_sel(v, "name", k)
            if out is not None:
                return out

        # fallback to network data
        if link_key in n.links.index:
            val = n.links.at[link_key, "p_nom"]
            if pd.notna(val):
                return float(val)

        # fallback: try first matching canonical name
        matches = _index_keys_matching(n.links.index, _canon(link_key))
        if matches:
            val = n.links.at[matches[0], "p_nom"]
            if pd.notna(val):
                return float(val)

        return None

    def _store_e_nom_expr(store_key):
        if "Store-e_nom" in m.variables:
            v = m.variables["Store-e_nom"]
            k = _resolve_name_in_var(v, store_key, dim="name")
            out = _safe_sel(v, "name", k)
            if out is not None:
                return out

        # fallback to network data
        if store_key in n.stores.index:
            val = n.stores.at[store_key, "e_nom"]
            if pd.notna(val):
                return float(val)

        matches = _index_keys_matching(n.stores.index, _canon(store_key))
        if matches:
            val = n.stores.at[matches[0], "e_nom"]
            if pd.notna(val):
                return float(val)

        return None

    # -----------------------
    # config getter
    # -----------------------
    def _cfg(at_tech, key, default=None):
        if n_config is None:
            return default
        try:
            return n_config.at[at_tech, key]
        except Exception as e:
            print(f"⚠️ _cfg failed for at_tech={at_tech!r}, key={key!r}: {type(e).__name__}: {e}")
            return default

    # -----------------------
    # core constraint adder
    # -----------------------
    def _add_bound(link_base_name, store_base_name, factor, tag):

        if factor is None or pd.isna(factor):
            return
        try:
            factor = float(factor)
        except Exception:
            print(f"⚠️ [custom-constraints] skip {tag}: bad factor={factor!r}")
            return
        if factor == 0.0:
            return

        store_keys = _index_keys_matching(n.stores.index, store_base_name)
        link_keys  = _index_keys_matching(n.links.index,  link_base_name)

        if not store_keys or not link_keys:
            missing = []
            if not link_keys:
                missing.append(f"link '{link_base_name}'")
            if not store_keys:
                missing.append(f"store '{store_base_name}'")
            print(f"[custom-constraints] skip {tag}: missing " + " and ".join(missing))
            return

        # If your p_nom/e_nom variables are (name) only (as in the model printout),
        # then adding ONE constraint is sufficient (shared across scenarios).
        link_expr  = _link_p_nom_expr(link_keys[0])
        store_expr = _store_e_nom_expr(store_keys[0])

        if link_expr is None or store_expr is None:
            print(f"[custom-constraints] skip {tag}: could not build expressions "
                  f"(link_expr={link_expr is not None}, store_expr={store_expr is not None})")
            return

        cname = f"{tag}__{_canon(link_keys[0])}__le_{factor}__{_canon(store_keys[0])}"

        # prevent bool-constraint crash if both are constants
        if isinstance(link_expr, (int, float)) and isinstance(store_expr, (int, float)):
            lhs_val = float(link_expr) - factor * float(store_expr)
            if lhs_val > 0:
                print(f"⚠️ [custom-constraints] fixed bound violated (not added): {cname}")
            return

        lhs = link_expr - factor * store_expr

        print(
            f"[debug] {tag}: link_key={link_keys[0]} store_key={store_keys[0]} "
            f"factor={factor} "
            f"link_is_var={not isinstance(link_expr, (int, float))} "
            f"store_is_var={not isinstance(store_expr, (int, float))} "
            f"link_expr={type(link_expr)} store_expr={type(store_expr)}"
        )

        m.add_constraints(lhs <= 0, name=cname)
        print(f"[custom-constraints] added: {cname}")

    # -----------------------
    # constraints
    # -----------------------

    # --- TES min_max_hours: p_nom × min_max_hours ≤ e_nom  →  factor = 1/min_max_hours ---
    def _tes_min_hours(link_name, store_name, cfg_key, col):
        mmh = _cfg(cfg_key, col)
        if mmh is None or pd.isna(mmh) or float(mmh) <= 0:
            return
        _add_bound(link_name, store_name, 1.0 / float(mmh),
                   f"tes_min_hours__{link_name.replace(' ', '_')}")

    # TES DH / TES concrete: single bidirectional link → one p_nom → one constraint
    _tes_min_hours("TES DH HX",       "TES DH storage",       "TES DH",       "min_max_hours")
    _tes_min_hours("TES concrete HX", "TES concrete storage", "TES concrete", "min_max_hours")
    # TES concrete El: separate charger/discharger links → independent p_nom → two constraints
    _tes_min_hours("TES concrete El charger",    "TES concrete El storage", "TES concrete El", "min_max_hours_charge")
    _tes_min_hours("TES concrete El discharger", "TES concrete El storage", "TES concrete El", "min_max_hours_discharge")

    # --- TES ramp limits (applies to HX / charger / discharger links) ---
    _add_bound("TES DH HX",                 "TES DH storage",         _cfg("TES DH", "ramp limit up"),       "TES_DH_ramp_up")
    _add_bound("TES DH HX",                 "TES DH storage",         _cfg("TES DH", "ramp limit down"),     "TES_DH_ramp_down")
    _add_bound("TES concrete HX",           "TES concrete storage",   _cfg("TES concrete", "ramp limit up"),   "TES_concrete_ramp_up")
    _add_bound("TES concrete HX",           "TES concrete storage",   _cfg("TES concrete", "ramp limit down"), "TES_concrete_ramp_down")
    _add_bound("TES concrete El charger",   "TES concrete El storage", _cfg("TES concrete El", "ramp limit up"),   "TES_concrete_El_charger_ramp")
    _add_bound("TES concrete El discharger","TES concrete El storage", _cfg("TES concrete El", "ramp limit down"), "TES_concrete_El_discharger_ramp")

    # --- Battery ramp limits ---
    _add_bound("battery charger", "battery",
               _cfg("battery", "ramp limit up"), "battery_charger_limit")
    _add_bound("battery discharger", "battery",
               _cfg("battery", "ramp limit down"), "battery_discharger_limit")


# Max RE sales
def _default_included_agents(n_flags: dict) -> list[str]:
    """
    Reasonable default: include all enabled agents except ones that are typically
    'non-demand' / bookkeeping / external: renewables, symbiosis, storage, print, export.
    Adjust to your needs.
    """
    exclude = {"renewables", "symbiosis", "storage", "print", "export"}
    return [k for k, v in (n_flags or {}).items() if v and k not in exclude]


def _allowed_rhs_target_buses(n_flags: dict, include_agents: list[str] | None) -> set[str]:
    if include_agents is None:
        include_agents = _default_included_agents(n_flags)

    # buses are El_<agent> with NO suffix
    return {f"El_{a}" for a in include_agents}


def filter_consuming_links_by_counterparty_bus(
    n,
    bus: str,
    consuming_links: list,
    link_ports: dict,
    allowed_other_buses: set[str],
):
    """
    Keep only consuming links from `bus` that connect (anywhere) to one of `allowed_other_buses`.
    """
    if not consuming_links:
        return {}, []

    L = n.links
    bus_cols = [c for c in L.columns if c.startswith("bus")]

    kept_ports = {}
    for link in consuming_links:
        row = L.loc[link]

        # All buses on this link except the constrained bus
        other_buses = {row.get(c) for c in bus_cols}
        other_buses.discard(bus)

        if other_buses & allowed_other_buses:
            kept_ports[link] = link_ports[link]

    return kept_ports, sorted(kept_ports.keys())

def consuming_links_from_bus(n, bus: str):
    """
    Returns:
      - link_ports: dict {link_key: port_int}
      - links_list: sorted list of link_key
    Rule:
      consumes if bus0 == bus OR (bus<i> == bus and efficiency<i> < 0)
    """
    L = n.links
    if L.empty:
        return {}, []

    bus_cols = [c for c in L.columns if c.startswith("bus")]
    link_ports = {}

    for link, row in L.iterrows():
        matched_ports = []
        for bc in bus_cols:
            if row.get(bc) != bus:
                continue
            port = int(bc.replace("bus", ""))

            if port == 0:
                matched_ports.append(0)
            else:
                eff_col = "efficiency" if port == 1 else f"efficiency{port}"
                eff = row.get(eff_col, None)
                if eff is not None and pd.notna(eff) and float(eff) < 0:
                    matched_ports.append(port)

        if matched_ports:
            # prefer 0 if present, else smallest
            port = 0 if 0 in matched_ports else min(matched_ports)
            link_ports[link] = port

    return link_ports, sorted(link_ports.keys())


def _get_dt(n, snaps):
    """
    Return dt as an xr.DataArray with dim 'snapshot'.
    Prefers hour-weights columns; falls back to 1.0 per snapshot.
    """
    for col in ("generators", "stores"):
        if col in n.snapshot_weightings.columns:
            s = n.snapshot_weightings[col].reindex(snaps)
            return xr.DataArray(s.to_numpy(), dims=("snapshot",), coords={"snapshot": snaps})

    # fallback: hourly snapshots
    return xr.DataArray(
        1.0,
        dims=("snapshot",),
        coords={"snapshot": snaps},
    )


def _get_link_p_var(m, port: int):
    """Fetch Link power variable for a port (works across common PyPSA/Linopy variants)."""
    key = f"Link-p{port}"
    if key in m.variables:
        return m.variables[key]

    if port == 0:
        if "Link-p" in m.variables:
            return m.variables["Link-p"]
        if "Link-p0" in m.variables:
            return m.variables["Link-p0"]

    return None


def _canon_link_name(x):
    """If link keys are tuples (MultiIndex), return last level; else return itself."""
    return x[-1] if isinstance(x, tuple) else x


def _snapshots_by_scenario(n, scenario_level=0):
    snaps = n.snapshots
    if isinstance(snaps, pd.MultiIndex):
        scenarios = snaps.get_level_values(scenario_level).unique()
        return {s: snaps[snaps.get_level_values(scenario_level) == s] for s in scenarios}
    return {None: snaps}


def _resolve_name_in_var(var, link_key):
    """
    Return the correct 'name' key to use for .sel(name=...) in a given variable:
    - if variable uses tuple keys, use link_key (tuple)
    - else use canonical string (last level)
    """
    names = set(var.coords["name"].values)
    if any(isinstance(x, tuple) for x in names):
        return link_key
    else:
        return _canon_link_name(link_key)


def find_export_links(n, pattern: str, export_bus: str = "ElDK1 sell bus"):
    """
    Return list of link keys in n.links.index whose canonical name contains `pattern`.
    If export_bus is provided, also require any output bus (bus1, bus2, ...) equals export_bus.
    """
    keys = [k for k in n.links.index if pattern in _canon_link_name(k)]

    if export_bus is None:
        return keys

    out_bus_cols = [c for c in n.links.columns if c.startswith("bus") and c != "bus0"]
    if not out_bus_cols:
        return keys

    filtered = []
    for k in keys:
        row = n.links.loc[k]
        if row[out_bus_cols].eq(export_bus).any():
            filtered.append(k)

    return filtered


def add_max_RE_sales_constraint(
    n,
    m,
    bus: str = "El3 bus",
    export_pattern: str = "El3_to",
    export_bus: str = "ElDK1 sell bus",
    alpha: float = 0.2,
    name: str = "El3_export_fraction_of_RE",
    *,
    n_flags: dict | None = None,
    include_agents: list[str] | None = None,
    warn: bool = True,
):
    """
    Adds a custom PyPSA constraint:
    RE exported to the grid <= (alpha / (1 - alpha))  * RE consumed at the site

    Behavior:
      - If any prerequisite is missing, the function SKIPS (returns / continues),
        and optionally issues a warning. It never raises for missing elements.

      - Still validates alpha strictly (raises ValueError) because that's a user/config error.
    """

    def _skip(msg: str):
        if warn:
            warnings.warn(
                f"[add_max_RE_sales_constraint] {msg} (skipping constraint)",
                RuntimeWarning,
                stacklevel=2,
            )
        return  # do nothing

    alpha = float(alpha)
    if not (0.0 <= alpha):
        raise ValueError(f"alpha cannot be <0, got {alpha}")

    # --- Skip if bus not present (works for deterministic and MultiIndex buses) ---
    try:
        buses_index = n.buses.index
        if hasattr(buses_index, "get_level_values"):  # MultiIndex
            bus_names = set(buses_index.get_level_values(-1))
        else:
            bus_names = set(buses_index)
    except Exception:
        bus_names = set()
    if bus not in bus_names:
        return

    # --- consuming links from bus ---
    link_ports, consuming_links = consuming_links_from_bus(n, bus)
    if not consuming_links:
        return
    #print('consuming_links', consuming_links)

    # --- restrict RHS to only links connected to El_{agent} buses ---
    allowed_buses = _allowed_rhs_target_buses(n_flags or {}, include_agents)

    link_ports, consuming_links = filter_consuming_links_by_counterparty_bus(
        n,
        bus=bus,
        consuming_links=consuming_links,
        link_ports=link_ports,
        allowed_other_buses=allowed_buses,
    )
    if not consuming_links:
        return _skip(
            f"No consuming links from '{bus}' matched allowed agent buses {sorted(allowed_buses)}"
        )

    print('consuming_links', consuming_links)

    # --- export links ---
    export_keys = find_export_links(n, export_pattern, export_bus)
    if not export_keys:
        return _skip(f"No export links found matching '{export_pattern}' exporting to '{export_bus}'")
    #print('export_keys',export_keys)
    export_canon = set(_canon_link_name(k) for k in export_keys)

    snaps_by_scen = _snapshots_by_scenario(n, scenario_level=0)  # adjust if needed

    links_by_port = {}
    for l in consuming_links:
        links_by_port.setdefault(link_ports[l], []).append(l)

    any_constraint_added = False

    for scen, snaps in snaps_by_scen.items():
        dt = _get_dt(n, snaps)

        # RHS: drawn energy excluding export links
        rhs_terms = []
        for port, links in links_by_port.items():
            var = _get_link_p_var(m, int(port))
            if var is None:
                continue

            var_names = set(var.coords["name"].values)
            selected = []
            for l in links:
                if _canon_link_name(l) in export_canon:
                    continue
                lname = _resolve_name_in_var(var, l)
                if lname in var_names:
                    selected.append(lname)

            if not selected:
                continue

            p = var.sel(snapshot=snaps, name=selected)
            rhs_terms.append((p * dt).sum(("snapshot", "name")))
            print('rhs_terms', rhs_terms)

        if not rhs_terms:
            # skip this scenario, keep going
            if warn:
                warnings.warn(
                    f"[add_max_RE_sales_constraint] No RHS draw terms found for scenario={scen}. "
                    f"Check Link-p variables. (skipping scenario)",
                    RuntimeWarning,
                    stacklevel=2,
                )
            continue

        drawn_energy = sum(rhs_terms)
        # rhs = (alpha / (1 - alpha)) * drawn_energy
        rhs = alpha * drawn_energy
        #print('drawn_energy', drawn_energy)
        #print('rhs', rhs)

        # LHS: export energy
        lhs_terms = []
        for ek in export_keys:
            eport = link_ports.get(ek, 0)
            var = _get_link_p_var(m, int(eport))
            if var is None:
                continue

            ek_name = _resolve_name_in_var(var, ek)
            if ek_name not in set(var.coords["name"].values):
                continue

            pexp = var.sel(snapshot=snaps, name=ek_name)
            lhs_terms.append((pexp * dt).sum("snapshot"))

        if not lhs_terms:
            # skip this scenario, keep going
            if warn:
                warnings.warn(
                    f"[add_max_RE_sales_constraint] No export term found for scenario={scen}. "
                    f"Check export link presence/variables. (skipping scenario)",
                    RuntimeWarning,
                    stacklevel=2,
                )
            continue

        export_energy = sum(lhs_terms)
        #print('export_energy', export_energy)
        #print('lhs_terms', lhs_terms)

        cname = name if scen is None else f"{name}__scen_{scen}"
        m.add_constraints(export_energy <= rhs, name=cname)
        any_constraint_added = True

    if (not any_constraint_added) and warn:
        warnings.warn(
            "[add_max_RE_sales_constraint] Constraint not added for any scenario "
            "(all scenarios skipped due to missing terms).",
            RuntimeWarning,
            stacklevel=2,
        )


def add_grid_connection_shared_capacity_constraint(
    n,
    m,
    import_link: str = "DK1_to_ElDK1_buy",
    export_link: str = "El3_to_DK1",
    name: str = "grid_connection__shared_capacity",
    warn: bool = True,
):
    """
    Ties the shared import link's p_nom to the export link's p_nom so only one
    physical grid-connection capacity is ever paid for (see
    ``build_network()``'s grid-connection consolidation step and
    ``add_local_el_connections`` in ``prepare_network.py``).

    Only adds the constraint when ``n.meta["consolidated_grid_connection"]`` is
    True *and* both links are independently re-confirmed present -- the flag is
    never trusted alone (same belt-and-suspenders style as
    :func:`add_max_RE_sales_constraint`). An n_flags configuration with only one
    side present (e.g. a pure-import site with no export capability, or a fully
    self-sufficient renewables site that never buys from the grid) has nothing
    to share -- that link's own capital_cost was left untouched at build time,
    and this function silently skips, exactly like every other custom
    constraint in this module never raises for a missing model element.

    A single equality constraint, not one per snapshot. Unlike
    :func:`add_max_RE_sales_constraint` (which ties snapshot-indexed dispatch
    variables that *are* broadcast per scenario), ``p_nom`` is a shared,
    scenario-invariant first-stage investment variable in PyPSA's optimisation
    -- confirmed by :func:`add_custom_constraints_stores`'s own p_nom-tying
    logic a few lines above ("If your p_nom/e_nom variables are (name) only...
    adding ONE constraint is sufficient, shared across scenarios"). So no
    per-scenario looping is needed here. Each link's own native PyPSA bound on
    dispatch (``p(t) <= p_nom``) then caps hourly flow for free, once the two
    ``p_nom`` variables are tied together -- no per-timestep constraints
    needed either.

    The constraint name deliberately contains ``"__"`` so it's automatically
    picked up by :func:`export_constraint_duals`'s generic custom-constraint
    export (``custom = [k for k in n.model.constraints if "__" in k]``),
    matching how :func:`add_max_RE_sales_constraint`'s stochastic-mode
    constraints already get their duals exported.

    Note for ``near-optimal_dev3`` / NOS: like :func:`add_max_RE_sales_constraint`,
    PyPSA's native ``optimize_mga*`` never calls ``extra_functionality``, so if
    this consolidation is ported to that branch, ``_solve_mga_in_direction``'s
    ``apply_custom_constraints`` must also re-apply this constraint the same
    way it already re-applies ``add_max_RE_sales_constraint`` -- otherwise the
    near-optimal space would be computed against the wrong (looser) feasible
    region, exactly the bug that pattern exists to avoid.
    """

    def _skip(msg: str):
        if warn:
            warnings.warn(f"[{name}] {msg} (skipping constraint)", RuntimeWarning, stacklevel=2)
        return

    meta = getattr(n, "meta", None) or {}
    if not meta.get("consolidated_grid_connection", False):
        return _skip("network.meta['consolidated_grid_connection'] is not set")

    # a stochastic network indexes links by (scenario, name)
    link_names = set(n.links.index.get_level_values(-1))
    if import_link not in link_names or export_link not in link_names:
        return _skip(f"'{import_link}' and/or '{export_link}' not present in this network")

    def _link_p_nom_expr(link_key):
        if "Link-p_nom" not in m.variables:
            return None
        v = m.variables["Link-p_nom"]
        if "name" not in v.dims:
            return None
        names = list(v.coords["name"].values)
        if names and isinstance(names[0], tuple):
            matches = [k for k in names if (k[-1] if isinstance(k, tuple) else k) == link_key]
            if not matches:
                return None
            key = matches[0]
        else:
            if link_key not in names:
                return None
            key = link_key
        return v.sel(name=key, drop=True)   # see _safe_sel in add_custom_constraints_stores

    import_expr = _link_p_nom_expr(import_link)
    export_expr = _link_p_nom_expr(export_link)
    if import_expr is None or export_expr is None:
        return _skip(
            f"could not resolve Link-p_nom variable for '{import_link}' and/or '{export_link}'"
        )

    m.add_constraints(import_expr == export_expr, name=name)


# --- OPTIMIZATION-----
def _apply_common_overrides(solver, opts, threads=None, time_limit=None):
    if threads is not None:
        key = "Threads" if solver == "gurobi" else "threads"
        opts[key] = int(threads)
    if time_limit is not None:
        key = "TimeLimit" if solver == "gurobi" else "time_limit"
        opts[key] = float(time_limit)

def mip_options(solver, mip_gap=None, mip_time_limit=None):
    """Solver options that stop a MILP early: relative gap and time limit.

    Applied only to models with integer variables, so an LP keeps solving
    to optimality without a time limit. ``None`` leaves the solver default.
    """
    gurobi = solver == "gurobi"
    opts = {}
    if mip_gap is not None:
        opts["MIPGap" if gurobi else "mip_rel_gap"] = float(mip_gap)
    if mip_time_limit is not None:
        opts["TimeLimit" if gurobi else "time_limit"] = float(mip_time_limit)
    return opts


DUALITY_RTOL = 1e-5


def _constraint_dual_dataset(con):
    """Dual and right-hand side of one linopy constraint, masked entries as NaN.

    Returns None when the constraint carries no dual (e.g. a MILP solve).
    """
    if "dual" not in con.data:
        return None
    active = con.labels != -1
    ds = xr.Dataset({"dual": con.dual.where(active), "rhs": con.rhs.where(active)})
    signs = np.unique(con.sign.values.astype(str))
    if len(signs) == 1:
        ds.attrs["sign"] = str(signs[0])
    else:
        ds["sign"] = con.sign.astype(str)
    # Drop scalar coordinates left over from selections; they collide across groups.
    return ds.drop_vars([k for k in ds.coords if k not in ds.dims])


def _objective_constant(m):
    try:
        return float(m.objective.expression.const.sum())
    except AttributeError:
        return 0.0


def _bounded_variable_terms(m):
    """Objective share of variables with linopy bounds: reduced cost × value.

    PyPSA writes almost every bound as an explicit constraint, whose dual is
    exported. The exception is ``objective_constant``, the capex of existing
    assets, which PyPSA adds as a variable fixed by ``lower = upper``. Its share
    of the objective is carried by the reduced cost ``r = c - Aᵀy``, which
    linopy does not return, so it is computed here from the model matrices.

    Returns ``{variable name: sum of r_j * x_j}`` for every bounded variable.
    """
    bounded = []
    for key, var in m.variables.items():
        active = var.labels != -1
        lower, upper = var.lower.where(active), var.upper.where(active)
        if bool(((lower != 0) & np.isfinite(lower)).any()) or bool(np.isfinite(upper).any()):
            bounded.append(key)
    if not bounded:
        return {}

    M = m.matrices
    vlabels = M.vlabels
    y = np.nan_to_num(M.dual)
    terms = {}
    for key in bounded:
        labels = m.variables[key].labels.values.ravel()
        cols = np.flatnonzero(np.isin(vlabels, labels[labels != -1]))
        reduced = M.c[cols] - M.A[:, cols].T @ y
        terms[key] = float(np.nansum(reduced * M.sol[cols]))
    return terms


def dual_objective(n):
    """Objective rebuilt from the duals alone (strong duality).

    For an LP solved to optimality
    ``objective = sum(rhs * dual) + sum(reduced cost * value of bounded variables)
    + objective constant``. In PyPSA the bounded-variable term is the capex of
    existing assets (variable ``objective_constant``), and zero in greenfield runs.

    Returns a dict with ``objective``, ``dual_objective``, ``residual`` (relative),
    ``by_constraint`` (pd.Series of rhs·dual per constraint), ``bounded_variables``
    ({name: reduced cost × value}) and ``objective_constant``; None without duals.
    """
    m = n.model
    parts = {}
    for key, con in m.constraints.items():
        ds = _constraint_dual_dataset(con)
        if ds is not None:
            parts[key] = float((ds["rhs"] * ds["dual"]).sum())
    if not parts:
        return None

    bounded = _bounded_variable_terms(m)
    const = _objective_constant(m)
    objective = float(m.objective.value)
    dual_obj = sum(parts.values()) + sum(bounded.values()) + const
    return {
        "objective": objective,
        "dual_objective": dual_obj,
        "objective_constant": const,
        "residual": abs(objective - dual_obj) / max(abs(objective), 1.0),
        "by_constraint": pd.Series(parts).sort_values(key=abs, ascending=False),
        "bounded_variables": bounded,
    }


def export_all_duals(n, outpath, compress=True):
    """Write the dual and right-hand side of every linopy constraint to NetCDF.

    Each constraint goes into its own NetCDF group, named after the constraint,
    with variables ``dual`` and ``rhs`` and the constraint sign as attribute.
    Separate groups keep each constraint on its own coordinates: merging them
    into one dataset (``m.dual``) outer-joins the shared ``name`` dimension and
    pads every constraint with NaN for all components in the model.

    The root group stores the objective, its constant, the reduced-cost terms
    of bounded variables (``bounded_term:<variable>``, the capex of existing
    assets in PyPSA) and the strong-duality residual, so the objective can be rebuilt from the file alone with
    :func:`dual_objective_from_file`. Read the groups with :func:`load_duals`.

    Returns the :func:`dual_objective` summary, or None if there are no duals.
    """
    summary = dual_objective(n)
    if summary is None:
        warnings.warn(
            "No constraint duals were available to export (MILP solve, or the "
            "solver returned no shadow prices). Skipping dual export; the primal "
            "solution is unaffected.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    outpath = Path(outpath)
    outpath.parent.mkdir(parents=True, exist_ok=True)

    root = xr.Dataset(attrs={
        "objective": summary["objective"],
        "dual_objective": summary["dual_objective"],
        "objective_constant": summary["objective_constant"],
        "duality_residual": summary["residual"],
        "constraints": ",".join(summary["by_constraint"].index),
        "bounded_variables": ",".join(summary["bounded_variables"]),
        **{f"bounded_term:{k}": v for k, v in summary["bounded_variables"].items()},
    })
    root.to_netcdf(outpath, mode="w")

    for key, con in n.model.constraints.items():
        ds = _constraint_dual_dataset(con)
        if ds is None:
            continue
        encoding = {}
        if compress:
            encoding = {v: {"zlib": True, "complevel": 4}
                        for v in ds.data_vars if ds[v].dtype.kind == "f"}
        ds.to_netcdf(outpath, mode="a", group=key.replace("/", "_"), encoding=encoding)

    return summary


def load_duals(path):
    """Read a file written by :func:`export_all_duals` into ``{constraint: Dataset}``."""
    root = xr.open_dataset(path)
    names = [k for k in root.attrs.get("constraints", "").split(",") if k]
    root.close()
    return {k: xr.load_dataset(path, group=k.replace("/", "_")) for k in names}


def dual_objective_from_file(path):
    """Rebuild the objective from a duals file alone.

    ``sum(rhs * dual)`` over all constraint groups, plus the bounded-variable
    terms (existing-asset capex) and the objective constant from the root attributes.
    """
    with xr.open_dataset(path) as root:
        attrs = dict(root.attrs)
    const = float(attrs.get("objective_constant", 0.0))
    bounded = sum(float(v) for k, v in attrs.items() if k.startswith("bounded_term:"))
    duals = sum(float((ds["rhs"] * ds["dual"]).sum()) for ds in load_duals(path).values())
    return duals + bounded + const


def _assign_all_duals_to_network(n):
    """Write every dual PyPSA can place onto the network as ``mu_*`` attributes.

    ``solve_model`` has already assigned the standard duals and divided the bus
    prices by the snapshot weightings. A second ``assign_duals`` call overwrites
    ``marginal_price`` with the raw duals, so the scaled prices are restored
    afterwards, also when the call fails part-way (custom constraints with
    scenarios raise ``NotImplementedError`` in PyPSA).
    """
    prices = n.buses_t.marginal_price.copy()
    try:
        n.optimize.assign_duals(assign_all_duals=True)
    except Exception as e:
        print(f"⚠️ PyPSA could not assign all duals to the network (continuing): {e}")
    finally:
        n.buses_t["marginal_price"] = prices


def build_model_solve_network(
    n,
    results_folder,
    solver="gurobi",
    profile="gurobi-default",   # <-- explicit default
    io_api="direct",
    n_config=None,
    time_limit=None,
    threads=None,
    overrides=None,
    mip_gap=0.005,
    mip_time_limit=3600,
    collect_all_duals=False,
    compress_duals=True,
    return_model=True,
    n_name=None,
    _site_step=None,
):
    """
    Build the linopy model and add all custom constraints.

    With site network pipes that have a fixed cost per km, the network design
    runs in two steps (scripts/site_networks.py): step 1 is a MILP with a binary
    build decision per pipe; step 2 keeps the pipes built in step 1 and solves
    the LP with the cost per MW per km only.
    """
    from scripts.site_networks import (add_bidirectional_sync, add_corridor_build_binaries, built_pipes,
                                       has_fixed_cost_pipes, keep_only, pipe_big_m, pipe_fixed_cost,
                                       pipe_links, set_link_attr)
    if _site_step is None and has_fixed_cost_pipes(n):
        print("[site] step 1: MILP chooses the pipe corridors")
        build_model_solve_network(n, results_folder, solver=solver, profile=profile, io_api=io_api,
                                  n_config=n_config, time_limit=time_limit, threads=threads, overrides=overrides,
                                  mip_gap=mip_gap, mip_time_limit=mip_time_limit, collect_all_duals=False,
                                  return_model=False, n_name=n_name, _site_step=1)
        chosen = built_pipes(n)
        fixed = pipe_fixed_cost(n, chosen)
        dropped = keep_only(n, chosen)
        fwd, rev = pipe_links(n, extendable_only=False)
        set_link_attr(n, fwd.append(rev), "fixed_cost", 0.0)
        n.meta = getattr(n, "meta", {}) or {}
        n.meta.update({"site_pipes_built": list(chosen), "site_pipe_fixed_cost": fixed})
        print(f"[site] step 1: {len(chosen)} pipes built, {len(dropped)} removed; fixed pipe cost "
              f"{fixed:,.0f} EUR/year (constant in step 2); step 2: LP")

    def _normalize_component_index_names(n):
        for attr in ["carriers", "buses", "links", "generators", "loads", "stores"]:
            if hasattr(n, attr):
                df = getattr(n, attr)
                idx = getattr(df, "index", None)
                if idx is None:
                    continue
                if isinstance(idx, pd.MultiIndex):
                    continue
                if idx.name != "name":
                    df.index.name = "name"
        try:
            if getattr(n.snapshots, "name", None) not in (None, "snapshot"):
                n.snapshots.name = "snapshot"
        except Exception:
            pass

    def assert_unique_component_names(n):
        for comp_name in ["buses", "links", "generators", "loads", "stores", "carriers"]:
            df = getattr(n, comp_name, None)
            if df is None:
                continue
            idx = df.index
            if isinstance(idx, pd.MultiIndex):
                dup = idx[idx.duplicated()].unique()
                if len(dup):
                    raise ValueError(f"{comp_name} has duplicated MultiIndex entries, e.g. {list(dup[:10])}")
            else:
                dup = idx[idx.duplicated()].unique()
                if len(dup):
                    raise ValueError(f"{comp_name} has duplicated names: {list(dup[:20])}")

    _normalize_component_index_names(n)

    # ---- MILP + stochastic note ----
    # Unit commitment works on scenario networks from PyPSA 1.4, but the MILP
    # grows with the number of scenarios and EVPI is only meaningful when the
    # MIP gap is well below EVPI itself.
    _committable_links = (
        n.links.index[n.links["committable"].astype(bool)].tolist()
        if "committable" in n.links.columns else []
    )
    if _committable_links and stochastic["stochastic"]:
        print(
            f"[solve] stochastic MILP: committable links {_committable_links}. "
            "Expect longer solves; for EVPI set optimization.mip_gap well "
            "below it (e.g. 1e-4)."
        )

    try:
        # explicit, as the default flips to False in PyPSA 2.0; True keeps
        # n.objective comparable with runs from PyPSA 1.0.7
        m = n.optimize.create_model(include_objective_constant=True)
        print("Model variables:", list(m.variables))

        if getattr(n, "model", None) is not m:
            n.model = m
    except ValueError as e:
        if "Objective function could not be created" in str(e):
            n.meta = getattr(n, "meta", {}) or {}
            n.meta["objective"] = 0.0
            n.meta["opt_status"] = "skipped"
            n.meta["opt_termination"] = "no_costs"
            return None
        raise

    # ----  custom constraints  ----

    add_max_RE_sales_constraint(
        n,
        m,
        bus="El3",
        export_pattern="El3_to",
        export_bus="ElDK1 sell bus",
        alpha=max_RE_to_grid,
        name="El3_export_fraction_of_total_RE",
        n_flags=n_flags,
        include_agents=["biogas", "electrolysis", "methanation", "meoh"],  # NOTE DO NOT INCLUDE CENTRAL HEAT
    )

    add_grid_connection_shared_capacity_constraint(n, m)

    add_shared_capacity_constraints(n, m)

    add_custom_constraints_stores(n, m, n_config=n_config)

    add_bidirectional_sync(n)
    if _site_step == 1:
        add_corridor_build_binaries(n, big_m=pipe_big_m(n))

    assert_unique_component_names(n)

    """
    Solve model
    """
    solver = solver.lower()

    # If user passes profile=None, fall back to a sensible default
    if profile is None:
        profile = "gurobi-default" if solver == "gurobi" else "highs-default"

    # Validate profile exists (clear error)
    if solver not in SOLVER_PROFILES:
        raise ValueError(f"Unknown solver '{solver}'. Available: {list(SOLVER_PROFILES)}")
    if profile not in SOLVER_PROFILES[solver]:
        raise ValueError(
            f"Unknown profile '{profile}' for solver '{solver}'. "
            f"Available: {list(SOLVER_PROFILES[solver].keys())}"
        )

    base = SOLVER_PROFILES[solver][profile]

    opts = deepcopy(base)
    _apply_common_overrides(solver, opts, threads=threads, time_limit=time_limit)
    is_milp = bool(len(n.model.binaries) or len(n.model.integers))
    if is_milp:
        mip_opts = mip_options(solver, mip_gap, mip_time_limit)
        opts.update(mip_opts)
        print(f"[solve] MILP: {mip_opts}")
    if overrides:
        opts.update(overrides)

    if n_name is None:
        n_name = time.strftime("%Y%m%d_%H%M%S")
    results_folder = Path(results_folder)
    dual_dir = results_folder / "duals"
    dual_dir.mkdir(parents=True, exist_ok=True)

    # ---- Solve (assigns primals, standard duals and scaled prices) ----
    status, condition = n.optimize.solve_model(
        solver_name=solver,
        io_api=io_api,
        assign_all_duals=False,
        **opts,
    )

    # fixed cost of the pipes chosen in step 1: a constant in step 2 (linopy takes no
    # constants in the objective), added after the solve; duals are unchanged
    _site_fixed = float((getattr(n, "meta", {}) or {}).get("site_pipe_fixed_cost") or 0.0)
    if _site_step is None and _site_fixed and status == "ok":
        n._objective = float(n.objective) + _site_fixed   # objective is read-only; _objective is what PyPSA stores and exports

    if condition == "time_limit":
        warnings.warn(
            f"The solver stopped at its time limit ({opts.get('TimeLimit', opts.get('time_limit'))} s). "
            "The network holds the best solution found, which may not be optimal.",
            RuntimeWarning,
            stacklevel=2,
        )

    # ---- All duals: onto the network where PyPSA can, and all to file ----
    dual_export_path = None
    residual = None
    if collect_all_duals and status == "ok":
        _assign_all_duals_to_network(n)

        dual_export_path = dual_dir / f"duals_{n_name}.nc"
        summary = export_all_duals(n, dual_export_path, compress=compress_duals)
        if summary is None:
            dual_export_path = None
        else:
            residual = summary["residual"]
            print(
                f"Duals of {len(summary['by_constraint'])} constraints saved to {dual_export_path}\n"
                f"   objective {summary['objective']:.6g}, from duals {summary['dual_objective']:.6g} "
                f"(relative residual {residual:.1e})"
            )
            if residual > DUALITY_RTOL:
                warnings.warn(
                    f"The objective rebuilt from the duals differs by {residual:.1e} "
                    f"(relative) from the solver objective. Duals are approximate "
                    f"(barrier without crossover?) or a constraint is missing from "
                    f"the export. Bounded variables: {summary['bounded_variables']}",
                    RuntimeWarning,
                    stacklevel=2,
                )

    # ---- meta breadcrumbs ----
    n.meta = getattr(n, "meta", {}) or {}
    n.meta.update({
        "opt_status": str(status),
        "opt_termination": str(condition),
        "opt_solver": solver,
        "opt_milp": is_milp,
        "collect_all_duals": bool(collect_all_duals),
        "duals_path": None if dual_export_path is None else str(dual_export_path),
        "duality_residual": residual,
    })

    if return_model:
        return status, condition, solver, opts, getattr(n, "model", None)
    return status, condition, solver, opts


def optimal_network_only(n_opt):
    """function that removes unused: buses, links, stores, generators, storage_units and loads,
     from the plot of the optimal network"""
    n = n_opt

    idx_gen_zero = n.generators.p_nom_opt[n.generators.p_nom_opt == 0].index
    idx_lnk_zero = n.links.p_nom_opt[n.links.p_nom_opt == 0].index
    idx_str_zero = n.stores.e_nom_opt[n.stores.e_nom_opt == 0].index
    idx_stg_zero = n.storage_units.p_nom_opt[n.storage_units.p_nom_opt == 0].index

    for g in idx_gen_zero:
        n.remove('Generator', g)
    for l in idx_lnk_zero:
        n.remove('Link', l)
    for s in idx_str_zero:
        n.remove('Store', s)
    for su in idx_stg_zero:
        n.remove('StorageUnit', su)

    bus_ok = set(n.links.bus0.values) | set(n.links.bus1.values) | set(n.links.bus2.values) | set(
        n.links.bus3.values) | set(n.links.bus4.values) | set(n.generators.bus.values) | set(n.stores.bus.values) | set(
        n.storage_units.bus.values) | set(n.loads.bus.values)
    bus_zero = list(set(n.buses.index.values) - bus_ok)

    if len(bus_zero):
        for b in bus_zero:
            n.remove('Bus', b)
    return n

# ---- STOCHASTIC OPTIMIZATION

def _get_objective_value(n):
    if hasattr(n, "objective") and n.objective is not None:
        try:
            return float(n.objective)
        except Exception:
            pass

    m = getattr(n, "model", None)
    if m is not None and getattr(m, "objective", None) is not None:
        val = getattr(m.objective, "value", None)
        if val is not None:
            return float(val)

    meta = getattr(n, "meta", None) or {}
    if "objective" in meta and meta["objective"] is not None:
        return float(meta["objective"])

    raise AttributeError("Could not find objective value on network.")


# ---- SAVE & EXPORT RESULTS
def resolution_label(resolution) -> str:
    """Canonical label for the model time step: '15min', '1h', '3h'. Empty/None/False -> '1h'.
    NOTE: keep identical copy in Snakefile and scripts/helpers.py. defined twice
    as to avoid importing the helpers script."""
    if not resolution:
        return "1h"
    m = re.fullmatch(r"\s*(\d+)\s*(min|h)\s*", str(resolution))
    if not m:
        raise ValueError(f"Invalid resolution {resolution!r}: use e.g. '15min', '1h', '3h'.")
    minutes = int(m[1]) * (60 if m[2] == "h" else 1)
    return f"{minutes // 60}h" if minutes % 60 == 0 else f"{minutes}min"

def file_name_network(n, n_flags, run_name, inputs_dict, targets_dict, En_price_year, stochastic, resolution=None):
    """Return the output network name: {run_name}_{year}_{det|stc}_{res}.

    Mirrors build_network_name() in Snakefile.  The full configuration is
    stored inside the network .nc file so encoding it in the path is not
    required, and keeping names short avoids Windows' 260-char path limit.
    """
    
    year = int(En_price_year)
    stch = "stc" if stochastic else "det"
    res = resolution_label(resolution)
    return f"{run_name}_{year}_{stch}_{res}"


def save_config(results_folder, c):
    """Write a structured config_run.yaml fingerprint of the current run.

    Sections follow the source-file hierarchy::

        config       merged config.default.yaml + config.yaml
        n_config     merged n_config.default.yaml + n_config.yaml (by component)
        n_options    options: section of n_config (by option name)
        p_config     merged p_config.default.yaml + p_config.yaml -- the globals
                     and the RESOLVED stream frame (${...} already substituted,
                     circuits already expanded), i.e. the states the run actually
                     used rather than the text that produced them
        plots_config merged plots_config.default.yaml

    NaN values within n_config / n_options rows are omitted so only
    parameters that are actually set appear.
    """
    import math

    networks_folder = create_folder_if_not_exists(results_folder, "networks")

    def _drop_nan(d):
        return {k: v for k, v in d.items()
                if not (v is None or (isinstance(v, float) and math.isnan(v)))}

    # ── config ────────────────────────────────────────────────────────────────
    config_section = _to_basic({
        "run_name":              c.run_name,
        "CO2_cost":              c.CO2_cost,
        "CO2_cost_ref_year":     c.CO2_cost_ref_year,
        "En_price_year":         c.En_price_year,
        "year_investment":       c.year_investment,
        "amortization_period":   c.amortization_period,
        "max_RE_to_grid":        c.max_RE_to_grid,
        "latitude":              c.latitude,
        "longitude":             c.longitude,
        "outputs_folder":        c.outputs_folder,
        "targets":               c.targets_dict,
        "n_flags":               c.n_flags,
        "n_flags_opt":           c.n_flags_opt,
        "rfnbos_dict":           c.rfnbos_dict,
        "USD_to_EUR":            c.USD_to_EUR,
        "EUR_to_DKK":            c.EUR_to_DKK,
        "discount_rate":         c.discount_rate,
        "stochastic":            c.stochastic,
        "tariffs_dict":          c.tariffs_dict,
        "optimization":          c.optimization,
        "clustering":            c.clustering,
        "rolling_horizon":       c.rolling_horizon,
    })

    # ── n_config (component name → params, NaN dropped) ───────────────────────
    n_config_section = {
        comp: _drop_nan(_to_basic(row.to_dict()))
        for comp, row in c.n_config.iterrows()
    }

    # ── n_options (option name → params, NaN dropped) ─────────────────────────
    n_options_section = {
        opt: _drop_nan(_to_basic(row.to_dict()))
        for opt, row in c.n_options.iterrows()
    }

    # ── p_config (globals + resolved stream states, NaN dropped) ──────────────
    # The RESOLVED frame is recorded, not the raw YAML: "${T_max_comp}" and the
    # circuit expansion are already applied, so this is what the compressors and
    # heat-circuit assignment actually saw. Without it two runs differing only in
    # a pressure or a temperature produce identical fingerprints.
    p_config_section = {
        "globals": _to_basic(c.p_globals),
        "streams": {
            name: _drop_nan(_to_basic(row.to_dict()))
            for name, row in c.p_streams.iterrows()
        },
    }

    # ── plots_config ──────────────────────────────────────────────────────────
    plots_section = _to_basic(c.plt_config)

    output = {
        "config":       config_section,
        "n_config":     n_config_section,
        "n_options":    n_options_section,
        "p_config":     p_config_section,
        "plots_config": plots_section,
    }

    path = Path(networks_folder) / "config_run.yaml"
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(output, f, sort_keys=False, allow_unicode=True)


def load_run_config(results_folder):
    """Load the ``config_run.yaml`` fingerprint written by :func:`save_config`
    next to a solved network's outputs, if present. Returns ``{}`` if absent
    (e.g. an older run predating this mechanism).

    Rules that only *interpret* an already-solved, fixed network (plotting,
    CSV export) should describe it using the config that actually produced
    it, not whatever ``config.yaml``/``n_config.yaml`` currently say -- which
    may have drifted since the solve if an individual rule is rerun later.
    See :func:`apply_run_config_overrides`.
    """
    path = Path(results_folder) / "networks" / "config_run.yaml"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def apply_run_config_overrides(c, run_cfg):
    """Return a config-like object describing a solved network by its own
    recorded ``config_run.yaml`` (from :func:`load_run_config`) rather than
    the live config module ``c``.

    ``c`` itself is never mutated: a shim copying all of ``c``'s attributes
    is built, then overlaid with whichever recorded values are present in
    ``run_cfg``. If ``run_cfg`` is empty (no ``config_run.yaml`` found),
    ``c`` is returned unchanged -- this is a no-op fallback, not an error,
    so callers can use this unconditionally.
    """
    if not run_cfg:
        return c

    from types import SimpleNamespace
    shim = SimpleNamespace(**{k: v for k, v in vars(c).items() if not k.startswith("_")})

    cfg = run_cfg.get("config", {})
    for attr in (
        "USD_to_EUR", "amortization_period", "discount_rate",
        "n_flags_opt", "stochastic", "targets_dict", "optimization",
    ):
        if attr in cfg:
            setattr(shim, attr, cfg[attr])

    n_config = run_cfg.get("n_config")
    if n_config:
        shim.n_config = pd.DataFrame.from_dict(n_config, orient="index").sort_index()

    plots_config = run_cfg.get("plots_config")
    if plots_config:
        plot_cfg = plots_config.get("plotting", {})
        if "capacity_items" in plot_cfg:
            shim.items = plot_cfg["capacity_items"]
        if "bus_list_mp" in plot_cfg:
            shim.bus_list_mp = plot_cfg["bus_list_mp"]
        if "capacity_threshold_default" in plot_cfg:
            shim.capacity_threshold_default = float(plot_cfg["capacity_threshold_default"])
        if "carrier_colors" in plots_config:
            shim.carrier_colors = dict(plots_config["carrier_colors"])

    return shim


def reallocate_grid_connection_capex(n, tolerance: float = 0.01):
    """
    Post-processing only: reallocate the shared grid-connection link's capital
    cost onto the individual import/export links it actually represents, in
    proportion to each link's own share of flow at the year's peak-usage
    hour(s) -- so per-agent reporting (``save_full_component_csv``,
    ``compute_payback_by_agent`` in ``plots.py``) reflects who actually drove
    the shared connection's size, with no code changes needed in either
    function (they already read ``capital_cost``/``p_nom_opt`` straight off
    ``n.links``).

    Mutates ``n`` in memory only -- never writes to disk, and never touches
    the optimisation. Meant to be called right after a network is loaded for
    reporting (e.g. in ``snakemake_plot.py``, immediately after
    ``zero_small_capacities`` -- same "clean in-memory before analysis"
    pattern already used there). No-op if
    ``n.meta["consolidated_grid_connection"]`` isn't True, or if either the
    shared import link or the export link is missing (nothing was
    consolidated for this network -- see ``build_network()``'s
    grid-connection consolidation step).

    Method, no LP duals needed: sum flow across the shared import link's
    branches (identified structurally, by ``bus0 == "ElDK1 buy bus"`` --
    robust to which agents happen to be active) plus the export link, for
    every snapshot. The hour(s) within ``tolerance`` of the combined peak are
    the ones that actually forced the shared connection to be as big as it
    is -- average each link's share of flow at just those hour(s), and give
    it that same share of the shared link's total capex. The shared link's
    own ``capital_cost`` is zeroed afterward so the total isn't
    double-counted (mirrors the "external_grids should carry no allocated
    cost" principle this whole design follows).
    """
    meta = getattr(n, "meta", None) or {}
    if not meta.get("consolidated_grid_connection", False):
        return

    shared_import_link = "DK1_to_ElDK1_buy"
    export_link = "El3_to_DK1"
    if shared_import_link not in n.links.index or export_link not in n.links.index:
        return

    branch_links = list(n.links.index[n.links["bus0"] == "ElDK1 buy bus"])
    flow_links = branch_links + [export_link]

    p0 = n.links_t.p0
    if isinstance(p0.columns, pd.MultiIndex):
        # p_nom (capacity) is scenario-invariant, but dispatch isn't; average
        # across scenarios as a pragmatic approximation for this
        # reporting-only reallocation (never used in the optimisation).
        p0 = p0.T.groupby(level=-1).mean().T     # groupby(axis=1) was removed in pandas 3

    flow = pd.DataFrame(
        {name: (p0[name] if name in p0.columns else 0.0) for name in flow_links},
        index=n.snapshots,
    ).clip(lower=0.0)
    combined = flow.sum(axis=1)

    if combined.empty or combined.max() <= 0:
        # nothing ever dispatched through the shared connection -- nothing to
        # reallocate off of; leave costs as build_network() left them.
        return

    peak = combined.max()
    near_peak_snapshots = combined.index[combined >= peak * (1.0 - tolerance)]
    shares = flow.loc[near_peak_snapshots].mean(axis=0)
    total_share = float(shares.sum())
    if total_share <= 0:
        return
    shares = shares / total_share

    total_capex = float(
        n.links.at[shared_import_link, "capital_cost"]
        * n.links.at[shared_import_link, "p_nom_opt"]
    )

    for name in flow_links:
        p_nom_opt = float(n.links.at[name, "p_nom_opt"])
        allocated_eur_per_year = total_capex * float(shares.get(name, 0.0))
        n.links.at[name, "capital_cost"] = (
            allocated_eur_per_year / p_nom_opt if p_nom_opt > 1e-9 else 0.0
        )

    n.links.at[shared_import_link, "capital_cost"] = 0.0


def _constraint_label(group):
    """Constraint-name fragment for a shared-capacity group."""
    return str(group).replace(" ", "_")


def add_shared_capacity_constraints(n, m, dispatch_only=False, warn=True):
    """Operating modes of one reactor share its capacity (see ``consolidate_shared_capacity``).

    For every group in ``n.meta["shared_capacity"]`` this adds:

    1. ``shared_capacity__<group>``, one row per snapshot (and scenario):
       ``sum_l k_l * p_l(t) <= sum_c k_c * P_c``.
       The modes together never use more reactor than exists.
    2. ``shared_capacity_tie__<group>__<link>``, one row per tied mode:
       ``k_l * P_l = k_payer * P_payer``, so each mode's capacity shows what the
       reactor can do in that mode. Skipped with ``dispatch_only=True``.

    ``dispatch_only=True`` is for rolling horizon windows: capacities are fixed
    there, so only the per-snapshot rule 1 is needed. Missing links or variables
    skip a group with a warning; nothing raises.
    """
    def _skip(msg):
        if warn:
            warnings.warn(f"[shared_capacity] {msg} (skipping)", RuntimeWarning, stacklevel=3)

    groups = (getattr(n, "meta", None) or {}).get("shared_capacity") or {}
    if not groups:
        return
    if "Link-p" not in m.variables:
        return _skip("no Link-p variable in the model")
    p = m.variables["Link-p"]
    p_names = {(k[-1] if isinstance(k, tuple) else k) for k in p.coords["name"].values}
    p_nom = m.variables["Link-p_nom"] if "Link-p_nom" in m.variables else None
    ext_names = set() if p_nom is None else set(p_nom.coords["name"].values)

    # fixed capacity of a link (stochastic networks index links by (scenario, name))
    static_name = n.links.index.get_level_values(-1)
    def _fixed_p_nom(link):
        return float(n.links["p_nom"][static_name == link].iloc[0])

    for group, spec in groups.items():
        label = _constraint_label(group)
        missing = [l for l in spec["use"] if l not in p_names]
        if missing:
            _skip(f"{group}: no dispatch variable for {missing}")
            continue

        lhs = None
        for link, k in spec["use"].items():
            term = float(k) * p.sel(name=link, drop=True)
            lhs = term if lhs is None else lhs + term
        rhs_const = 0.0
        for link, k in spec["capacity"].items():
            if link in ext_names:
                lhs = lhs - float(k) * p_nom.sel(name=link, drop=True)
            else:
                rhs_const += float(k) * _fixed_p_nom(link)
        m.add_constraints(lhs <= rhs_const, name=f"shared_capacity__{label}")

        if dispatch_only:
            continue
        payer = spec.get("payer")
        for link, k in (spec.get("tied") or {}).items():
            if payer not in ext_names or link not in ext_names:
                continue
            m.add_constraints(
                float(k) * p_nom.sel(name=link, drop=True)
                - float(spec["use"][payer]) * p_nom.sel(name=payer, drop=True) == 0,
                name=f"shared_capacity_tie__{label}__{_constraint_label(link)}",
            )


def reallocate_shared_capacity_capex(n):
    """Reporting only: split each shared reactor's cost over its modes by reactor use.

    The paying link carries the whole reactor cost in the optimisation. For
    per-technology results (LCOP, payback, cost tables), each extendable mode
    gets the share ``sum_t w_t k_l p_l(t) / sum_t w_t sum_j k_j p_j(t)`` of that
    cost, so a mode that never runs carries none. ``EXI_`` links keep their own
    costs. In stochastic networks the capacity is shared by all scenarios, so
    dispatch is weighted by scenario probability and the same split is written
    to every scenario's row. Mutates ``n`` in memory only. No-op without
    ``n.meta["shared_capacity"]``.
    """
    groups = (getattr(n, "meta", None) or {}).get("shared_capacity") or {}
    if not groups:
        return
    stochastic = isinstance(n.links.index, pd.MultiIndex)
    w_t = n.snapshot_weightings["generators"]
    p0 = n.links_t.p0
    if stochastic:
        w_s = n.scenario_weightings["weight"]
        w_s = w_s / w_s.sum()
        p0 = sum(p0.xs(s, axis=1, level=0) * float(w) for s, w in w_s.items())
    names = n.links.index.get_level_values(-1)

    def _rows(link):
        return n.links.index[names == link]

    for group, spec in groups.items():
        payer = spec.get("payer")
        if payer is None or not len(_rows(payer)):
            continue
        links = [payer] + [l for l in (spec.get("tied") or {}) if len(_rows(l))]
        use = {l: float(spec["use"][l] * (p0[l].clip(lower=0) * w_t).sum()) if l in p0 else 0.0
               for l in links}
        total_use = sum(use.values())
        if total_use <= 0:
            continue
        payer_row = n.links.loc[_rows(payer)[0]]
        total_capex = float(payer_row["capital_cost"] * payer_row["p_nom_opt"])
        for l in links:
            rows = _rows(l)
            cap = float(n.links.loc[rows[0], "p_nom_opt"])
            n.links.loc[rows, "capital_cost"] = (
                total_capex * use[l] / total_use / cap if cap > 1e-9 else 0.0)


def create_folder_if_not_exists(path, folder_name):
    # general function for storing plots
    folder_path = os.path.join(path, folder_name)
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        print(f"Folder created: {folder_path}")
    #else:
        # print(f"Folder already exists: {folder_path}")
    return folder_path  # Return the full path of the folder

def export_network(n, n_flags, network_name, networks_folder, suffix, model = None):
    """
        Export and optionally plot a PyPSA network and its Linopy model.

        Parameters
        ----------
        n : pypsa.Network
            The network to export.
        n_flags : dict
            Dict of boolean options ('print', 'export').
        network_name : str
            Base name for the exported files.
        suffix : str
            String suffix (e.g., '_OPT', '_DET', etc.) added to filenames.
        model : linopy.Model, optional
            If provided, the Linopy model is saved as .nc in the same folder.
        stochastic : bool

        Returns
        -------
        str or None
            Full path of the exported network file (if any).
        """

    if not n_flags.get("export", False):
        return None

    filename_nc = f"{network_name}{suffix}.nc"
    nc_path = os.path.join(networks_folder, filename_nc)

    n.export_to_netcdf(nc_path)
    print(f"✅ {suffix} PyPSA network saved to: {nc_path}")

    if model is not None:
        try:
            model_filename = f"{network_name}{suffix}_model.nc"
            model_path = os.path.join(networks_folder, model_filename)
            model.to_netcdf(model_path)
            print(f"✅ Linopy model saved to: {model_path}")
        except Exception as e:
            print(f"[WARN] Could not export Linopy model: {e}")

    return nc_path


def save_network_comp_allocation (results_folder, network_comp_allocation):
    # save allocation of compeonts to each agent/plant in pkl file

    networks_folder = create_folder_if_not_exists(results_folder, 'networks')

    networks_folder = Path(networks_folder)
    with open(networks_folder / 'network_comp_allocation.pkl', 'wb') as f:
        pkl.dump(network_comp_allocation, f)

    return


def _to_basic(obj, dataframes_as="records"):
    """Convert common scientific Python objects to YAML-safe Python types."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (np.integer,)):   return int(obj)
    if isinstance(obj, (np.floating,)):  return float(obj)
    if isinstance(obj, (np.bool_,)):     return bool(obj)
    if isinstance(obj, (np.ndarray,)):   return obj.tolist()

    if isinstance(obj, pd.DataFrame):
        if dataframes_as == "records":
            return obj.to_dict(orient="records")
        if dataframes_as == "split":
            return obj.to_dict(orient="split")  # {index, columns, data}
        if dataframes_as == "columns":
            return obj.to_dict(orient="list")   # {col: [..], ...}
        if dataframes_as == "csv":
            return obj.to_csv(index=False)
        if dataframes_as == "summary":
            return {"__type__": "DataFrame",
                    "shape": list(obj.shape),
                    "columns": obj.columns.tolist()}
        return obj.to_dict(orient="records")

    if isinstance(obj, (pd.Series, pd.Index)):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp, dt.datetime, dt.date)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)

    if isinstance(obj, dict):
        return {k: _to_basic(v, dataframes_as) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_basic(v, dataframes_as) for v in obj]

    # Fallback for anything else
    return repr(obj)


def _extract_public_values(module):
    vals = {}
    for k, v in vars(module).items():
        if k.startswith("_"):                       # skip private/special
            continue
        if inspect.ismodule(v) or inspect.isfunction(v) or inspect.isclass(v):
            continue                                # skip callables/classes/modules
        vals[k] = v
    return vals


def zero_small_capacities(n, threshold_mw):
    """Zero solver-noise artifacts in a network loaded for analysis.

    Mirrors the pypsa-eur add_brownfield capacity_threshold logic: extendable
    components whose p_nom_opt (or e_nom_opt for stores) is strictly below
    threshold_mw are treated as "not built" — their optimal capacity and all
    result timeseries are zeroed in-memory so plots, LCOP, and CSV exports see
    a clean network.  The .nc file on disk is never modified.

    Parameters
    ----------
    n : pypsa.Network   (modified in place)
    threshold_mw : float
        Components with ``|p_nom_opt|`` < threshold_mw are zeroed.  Pass 0 to skip.
    """
    import pandas as pd

    if threshold_mw <= 0:
        return

    _RESULT_TS = {
        "generators":    ["p"],
        "links":         ["p0", "p1", "p2", "p3", "p4"],
        "storage_units": ["p", "state_of_charge", "spill"],
        "stores":        ["p", "e"],
    }

    for c_name, attr in [
        ("generators",    "p"),
        ("links",         "p"),
        ("storage_units", "p"),
        ("stores",        "e"),
    ]:
        comp    = getattr(n, c_name)
        nom_opt = f"{attr}_nom_opt"
        nom_ext = f"{attr}_nom_extendable"
        if nom_opt not in comp.columns or nom_ext not in comp.columns:
            continue

        small = comp[nom_ext] & (comp[nom_opt].abs() < threshold_mw)
        small_idx = comp.index[small]
        if small_idx.empty:
            continue

        comp.loc[small_idx, nom_opt] = 0.0

        ts = getattr(n, f"{c_name}_t", None)
        if ts is not None:
            for ts_attr in _RESULT_TS.get(c_name, []):
                df = ts.get(ts_attr) if hasattr(ts, "get") else getattr(ts, ts_attr, None)
                if isinstance(df, pd.DataFrame) and not df.empty:
                    cols = small_idx.intersection(df.columns)
                    if not cols.empty:
                        df.loc[:, cols] = 0.0

        print(f"[zero_small_capacities] {c_name}: zeroed {len(small_idx)} component(s) "
              f"with {nom_opt} < {threshold_mw} MW → {list(small_idx)}")


def tighten_negligible_capacities(n, cost_threshold=1e-3):
    """Shrink negligible-cost extendable capacities to the flow they carry.

    Connector branches and sinks carry zero or a negligible capital cost
    (``loop_tol``), so the solver is indifferent to their size. An interior-point
    solve without crossover can leave them at ~1e5-1e9 MW. Any analysis that
    multiplies capacity by a catalogue investment (payback, reallocated grid
    connection CAPEX) is then swamped. Setting ``*_nom_opt`` to the peak absolute
    flow (store: peak energy) is the size the dispatch actually needs.

    In-memory only, like :func:`zero_small_capacities`: call it before analysis,
    not before export, because rolling horizon fixes capacities from the export.
    """
    for c_name, attr, ts_attr in [
        ("generators", "p", "p"),
        ("links",      "p", "p0"),
        ("stores",     "e", "e"),
    ]:
        comp    = getattr(n, c_name)
        nom_opt = f"{attr}_nom_opt"
        nom_ext = f"{attr}_nom_extendable"
        if comp.empty or nom_opt not in comp.columns or nom_ext not in comp.columns:
            continue
        cheap = comp[nom_ext].astype(bool) & (comp["capital_cost"].abs() <= cost_threshold)
        flows = getattr(n, f"{c_name}_t").get(ts_attr)
        if not cheap.any() or flows is None or flows.empty:
            continue
        idx  = comp.index[cheap].intersection(flows.columns)
        peak = flows[idx].abs().max()
        comp.loc[idx, nom_opt] = np.minimum(comp.loc[idx, nom_opt], peak)


def unscale_stochastic_duals(n):
    """Turn a stochastic network's bus duals back into prices, in place.

    The stochastic objective is the probability-weighted sum of the scenario
    costs, so each scenario's bus dual comes out as ``weight × price`` (e.g.
    20 EUR/MWh for a 200 EUR/MWh product in a scenario of weight 0.1). Dividing
    by the scenario weight restores the price in each scenario. No-op for a
    deterministic network. Call once, after loading and before analysis.
    """
    mp = n.buses_t.marginal_price
    if mp.empty or not isinstance(mp.columns, pd.MultiIndex):
        return
    sw = getattr(n, "scenario_weightings", None)
    if sw is None or len(sw) == 0:
        return
    w = sw["weight"].astype(float)
    w.index = w.index.astype(str)
    scen = mp.columns.get_level_values("scenario").astype(str)
    n.buses_t.marginal_price = mp.div(w.reindex(scen).to_numpy(), axis=1)


# --- replacements for resample_network
def snapshot_step_hours(snapshots) -> float:
    """Length of one snapshot in hours (time level only for MultiIndex/stochastic snapshots)."""
    idx = (snapshots.get_level_values(-1).unique()
           if isinstance(snapshots, pd.MultiIndex) else pd.DatetimeIndex(snapshots))
    if len(idx) < 2:
        return 1.0
    return float((idx[1] - idx[0]) / pd.Timedelta(hours=1))

def set_snapshot_weightings(n) -> float:
    """Set the objective/stores/generators weightings to the step length in hours.
    With it a 15-min step weighs 0.25 h, so annual energy and cost
    totals still add up to 8 760 h, and per-hour standing losses are applied
    correctly.  Returns the step in hours.
    """
    h = snapshot_step_hours(n.snapshots)
    n.snapshot_weightings = n.snapshot_weightings.astype(float)
    n.snapshot_weightings.loc[:, :] = h

    return h

def scale_ramp_limits(n, step_hours: float = None) -> None:
    """Convert ramp TIMES from n_config into PyPSA ramp limits.

    n_config gives, per component, the hours it takes to ramp from 0 to 100 % of p_nom
    (0.25 = 15 min).  PyPSA wants the share of p_nom per snapshot:  limit = step / ramp_time.
    A ramp time <= the step (or <= 0 / blank) cannot bind -> NaN = no constraint.
    Call ONCE, after the components are added and the snapshots are set.
    """
    if n.meta.get("ramp_limits_scaled"):
        raise RuntimeError("scale_ramp_limits was already applied to this network")
    h = step_hours if step_hours is not None else snapshot_step_hours(n.snapshots)
    for comp in ("generators", "links"):
        df = getattr(n, comp)
        for attr in ("ramp_limit_up", "ramp_limit_down"):
            if attr in df.columns:
                t = df[attr].astype(float)
                limit = h / t.where(t > 0)            # NaN for blank or <= 0
                df[attr] = limit.where(limit < 1)     # >= 1 can never bind -> NaN
    n.meta["ramp_limits_scaled"] = True

# def scale_ramp_limits(n, step_hours: float = None) -> None:
#     """Convert ramp limits given per 15min (n_config) to per snapshot.
#     PyPSA applies ramp_limit_up/down per snapshot as a share of p_nom.
#     A limit of 1 or more cannot bind and is dropped (NaN = no ramp constraint).
#     Call ONCE, after the components are added and the snapshots are set.
#     """
#     h = step_hours if step_hours is not None else snapshot_step_hours(n.snapshots)
#     if h == 0.25:
#         return
#     for comp in ("generators", "links"):
#         df = getattr(n, comp)
#         for attr in ("ramp_limit_up", "ramp_limit_down"):
#             if attr in df.columns:
#                 scaled = df[attr] * h / 0.25
#                 df[attr] = scaled.where(scaled < 1)


def dump_params_module(module, dst_folder, filename="params.yaml",
                       dataframes_as="records", sort_keys=False):
    """
    Dump the public contents of `module` to YAML in `dst_folder/filename`.
    dataframes_as: 'records' | 'split' | 'columns' | 'csv' | 'summary'
    """
    params = _extract_public_values(module)
    clean = _to_basic(params, dataframes_as=dataframes_as)

    dst = Path(dst_folder)
    dst.mkdir(parents=True, exist_ok=True)
    path = dst / filename

    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(clean, f, sort_keys=sort_keys, allow_unicode=True)

    return path
