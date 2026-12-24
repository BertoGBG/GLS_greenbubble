"""Extract GreenBubble input data from solved PyPSA-Eur networks (soft-link).

A PyPSA-Eur **project** is a folder ``pypsa-eur/{project}/`` with:

- ``networks/``  one or more solved networks, e.g. the planning horizons of a
  myopic run (``solved_2030.nc``, ``solved_2035.nc``, ...);
- ``resources/`` the onshore-regions GeoJSON of the clustered network.

For the site in ``config.yaml`` (``latitude``, ``longitude``) this module finds
the PyPSA-Eur node whose region contains it and writes, per network, one
folder ``data/{project}/Inputs_{planning year}/`` with:

==============================  ===========================================
file                            content (at the node unless EU-wide)
==============================  ===========================================
``CF_wind.csv``                 onshore wind capacity factor
``CF_solar.csv``                solar capacity factor
``Elspotprices_input.csv``      electricity price (EUR/MWh)
``NG_price_year_input.csv``     natural gas price (EUR/MWh)
``H2_price_input.csv``          hydrogen price (EUR/MWh)
``CO2_stored_price_input.csv``  value of captured CO2 (EUR/t)
``CO2_sequestered_price_input.csv``  CO2 sequestration price (EUR/t), if the bus exists
``DH_price_input.csv``          district heating price (EUR/MWh)
``DH_load_input.csv``           loads on the district heating bus (MW, unscaled)
``Methanol_price_input.csv``    methanol price (EUR/MWh), EU-wide bus
``Oil_price_input.csv``         oil price (EUR/MWh), EU-wide bus
``pypsa_eur_link.json``         scalars and provenance: system CO2 price,
                                node, network, weather year, resolution
==============================  ===========================================

Time series keep the network's native resolution with a UTC index (PyPSA-Eur
snapshots are UTC), like every other GreenBubble input file; the loader brings
them to the model step. ``data/{project}/scenarios.yaml`` lists the planning
horizons used as scenarios and their weights: by default discount weights from
``discount_rate``, so that a plant built in the first horizon is evaluated over
its life (see :func:`horizon_weights`). The PyPSA-Eur and technology-data
versions are read from the PyPSA-Eur config file in ``resources/`` and stored
with the data.

Which buses and carriers are read is set in ``pypsa_eur_link`` in
``config.yaml``; bus names differ between PyPSA-Eur versions and
configurations. The grid CO2 intensity is not extracted: PyPSA-Eur has no
such quantity per node, so the emission-based RFNBO rule cannot be used with
soft-linked data.

This module only extracts data. Using it in a GreenBubble run is a separate
step.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import yaml

DATA_DIR = Path("data")
PYPSA_EUR_DIR = Path("pypsa-eur")


# ── Project layout ──────────────────────────────────────────────────────────

def project_dirs(project: str, root: Path = PYPSA_EUR_DIR) -> tuple[Path, Path]:
    """``(networks dir, resources dir)`` of a PyPSA-Eur project."""
    base = Path(root) / project
    return base / "networks", base / "resources"


def planning_year(path) -> int:
    """Planning year of a network: the last four-digit number in its file name."""
    years = re.findall(r"(?<!\d)(\d{4})(?!\d)", Path(path).stem)
    if not years:
        raise ValueError(f"No planning year (four digits) in network file name {Path(path).name!r}")
    return int(years[-1])


def find_networks(networks_dir: Path, pattern: str) -> dict[int, Path]:
    """``{planning year: network path}`` for the files matching ``pattern``."""
    found = {}
    for path in sorted(Path(networks_dir).glob(pattern)):
        year = planning_year(path)
        if year in found:
            raise ValueError(f"Two networks for planning year {year}: {found[year].name}, {path.name}")
        found[year] = path
    if not found:
        raise FileNotFoundError(f"No network matches {pattern!r} in {networks_dir}")
    return found


def read_pypsa_eur_config(resources_dir: Path) -> dict:
    """Provenance from the PyPSA-Eur config file in ``resources/`` (``config_full*.yaml`` first).

    Returns the PyPSA-Eur version, the technology-data (``data.costs``) version,
    the default discount rate of the annuities, foresight and planning horizons.
    Missing file or keys give None.
    """
    files = sorted(Path(resources_dir).glob("config_full*.y*ml")) or sorted(Path(resources_dir).glob("config*.y*ml"))
    if not files:
        return {"config_file": None}
    cfg = yaml.safe_load(files[0].read_text()) or {}
    costs = cfg.get("costs") or {}
    return {
        "config_file": files[0].name,
        "pypsa_eur_version": cfg.get("version"),
        "technology_data_version": ((cfg.get("data") or {}).get("costs") or {}).get("version"),
        "annuity_discount_rate": (costs.get("fill_values") or {}).get("discount rate"),
        "foresight": cfg.get("foresight"),
        "planning_horizons": cfg.get("planning_horizons"),
    }


TECHNOLOGY_DATA_CONFIG = "https://raw.githubusercontent.com/PyPSA/technology-data/{version}/config.yaml"


def technology_data_eur_year(version: str, timeout: float = 30) -> int:
    """``eur_year`` (currency year of the costs) of a technology-data release, from its config.yaml."""
    import requests
    r = requests.get(TECHNOLOGY_DATA_CONFIG.format(version=version), timeout=timeout)
    r.raise_for_status()
    year = (yaml.safe_load(r.text) or {}).get("eur_year")
    if year is None:
        raise ValueError(f"no eur_year in the config.yaml of technology-data {version}")
    return int(year)


def resolve_eur_year(cfg: dict, provenance: dict) -> int:
    """Currency year of the PyPSA-Eur prices: ``cfg["eur_year"]`` if set, else that of its technology-data version."""
    if cfg.get("eur_year"):
        return int(cfg["eur_year"])
    version = provenance.get("technology_data_version")
    if not version or not str(version).startswith("v"):
        raise ValueError(f"technology-data version of the PyPSA-Eur run is {version!r}, not a release: "
                         f"set pypsa_eur_link.eur_year (2025 for releases from v0.14.0, 2020 before)")
    try:
        return technology_data_eur_year(version)
    except Exception as err:
        raise RuntimeError(f"cannot read eur_year of technology-data {version} ({err}); "
                           f"set pypsa_eur_link.eur_year") from err


def find_regions(resources_dir: Path, name: str = "") -> Path:
    """The onshore-regions GeoJSON: ``name`` if given, else the only ``regions_onshore*.geojson``."""
    if name:
        path = Path(resources_dir) / name
        if not path.exists():
            raise FileNotFoundError(path)
        return path
    found = sorted(Path(resources_dir).glob("regions_onshore*.geojson"))
    if len(found) != 1:
        raise FileNotFoundError(
            f"Expected one regions_onshore*.geojson in {resources_dir}, found {[f.name for f in found]}. "
            "Set pypsa_eur_link.regions.")
    return found[0]


# ── Node matching ───────────────────────────────────────────────────────────

def match_node(latitude: float, longitude: float, regions_path) -> str:
    """Name of the region (PyPSA-Eur node) that contains the site.

    Point in polygon; a site just outside every region (e.g. on the coast)
    gets the nearest region.
    """
    import geopandas as gpd
    from shapely.geometry import Point

    regions = gpd.read_file(regions_path)
    point = Point(longitude, latitude)                       # GeoJSON order: (lon, lat)
    match = regions[regions.contains(point)]
    if match.empty:
        match = regions.assign(_d=regions.geometry.distance(point)).sort_values("_d").head(1)
    return str(match.iloc[0]["name"])


# ── Reading the network ─────────────────────────────────────────────────────

def bus_at(n, location: str, carrier: str) -> str | None:
    """Name of the bus with this ``location`` and ``carrier``, or None."""
    b = n.buses
    hit = b.index[(b["location"] == location) & (b["carrier"] == carrier)]
    if len(hit) > 1:
        raise ValueError(f"Several {carrier!r} buses at {location!r}: {list(hit)}")
    return hit[0] if len(hit) else None


def capacity_factor(n, location: str, carrier: str) -> pd.Series | None:
    """Capacity factor of ``carrier`` generators at the node.

    Myopic networks hold one generator per build year; their capacity factors
    are the same, so the first one is used.
    """
    g = n.generators
    names = g.index[(g["carrier"] == carrier) & (g["bus"].map(n.buses["location"]) == location)]
    names = [x for x in names if x in n.generators_t.p_max_pu]
    if not names:
        return None
    return n.generators_t.p_max_pu[names[0]].rename(carrier)


def price(n, bus: str | None) -> pd.Series | None:
    """Marginal price of a bus (EUR per unit of the bus carrier), or None."""
    if bus is None or bus not in n.buses_t.marginal_price:
        return None
    return n.buses_t.marginal_price[bus].rename(bus)


def loads_at(n, bus: str | None) -> pd.DataFrame | None:
    """Loads on a bus, one column per load, in MW (static loads repeated)."""
    if bus is None:
        return None
    names = n.loads.index[n.loads["bus"] == bus]
    if not len(names):
        return None
    cols = {}
    for name in names:
        if name in n.loads_t.p_set:
            cols[name] = n.loads_t.p_set[name]
        else:
            cols[name] = pd.Series(float(n.loads.at[name, "p_set"]), index=n.snapshots)
    return pd.DataFrame(cols)


def global_constraint_price(n, name: str) -> float | None:
    """Shadow price of a global constraint as a positive number (e.g. EUR/t CO2), or None."""
    gc = n.global_constraints
    if name not in gc.index:
        return None
    return abs(float(gc.at[name, "mu"]))


def resolution_hours(n) -> float:
    """Snapshot step of the network in hours."""
    return (n.snapshots[1] - n.snapshots[0]) / pd.Timedelta(hours=1)


# ── Extraction ──────────────────────────────────────────────────────────────

def extract(n, node: str, cfg: dict) -> tuple[dict[str, pd.DataFrame], dict]:
    """Time series (``{file name: frame}``) and scalars for one network at ``node``."""
    buses = cfg["buses"]
    series = {}

    def put(filename, s, column):
        if s is not None:
            series[filename] = s.to_frame(column) if isinstance(s, pd.Series) else s

    put("CF_wind.csv", capacity_factor(n, node, cfg["renewables"]["wind"]), "CF wind")
    put("CF_solar.csv", capacity_factor(n, node, cfg["renewables"]["solar"]), "CF solar")
    put("Elspotprices_input.csv", price(n, bus_at(n, node, buses["electricity"])), "SpotPrice")
    put("NG_price_year_input.csv", price(n, bus_at(n, node, buses["gas"])), "NG price EUR/MWh")
    put("H2_price_input.csv", price(n, bus_at(n, node, buses["H2"])), "H2 price EUR/MWh")
    put("CO2_stored_price_input.csv", price(n, bus_at(n, node, buses["co2_stored"])), "CO2 stored price EUR/t")
    put("CO2_sequestered_price_input.csv", price(n, bus_at(n, node, buses["co2_sequestered"])),
        "CO2 sequestered price EUR/t")
    dh_bus = bus_at(n, node, buses["district_heating"])
    put("DH_price_input.csv", price(n, dh_bus), "DH price EUR/MWh")
    put("DH_load_input.csv", loads_at(n, dh_bus), None)
    eu = cfg["eu_location"]
    put("Methanol_price_input.csv", price(n, bus_at(n, eu, cfg["eu_buses"]["methanol"])), "Methanol price EUR/MWh")
    put("Oil_price_input.csv", price(n, bus_at(n, eu, cfg["eu_buses"]["oil"])), "Oil price EUR/MWh")

    missing = [f for f in ("CF_wind.csv", "CF_solar.csv", "Elspotprices_input.csv") if f not in series]
    if missing:
        raise ValueError(f"Node {node!r}: could not extract {missing}; check pypsa_eur_link.buses/renewables")

    scalars = {
        "node": node,
        "co2_price_EUR_per_t": global_constraint_price(n, cfg["co2_constraint"]),
        "weather_year": int(n.snapshots[0].year),
        "resolution_hours": resolution_hours(n),
        "district_heating_bus": dh_bus,
        "not_extracted": sorted(set(_expected_files()) - set(series)),
    }
    return series, scalars


def _expected_files() -> list[str]:
    return ["CF_wind.csv", "CF_solar.csv", "Elspotprices_input.csv", "NG_price_year_input.csv",
            "H2_price_input.csv", "CO2_stored_price_input.csv", "CO2_sequestered_price_input.csv",
            "DH_price_input.csv", "DH_load_input.csv", "Methanol_price_input.csv", "Oil_price_input.csv"]


def _to_utc(df: pd.DataFrame) -> pd.DataFrame:
    idx = pd.DatetimeIndex(df.index)
    df = df.copy()
    df.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    df.index.name = None
    return df


def write_inputs(folder: Path, series: dict, scalars: dict) -> None:
    """Write the extracted frames (UTC index, ``;`` separated) and the scalars JSON."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for filename, df in series.items():
        _to_utc(df).to_csv(folder / filename, sep=";")
    (folder / "pypsa_eur_link.json").write_text(json.dumps(scalars, indent=1))


def extract_project(cfg: dict, latitude: float, longitude: float, discount_rate: float,
                    root: Path = PYPSA_EUR_DIR, data_dir: Path = DATA_DIR) -> dict[int, Path]:
    """Extract every network of ``cfg["project"]``; returns ``{planning year: output folder}``."""
    import pypsa

    project = cfg["project"]
    if not project:
        raise ValueError("pypsa_eur_link.project is empty")
    networks_dir, resources_dir = project_dirs(project, root)
    networks = find_networks(networks_dir, cfg["networks"])
    regions = find_regions(resources_dir, cfg.get("regions", ""))
    node = match_node(latitude, longitude, regions)
    provenance = read_pypsa_eur_config(resources_dir)
    if cfg.get("pypsa_eur_version"):
        provenance["pypsa_eur_version"] = cfg["pypsa_eur_version"]      # config.yaml overrides the file
    provenance["eur_year"] = resolve_eur_year(cfg, provenance)
    print(f"[pypsa_eur_link] {project}: site ({latitude}, {longitude}) is in node {node!r}; "
          f"{len(networks)} network(s): {sorted(networks)}")

    out = {}
    for year, path in networks.items():
        n = pypsa.Network(path)
        series, scalars = extract(n, node, cfg)
        scalars.update(network=str(path), regions=str(regions), planning_year=year, **provenance)
        folder = Path(data_dir) / project / f"Inputs_{year}"
        write_inputs(folder, series, scalars)
        print(f"[pypsa_eur_link]   {year}: {len(series)} files -> {folder}"
              + (f" (not found: {scalars['not_extracted']})" if scalars["not_extracted"] else ""))
        out[year] = folder

    write_scenarios(Path(data_dir) / project, sorted(out), cfg, discount_rate)
    return out


def horizon_weights(horizons: list[int], horizon_length: int, discount_rate: float) -> dict[int, float]:
    """Discount weights of planning horizons for a plant built in the first one.

    Horizon h stands for ``horizon_length`` years from its planning year. With
    discount factors DF_t = (1+r)^-t, t counted from the first horizon, its
    weight is the sum of DF_t over its years divided by the sum over all years.
    The weights sum to one; the objective is then the NPV divided by the
    annuity factor (equivalent annual value). See the theory note.
    """
    if not horizons:
        return {}
    start = min(horizons)
    r = float(discount_rate)
    block = {h: sum((1 + r) ** -(t - start) for t in range(h, h + horizon_length)) for h in horizons}
    total = sum(block.values())
    return {h: block[h] / total for h in sorted(horizons)}


def write_scenarios(project_dir: Path, years: list[int], cfg: dict, discount_rate: float) -> dict[int, float]:
    """``scenarios.yaml``: the planning horizons used as scenarios and their weights.

    ``pypsa_eur_link.horizons`` selects the planning years (those not extracted
    are dropped with a warning). ``weights: discount`` computes discount weights
    from ``discount_rate`` and ``horizon_length``; a dict ``{year: weight}``
    sets them by hand.
    """
    wanted = [int(h) for h in (cfg.get("horizons") or years)]
    missing = [h for h in wanted if h not in years]
    if missing:
        print(f"[pypsa_eur_link] WARNING: horizons {missing} have no extracted network; left out")
    horizons = [h for h in wanted if h in years]
    length = int(cfg.get("horizon_length", 5))
    spec = cfg.get("weights", "discount")
    if spec == "discount":
        weights = horizon_weights(horizons, length, discount_rate)
        method = f"discount weights at {discount_rate:g} over {length}-year horizons"
    elif isinstance(spec, dict):
        weights = {h: float(spec[h]) for h in horizons if h in spec}
        method = "set in pypsa_eur_link.weights"
        if abs(sum(weights.values()) - 1) > 1e-6:
            print(f"[pypsa_eur_link] WARNING: weights sum to {sum(weights.values()):.4f}, not 1")
    else:
        raise ValueError(f"pypsa_eur_link.weights must be 'discount' or a dict, got {spec!r}")
    content = {
        "build_year": horizons[0] if horizons else None,
        "horizon_length": length,
        "discount_rate": float(discount_rate),
        "method": method,
        "weights_spec": "discount" if spec == "discount" else "manual",   # discount: recomputed from the run's discount_rate
        "weights": {h: round(w, 6) for h, w in weights.items()},
        "extracted_years": years,
    }
    Path(project_dir).mkdir(parents=True, exist_ok=True)
    (Path(project_dir) / "scenarios.yaml").write_text(yaml.safe_dump(content, sort_keys=False))
    return weights


# ── Using extracted data in a GreenBubble run ───────────────────────────────

LINK_FILE = "pypsa_eur_link.json"


def is_softlink_folder(folder) -> bool:
    """True if ``folder`` (an ``Inputs_{year}`` folder) holds data extracted from PyPSA-Eur."""
    return (Path(folder) / LINK_FILE).exists()


def link_scalars(folder) -> dict:
    """Scalars and provenance written with the extracted data (``pypsa_eur_link.json``)."""
    return json.loads((Path(folder) / LINK_FILE).read_text())


def scenario_weights(project: str, discount_rate: float | None = None,
                     data_dir: Path = DATA_DIR) -> dict[str, float]:
    """``{planning year: weight}`` of ``data/{project}/scenarios.yaml``, keys as strings.

    Used for ``stochastic.scenarios: pypsa_eur_link``. Discount weights are
    recomputed from ``discount_rate`` (the run's ``discount_rate``, the rate of
    the capital-cost annuities), so they follow it; weights set by hand are
    returned as stored.
    """
    path = Path(data_dir) / project / "scenarios.yaml"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run 'snakemake extract_pypsa_eur' first")
    content = yaml.safe_load(path.read_text()) or {}
    weights = content.get("weights") or {}
    spec = content.get("weights_spec") or ("discount" if str(content.get("method", "")).startswith("discount") else "manual")
    if spec == "discount" and discount_rate is not None:
        weights = horizon_weights([int(y) for y in weights], int(content.get("horizon_length", 5)), discount_rate)
    return {str(int(y)): float(w) for y, w in weights.items()}


PYPSA_EUR = "pypsa_eur"


def check_activation(cfg: dict, prefix: str, folder) -> bool:
    """True if this run uses PyPSA-Eur soft-linked data; errors on inconsistent settings.

    The soft-link is active only with ``pypsa_eur_link.enabled: true``, and then
    ``run.prefix`` must be the project and its data must have been extracted.
    A soft-link data folder with ``enabled: false`` is an error, so historical
    settings are never mixed with soft-linked data by accident.
    """
    has_data = is_softlink_folder(folder)
    if cfg.get("enabled", False):
        project = str(cfg.get("project") or "")
        if str(prefix or "") != project:
            raise ValueError(f"pypsa_eur_link.enabled is true but run.prefix ({prefix!r}) is not "
                             f"pypsa_eur_link.project ({project!r})")
        if not has_data:
            raise FileNotFoundError(f"{folder} has no extracted PyPSA-Eur data: run 'snakemake extract_pypsa_eur'")
        return True
    if has_data:
        raise ValueError(f"{folder} holds PyPSA-Eur soft-link data but pypsa_eur_link.enabled is false; "
                         "set it to true (or choose another run.prefix)")
    return False


def _choice(name, value, options, allow_number=True, allow_null=True):
    """Validate one override: one of ``options``, a number, or null (keep the main entry)."""
    if value is None:
        if allow_null:
            return None
        raise ValueError(f"pypsa_eur_link.overrides.{name} cannot be null")
    if isinstance(value, str):
        if value in options:
            return value
        raise ValueError(f"pypsa_eur_link.overrides.{name}: {value!r} is not one of {options}"
                         + (" or a number" if allow_number else ""))
    if allow_number and isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    raise ValueError(f"pypsa_eur_link.overrides.{name}: invalid value {value!r}")


def resolve_overrides(overrides: dict, scalars: dict, main: dict) -> dict:
    """Settings of a soft-linked run from ``pypsa_eur_link.overrides``.

    Prices take the value from the extracted data (``pypsa_eur``) or keep the
    main config entry (null). The CO2 cost is the system price (``system``),
    a number, or the main entry (null; ``main``: ``CO2_cost``,
    ``CO2_cost_ref_year``). The natural gas price is always the extracted
    series: GreenBubble buys gas at it and sells bio- and e-CH4 at it (plus
    the premiums), with no avoided-CO2 value: the biomethane plant is part of
    the PyPSA-Eur solution, not a displacement of it. Returns:

    - ``CO2_cost``, ``CO2_cost_ref_year``: numbers;
    - ``tariffs``, ``co2_tax_vent``: booleans;
    - ``price_H2``, ``price_meoh``: ``"pypsa_eur"`` or None (main);
    - ``DH_price``: ``"pypsa_eur"`` (DH bus price series) or None (n_options DH price);
    - ``DH_demand``: ``"pypsa_eur"`` or None (the weather-based profile).
    """
    o = dict(overrides or {})
    targets = dict(o.get("targets") or {})
    dh = dict(o.get("DH") or {})

    co2 = _choice("CO2_cost", o.get("CO2_cost", "system"), ("system",))
    co2 = float(scalars.get("co2_price_EUR_per_t") or 0.0) if co2 == "system" else (
        float(main.get("CO2_cost", 0.0)) if co2 is None else co2)
    ref = _choice("CO2_cost_ref_year", o.get("CO2_cost_ref_year", 0), ())
    ref = float(main.get("CO2_cost_ref_year", 0.0)) if ref is None else ref

    tariffs = o.get("tariffs", False)
    if tariffs is not None and not isinstance(tariffs, bool):
        raise ValueError(f"pypsa_eur_link.overrides.tariffs must be true, false or null, got {tariffs!r}")
    vent = o.get("co2_tax_vent", True)
    if not isinstance(vent, bool):
        raise ValueError(f"pypsa_eur_link.overrides.co2_tax_vent must be true or false, got {vent!r}")

    if "price_CH4" in targets:
        raise ValueError("pypsa_eur_link.overrides.targets.price_CH4 is no longer an option: CH4 is always "
                         "sold at the extracted gas price plus the premiums")
    if "NG_price" in o:
        raise ValueError("pypsa_eur_link.overrides.NG_price is no longer an option: the natural gas price "
                         "is always the extracted PyPSA-Eur series")
    price = lambda name, default, options=(PYPSA_EUR,), null=True: _choice(
        name, default, options, allow_number=False, allow_null=null)
    return {
        "CO2_cost": co2,
        "CO2_cost_ref_year": ref,
        "tariffs": True if tariffs is None else tariffs,
        "co2_tax_vent": vent,
        "price_H2": price("targets.price_H2", targets.get("price_H2", PYPSA_EUR)),
        "price_meoh": price("targets.price_meoh", targets.get("price_meoh", PYPSA_EUR)),
        "DH_price": price("DH.price", dh.get("price", PYPSA_EUR)),
        "DH_demand": price("DH.demand", dh.get("demand", PYPSA_EUR)),
    }
