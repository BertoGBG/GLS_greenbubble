"""Extraction of GreenBubble inputs from a (toy) PyPSA-Eur network."""
import json
import logging

import pandas as pd
import pypsa
import pytest
import yaml

from scripts.pypsa_eur_link import (bus_at, capacity_factor, extract, find_networks, global_constraint_price,
                                    loads_at, planning_year, write_inputs, write_scenarios)

logging.disable(logging.WARNING)

CFG = {
    "buses": {"electricity": "AC", "gas": "gas", "H2": "H2", "co2_stored": "co2 stored",
              "co2_sequestered": "co2 sequestered", "district_heating": "urban central heat"},
    "eu_location": "EU", "eu_buses": {"methanol": "methanol", "oil": "oil"},
    "renewables": {"wind": "onwind", "solar": "solar"},
    "co2_constraint": "CO2Limit-upper", "pypsa_eur_version": "vX",
}
NODE = "DK0 0AC"


def _toy():
    """A solved-looking network: buses with location/carrier, two wind vintages, DH loads."""
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2013-01-01", periods=3, freq="4h"))
    buses = {NODE: "AC", f"{NODE} gas": "gas", f"{NODE} H2": "H2", f"{NODE} co2 stored": "co2 stored",
             f"{NODE} urban central heat": "urban central heat", "EU methanol": "methanol", "EU oil": "oil"}
    for name, carrier in buses.items():
        n.add("Bus", name, carrier=carrier, location="EU" if name.startswith("EU") else NODE)
    n.add("Bus", "SE1 0AC", carrier="AC", location="SE1 0AC")
    cf = [0.1, 0.5, 0.9]
    for year in (2020, 2030):
        n.add("Generator", f"{NODE} onwind-{year}", bus=NODE, carrier="onwind", p_max_pu=cf, build_year=year)
    n.add("Generator", f"{NODE} solar-2030", bus=NODE, carrier="solar", p_max_pu=[0.0, 0.6, 0.2])
    n.add("Load", f"{NODE} urban central heat", bus=f"{NODE} urban central heat", p_set=[30.0, 20.0, 10.0])
    n.add("Load", f"{NODE} low-temperature heat for industry", bus=f"{NODE} urban central heat", p_set=5.0)
    n.buses_t.marginal_price = pd.DataFrame(
        {b: [float(i), float(i) + 1, float(i) + 2] for i, b in enumerate(n.buses.index)}, index=n.snapshots)
    n.add("GlobalConstraint", "CO2Limit-upper", sense="<=", constant=0)
    n.global_constraints.loc["CO2Limit-upper", "mu"] = -86.3
    return n


def test_planning_year_from_file_name():
    assert planning_year("solved_2035.nc") == 2035
    assert planning_year("base_s_90_elec_lvopt__Co2L0-4H_2040.nc") == 2040
    with pytest.raises(ValueError):
        planning_year("solved.nc")


def test_find_networks_rejects_duplicate_years(tmp_path):
    for f in ("solved_2030.nc", "solved_2035.nc"):
        (tmp_path / f).touch()
    assert sorted(find_networks(tmp_path, "solved_*.nc")) == [2030, 2035]
    (tmp_path / "solved_2030_b.nc").touch()
    with pytest.raises(ValueError):
        find_networks(tmp_path, "solved_*.nc")


def test_buses_are_found_by_location_and_carrier():
    n = _toy()
    assert bus_at(n, NODE, "AC") == NODE
    assert bus_at(n, "EU", "methanol") == "EU methanol"
    assert bus_at(n, NODE, "co2 sequestered") is None


def test_capacity_factor_uses_one_vintage():
    n = _toy()
    assert capacity_factor(n, NODE, "onwind").tolist() == [0.1, 0.5, 0.9]
    assert capacity_factor(n, "SE1 0AC", "onwind") is None


def test_dh_loads_keep_static_and_time_varying_loads():
    df = loads_at(_toy(), f"{NODE} urban central heat")
    assert df[f"{NODE} urban central heat"].tolist() == [30.0, 20.0, 10.0]
    assert df[f"{NODE} low-temperature heat for industry"].tolist() == [5.0, 5.0, 5.0]


def test_co2_price_is_positive():
    assert global_constraint_price(_toy(), "CO2Limit-upper") == pytest.approx(86.3)
    assert global_constraint_price(_toy(), "missing") is None


def test_extract_and_write(tmp_path):
    series, scalars = extract(_toy(), NODE, CFG)
    assert "CO2_sequestered_price_input.csv" not in series           # bus absent at the node
    assert scalars["not_extracted"] == ["CO2_sequestered_price_input.csv"]
    assert scalars["weather_year"] == 2013 and scalars["resolution_hours"] == 4.0
    write_inputs(tmp_path, series, scalars)
    el = pd.read_csv(tmp_path / "Elspotprices_input.csv", sep=";", index_col=0)
    assert list(el.columns) == ["SpotPrice"]
    assert el.index[0] == "2013-01-01 00:00:00+00:00"                   # UTC, like every input file
    assert json.loads((tmp_path / "pypsa_eur_link.json").read_text())["node"] == NODE


def test_extract_fails_without_core_series():
    cfg = dict(CFG, renewables={"wind": "nowind", "solar": "solar"})
    with pytest.raises(ValueError, match="CF_wind"):
        extract(_toy(), NODE, cfg)


def test_scenarios_file_keeps_given_probabilities(tmp_path):
    write_scenarios(tmp_path, [2025, 2030], {2030: 0.3, 2035: 0.25})
    content = yaml.safe_load((tmp_path / "scenarios.yaml").read_text())
    assert content["probabilities"] == {2025: None, 2030: 0.3}
