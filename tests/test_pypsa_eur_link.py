"""Extraction of GreenBubble inputs from a (toy) PyPSA-Eur network."""
import json
import logging

import pandas as pd
import pypsa
import pytest
import yaml

from scripts.pypsa_eur_link import (bus_at, capacity_factor, extract, find_networks, global_constraint_price,
                                    horizon_weights, loads_at, planning_year, read_pypsa_eur_config,
                                    write_inputs, write_scenarios)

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


HORIZONS = [2030, 2035, 2040, 2045, 2050]


def test_horizon_weights_at_7_percent():
    w = horizon_weights(HORIZONS, 5, 0.07)
    assert sum(w.values()) == pytest.approx(1.0)
    assert [round(w[h], 3) for h in HORIZONS] == [0.352, 0.251, 0.179, 0.128, 0.091]


def test_horizon_weights_without_discounting_are_equal():
    assert all(v == pytest.approx(0.2) for v in horizon_weights(HORIZONS, 5, 0.0).values())


def test_scenarios_file_with_discount_weights(tmp_path):
    cfg = {"horizons": HORIZONS, "horizon_length": 5, "weights": "discount"}
    w = write_scenarios(tmp_path, [2025] + HORIZONS, cfg, 0.07)       # 2025 extracted but not a horizon
    content = yaml.safe_load((tmp_path / "scenarios.yaml").read_text())
    assert content["build_year"] == 2030 and list(content["weights"]) == HORIZONS
    assert content["weights"][2030] == pytest.approx(w[2030], abs=1e-6)


def test_scenarios_file_with_weights_by_hand_and_missing_year(tmp_path):
    cfg = {"horizons": [2030, 2035, 2060], "weights": {2030: 0.6, 2035: 0.4}}
    w = write_scenarios(tmp_path, HORIZONS, cfg, 0.07)
    assert w == {2030: 0.6, 2035: 0.4}                                  # 2060 not extracted: left out


def test_provenance_from_pypsa_eur_config(tmp_path):
    (tmp_path / "config_full_x.yaml").write_text(yaml.safe_dump({
        "version": "v2026.11.1", "foresight": "myopic", "planning_horizons": [2030, 2035],
        "costs": {"fill_values": {"discount rate": 0.07}},
        "data": {"costs": {"source": "archive", "version": "v0.16.0"}}}))
    prov = read_pypsa_eur_config(tmp_path)
    assert prov["pypsa_eur_version"] == "v2026.11.1"
    assert prov["technology_data_version"] == "v0.16.0"
    assert prov["annuity_discount_rate"] == 0.07
    assert read_pypsa_eur_config(tmp_path / "nothing") == {"config_file": None}


# ── using the extracted data in a run ──────────────────────────────────────
from scripts.pypsa_eur_link import check_activation, is_softlink_folder, resolve_overrides, scenario_weights

SCALARS = {"co2_price_EUR_per_t": 395.6}
MAIN = {"CO2_cost": 100.0, "CO2_cost_ref_year": 80.0}


def test_overrides_defaults():
    s = resolve_overrides({}, SCALARS, MAIN)
    assert s == {"CO2_cost": 395.6, "CO2_cost_ref_year": 0.0, "tariffs": False, "co2_tax_vent": True,
                 "price_H2": "pypsa_eur", "price_meoh": "pypsa_eur",
                 "DH_price": "pypsa_eur", "DH_demand": "pypsa_eur"}


def test_overrides_null_keeps_main_entries():
    s = resolve_overrides({"CO2_cost": 150, "CO2_cost_ref_year": None, "tariffs": None,
                           "targets": {"price_H2": None, "price_meoh": None},
                           "DH": {"price": None, "demand": None}}, SCALARS, MAIN)
    assert s["CO2_cost"] == 150.0 and s["CO2_cost_ref_year"] == 80.0       # number / null -> main entry
    assert s["tariffs"] is True                                            # null -> keep tariffs
    assert s["price_H2"] is None and s["price_meoh"] is None 
    assert s["DH_price"] is None and s["DH_demand"] is None


def test_overrides_co2_zero_and_null():
    assert resolve_overrides({"CO2_cost": 0}, SCALARS, MAIN)["CO2_cost"] == 0.0
    assert resolve_overrides({"CO2_cost": None}, SCALARS, MAIN)["CO2_cost"] == 100.0


@pytest.mark.parametrize("bad", [
    {"CO2_cost": "systm"}, {"tariffs": "no"}, {"co2_tax_vent": None}, {"NG_price": "pypsa_eur"},
    {"targets": {"price_CH4": "NG_based"}}, {"targets": {"price_CH4": "pypsa_eur"}}, {"DH": {"demand": 30}},
    {"targets": {"price_H2": 100}}, {"DH": {"price": 50}}, {"targets": {"price_meoh": True}},
])
def test_overrides_reject_invalid_values(bad):
    with pytest.raises(ValueError):
        resolve_overrides(bad, SCALARS, MAIN)


def test_activation(tmp_path):
    folder = tmp_path / "proj" / "Inputs_2030"
    assert check_activation({"enabled": False}, "DK1_historical", folder) is False      # historical run
    with pytest.raises(FileNotFoundError):                                               # not extracted
        check_activation({"enabled": True, "project": "proj"}, "proj", folder)
    write_inputs(folder, {}, {"node": NODE})
    assert check_activation({"enabled": True, "project": "proj"}, "proj", folder) is True
    with pytest.raises(ValueError, match="run.prefix"):                                  # wrong prefix
        check_activation({"enabled": True, "project": "proj"}, "other", folder)
    with pytest.raises(ValueError, match="enabled is false"):                            # data but disabled
        check_activation({"enabled": False}, "proj", folder)


def test_scenario_weights_and_softlink_folder(tmp_path):
    write_scenarios(tmp_path / "proj", HORIZONS, {"horizons": HORIZONS, "weights": "discount"}, 0.07)
    w = scenario_weights("proj", data_dir=tmp_path)
    assert list(w) == [str(h) for h in HORIZONS] and sum(w.values()) == pytest.approx(1.0)
    folder = tmp_path / "proj" / "Inputs_2030"
    assert not is_softlink_folder(folder)
    write_inputs(folder, {}, {"node": NODE})
    assert is_softlink_folder(folder)
    with pytest.raises(FileNotFoundError):
        scenario_weights("missing", data_dir=tmp_path)


# ── currency year ───────────────────────────────────────────────────────────
from scripts.pypsa_eur_link import resolve_eur_year


def test_eur_year_override_and_missing_version():
    assert resolve_eur_year({"eur_year": 2020}, {"technology_data_version": "v0.16.0"}) == 2020
    with pytest.raises(ValueError, match="set pypsa_eur_link.eur_year"):
        resolve_eur_year({"eur_year": ""}, {"technology_data_version": None})
    with pytest.raises(ValueError, match="not a release"):
        resolve_eur_year({}, {"technology_data_version": "latest"})


def test_eur_year_from_technology_data_release(monkeypatch):
    import scripts.pypsa_eur_link as pel
    monkeypatch.setattr(pel, "technology_data_eur_year", lambda v: {"v0.16.0": 2025}[v])
    assert resolve_eur_year({}, {"technology_data_version": "v0.16.0"}) == 2025


@pytest.mark.parametrize("scalars, match", [({}, "rerun extract_pypsa_eur"), ({"eur_year": 2020}, "2020 EUR")])
def test_softlink_currency_must_match(monkeypatch, scalars, match):
    import scripts.preprocessing as pp
    monkeypatch.setattr(pp, "cost_currency_year", lambda: 2025)
    with pytest.raises(ValueError, match=match):
        pp.check_softlink_currency(scalars, "data/x/Inputs_2030")
    pp.check_softlink_currency({"eur_year": 2025}, "data/x/Inputs_2030")   # same year passes


def test_discount_weights_follow_run_discount_rate(tmp_path):
    from scripts.pypsa_eur_link import horizon_weights, scenario_weights, write_scenarios
    write_scenarios(tmp_path / "proj", [2030, 2035, 2040], {"horizons": [2030, 2035, 2040]}, 0.07)
    w7 = scenario_weights("proj", None, tmp_path)               # as stored
    w2 = scenario_weights("proj", 0.02, tmp_path)               # recomputed
    assert w7["2030"] == pytest.approx(horizon_weights([2030, 2035, 2040], 5, 0.07)[2030], abs=1e-6)
    assert w2 == pytest.approx({str(k): v for k, v in horizon_weights([2030, 2035, 2040], 5, 0.02).items()})
    write_scenarios(tmp_path / "man", [2030, 2035], {"horizons": [2030, 2035], "weights": {2030: 0.6, 2035: 0.4}}, 0.07)
    assert scenario_weights("man", 0.02, tmp_path) == {"2030": 0.6, "2035": 0.4}   # manual weights kept
