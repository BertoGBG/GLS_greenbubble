"""Market prices are converted to the currency year of the technology-data costs."""
import pandas as pd
import pytest

from scripts.preprocessing import cost_currency_year, inflation_factor, price_currency_factor


@pytest.fixture
def rates(tmp_path):
    f = tmp_path / "hicp.csv"
    f.write_text("# test series\nyear;inflation_rate\n2022;0.092\n2023;0.064\n2024;0.026\n2025;0.025\n")
    return f


def test_same_year_is_one(rates):
    assert inflation_factor(2025, 2025, rates) == 1.0


def test_forward_and_backward(rates):
    assert inflation_factor(2023, 2025, rates) == pytest.approx(1.026 * 1.025)
    assert inflation_factor(2025, 2023, rates) == pytest.approx(1 / (1.026 * 1.025))


def test_missing_year_raises(rates):
    with pytest.raises(ValueError, match="No HICP inflation rate"):
        inflation_factor(2019, 2025, rates)


def test_committed_series_covers_historical_years():
    assert inflation_factor(2021, 2025) == pytest.approx(1.092 * 1.064 * 1.026 * 1.025, rel=1e-3)


def test_cost_currency_year_reports_other_rows(tmp_path, capsys):
    f = tmp_path / "costs.csv"
    pd.DataFrame({"technology": ["a", "b", "c", "d"], "parameter": ["investment", "VOM", "FOM", "fuel"],
                  "value": [1, 2, 3, 4], "unit": ["EUR/kW", "EUR/MWh", "%/year", "EUR/MWh"],
                  "currency_year": [2025, 2025, 2020, 2019]}).to_csv(f, index=False)
    assert cost_currency_year(f) == 2025
    out = capsys.readouterr().out
    assert "d / fuel (2019)" in out and "c / FOM" not in out


def test_price_year_from_folder(monkeypatch, tmp_path, rates):
    import scripts.preprocessing as pp
    monkeypatch.setattr(pp, "cost_currency_year", lambda: 2025)
    monkeypatch.setattr(pp.p, "hicp_inflation_file", str(rates))
    assert price_currency_factor("data/Inputs_2024/Elspotprices_input.csv") == pytest.approx(1.025)
    with pytest.raises(ValueError, match="Inputs_"):
        price_currency_factor("data/somewhere/Elspotprices_input.csv")
