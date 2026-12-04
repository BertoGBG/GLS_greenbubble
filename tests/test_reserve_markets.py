import pandas as pd

from scripts.reserve_markets import (
    AFRR_CAP_COLS,
    IMBALANCE_COLS,
    MFRR_ACTIVATION_COLS,
    MFRR_CAP_COLS,
    load_reserve_inputs,
    preprocess_reserves,
    _quarter_hour_index,
)


def test_load_reserve_inputs_corrects_26_april_2026_mfrr_values(tmp_path):
    hours = pd.date_range("2026-04-25 22:00", "2026-04-26 07:00", freq="h")
    reserve_folder = tmp_path / "reserve_markets"
    reserve_folder.mkdir()
    columns = [
        "mFRRSAUpReqMW",
        "mFRRSADownReqMW",
        "TotalmFRRUpMW",
        "TotalmFRRDownMW",
    ]
    activation = pd.DataFrame(
        100.0,
        index=pd.date_range(
            hours[0], hours[-1] + pd.Timedelta(minutes=45), freq="15min"
        ),
        columns=columns,
    )
    activation.to_csv(reserve_folder / "reserves_mFRR_activation.csv", sep=";")

    pd.DataFrame(0.0, index=hours, columns=IMBALANCE_COLS).to_csv(
        reserve_folder / "reserves_aFRR_activation.csv", sep=";"
    )
    for filename in (
        "reserves_aFRR_capacity.csv",
        "reserves_mFRR_capacity.csv",
        "reserves_FCR_DK1.csv",
    ):
        pd.DataFrame({"value": 1.0}, index=hours).to_csv(
            reserve_folder / filename, sep=";"
        )

    reserves = load_reserve_inputs(tmp_path, hours)
    result = reserves["mFRR_energy_activation"]

    assert result.loc[hours[0], columns].eq(25.0).all()
    assert result.loc[hours[1:8], columns].eq(0.0).all().all()
    assert result.loc[hours[8], columns].eq(50.0).all()
    assert result.loc[hours[9], columns].eq(100.0).all()
    assert set(reserves) == {
        "aFRR_capacity_reserves",
        "aFRR_energy_activation",
        "mFRR_capacity_reserves",
        "mFRR_energy_activation",
        "FCR_capacity_reserves",
        "FCR_activation_15min",
    }


def test_load_reserve_inputs_sums_subhourly_afrr_and_fills_missing_hours(tmp_path):
    hours = pd.date_range("2025-01-01", periods=2, freq="h")
    reserve_folder = tmp_path / "reserve_markets"
    reserve_folder.mkdir()
    activation = pd.DataFrame(
        0.0, index=pd.date_range(hours[0], periods=4, freq="15min"), columns=IMBALANCE_COLS
    )
    activation["aFRRUpMW"] = [10.0, 0.0, 30.0, 0.0]
    activation["aFRRDownMW"] = [4.0, 4.0, 0.0, 0.0]
    activation.to_csv(reserve_folder / "reserves_aFRR_activation.csv", sep=";")
    for filename in (
        "reserves_aFRR_capacity.csv",
        "reserves_mFRR_capacity.csv",
        "reserves_FCR_DK1.csv",
    ):
        pd.DataFrame({"value": 1.0}, index=hours).to_csv(
            reserve_folder / filename, sep=";"
        )

    result = load_reserve_inputs(tmp_path, hours)["aFRR_energy_activation"]

    assert result.loc[hours[0], "aFRRUpMW"] == 40.0
    assert result.loc[hours[0], "aFRRDownMW"] == 8.0
    assert result.loc[hours[1], ["aFRRUpMW", "aFRRDownMW"]].eq(0.0).all()


def test_preprocess_afrr_activation_zero_fills_missing_2025_quarters(tmp_path):
    hours = pd.date_range("2025-01-01", periods=2, freq="h")
    quarter_hours = _quarter_hour_index(hours)
    reserve_folder = tmp_path / "reserve_markets"
    reserve_folder.mkdir()
    capacity = pd.DataFrame(0.0, index=hours, columns=AFRR_CAP_COLS)
    capacity.loc[hours[0], "UpProcuredMW"] = 1.0
    capacity.to_csv(reserve_folder / "reserves_aFRR_capacity.csv", sep=";")
    pd.DataFrame(0.0, index=hours[:1], columns=MFRR_CAP_COLS).to_csv(
        reserve_folder / "reserves_mFRR_capacity.csv", sep=";"
    )
    pd.DataFrame({"value": 0.0}, index=hours).to_csv(
        reserve_folder / "reserves_FCR_DK1.csv", sep=";"
    )
    pd.DataFrame(0.0, index=quarter_hours, columns=MFRR_ACTIVATION_COLS).to_csv(
        reserve_folder / "reserves_mFRR_activation.csv", sep=";"
    )

    raw = pd.DataFrame(0.0, index=range(2), columns=IMBALANCE_COLS)
    raw["TimeUTC"] = ["2025-01-01T00:00:00", "2025-01-01T00:30:00"]
    raw["PriceArea"] = "DK1"
    raw["aFRRUpMW"] = [10.0, 30.0]
    fetch_calls = []

    def fetch(**kwargs):
        fetch_calls.append(kwargs["dataset_name"])
        return raw

    preprocess_reserves(
        2025,
        tmp_path,
        hours,
        "2025-01-01 00:00",
        "2025-01-01 02:00",
        fetch,
    )

    result = pd.read_csv(
        reserve_folder / "reserves_aFRR_activation.csv",
        sep=";",
        index_col=0,
        parse_dates=True,
    )
    assert fetch_calls == ["ImbalancePrice"]
    assert result.index.equals(quarter_hours)
    assert result.loc["2025-01-01 00:00", "aFRRUpMW"] == 10.0
    assert result.loc["2025-01-01 00:15", "aFRRUpMW"] == 0.0
    assert result.loc["2025-01-01 00:30", "aFRRUpMW"] == 30.0
    assert result.loc["2025-01-01 00:45", "aFRRUpMW"] == 0.0


def test_legacy_afrr_csv_splits_hourly_values_and_loader_sums_quarters(tmp_path):
    hours = pd.date_range("2024-01-01", periods=2, freq="h")
    quarter_hours = _quarter_hour_index(hours)
    reserve_folder = tmp_path / "reserve_markets"
    reserve_folder.mkdir()
    capacity = pd.DataFrame(0.0, index=hours, columns=AFRR_CAP_COLS)
    capacity.loc[hours[0], "UpProcuredMW"] = 1.0
    capacity.to_csv(reserve_folder / "reserves_aFRR_capacity.csv", sep=";")
    pd.DataFrame(0.0, index=hours[:1], columns=MFRR_CAP_COLS).to_csv(
        reserve_folder / "reserves_mFRR_capacity.csv", sep=";"
    )
    pd.DataFrame({"value": 0.0}, index=hours).to_csv(
        reserve_folder / "reserves_FCR_DK1.csv", sep=";"
    )
    pd.DataFrame(0.0, index=quarter_hours, columns=MFRR_ACTIVATION_COLS).to_csv(
        reserve_folder / "reserves_mFRR_activation.csv", sep=";"
    )

    raw = pd.DataFrame(
        {
            "HourUTC": hours,
            "PriceArea": ["DK1", "DK1"],
            "aFRR_DownActivated": [4.0, 8.0],
            "aFRR_UpActivated": [12.0, 16.0],
        }
    )

    def fetch(**kwargs):
        assert kwargs["dataset_name"] == "AfrrActivatedAutomatic"
        return raw

    preprocess_reserves(
        2024, tmp_path, hours, "2024-01-01 00:00", "2024-01-01 02:00", fetch
    )
    quarter_data = pd.read_csv(
        reserve_folder / "reserves_aFRR_activation.csv",
        sep=";",
        index_col=0,
        parse_dates=True,
    )
    loaded = load_reserve_inputs(tmp_path, hours)["aFRR_energy_activation"]
    expected = quarter_data.resample("h").mean().reindex(hours)
    for col in ("aFRRUpMW", "aFRRDownMW"):
        expected[col] = quarter_data[col].resample("h").sum().reindex(hours)

    assert quarter_data.index.equals(quarter_hours)
    assert quarter_data.loc[hours[0] : hours[0] + pd.Timedelta(minutes=45), "aFRRUpMW"].eq(3.0).all()
    pd.testing.assert_frame_equal(
        loaded[["aFRRUpMW", "aFRRDownMW"]],
        expected[["aFRRUpMW", "aFRRDownMW"]],
    )
