"""Each plant sells exactly one product; overlapping names resolve to the right one."""
import pytest

from scripts.prepare_network import plant_product


@pytest.mark.parametrize("plant, product", [
    ("biogas", "bioCH4"),
    ("biogas upgrading", "bioCH4"),
    ("biomethanation", "eCH4"),
    ("biomethanation CO2", "eCH4"),
    ("methanation biogas", "eCH4"),          # contains "biogas", but makes e-methane
    ("methanation CO2", "eCH4"),
    ("AEC", "H2"), ("PEMEC", "H2"), ("SOEC", "H2"),
    ("methanolisation", "Methanol"),
    ("methanol distillation", "Methanol"),
    ("methanol from biogas", "Methanol"),    # contains "biogas", but makes methanol
])
def test_plant_product(plant, product):
    assert plant_product(plant) == product


def test_unknown_plant_raises():
    with pytest.raises(ValueError):
        plant_product("heat pump")
