"""Time resolution of network data: native-resolution inputs and ramp limits."""
import pandas as pd
import pypsa
import pytest

from scripts.helpers import scale_ramp_limits, set_snapshot_weightings
from scripts.preprocessing import to_resolution


def _network(freq):
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2023-01-01", "2023-01-03", freq=freq, inclusive="left"))
    set_snapshot_weightings(n)
    n.add("Bus", "a")
    n.add("Bus", "b")
    n.add("Link", "slow", bus0="a", bus1="b", p_nom=10, ramp_limit_up=12.5, ramp_limit_down=10)
    n.add("Link", "fast", bus0="a", bus1="b", p_nom=10, ramp_limit_up=5)
    n.add("Link", "free", bus0="a", bus1="b", p_nom=10)
    scale_ramp_limits(n)
    return n

# test for all below
@pytest.mark.parametrize("freq, up, down", [
    ("15min", 0.02, 0.025),
    ("h", 0.08, 0.1),
    ("8h", 0.64, 0.8),
])
def test_ramp_times_become_limits_per_snapshot(freq, up, down):
    n = _network(freq)
    assert n.links.at["slow", "ramp_limit_up"] == pytest.approx(up)
    assert n.links.at["slow", "ramp_limit_down"] == pytest.approx(down)
 
 
def test_ramp_limits_that_cannot_bind_are_dropped():
    """A 5 h ramp time is shorter than an 8 h step: no constraint, and unset stays unset."""
    n = _network("8h")
    assert pd.isna(n.links.at["fast", "ramp_limit_up"])
    assert pd.isna(n.links.at["free", "ramp_limit_up"])
 
 
def test_ramp_limits_cannot_be_scaled_twice():
    n = _network("h")
    with pytest.raises(RuntimeError):
        scale_ramp_limits(n)
