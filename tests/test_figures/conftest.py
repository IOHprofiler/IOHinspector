import matplotlib as mpl
import pytest


@pytest.fixture(autouse=True)
def plots_leave_rcparams_alone():
    """No plot changes matplotlib's global settings (issue #12)."""
    before = {k: v for k, v in mpl.rcParams.items() if k != "backend"}
    yield
    after = {k: v for k, v in mpl.rcParams.items() if k != "backend"}
    changed = sorted(k for k in before if before[k] != after[k])
    assert not changed, f"the plot changed rcParams: {changed}"
