import shutil
from pathlib import Path

import pytest
from openeap.hec import kept_runs

EX = Path(__file__).parents[1] / "examples" / "lake_needwood"


@pytest.fixture
def example(tmp_path):
    """Copy of the worked example with no sign-offs and fresh synthetic results."""
    dst = tmp_path / "lake_needwood"
    shutil.copytree(EX, dst, ignore=shutil.ignore_patterns("out", "signoffs.yaml", "ras_results", "research", "sample_output"))
    return dst


@pytest.fixture(autouse=True)
def own_home(request, tmp_path_factory, monkeypatch):
    """What OpenEAP remembers about the computer stays out of the tests, and so do its HEC programs (only test_hec_live.py starts them)."""
    d = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("OPENEAP_HOME", str(d))
    monkeypatch.setenv("OPENEAP_DEBUG", "1")  # an error of OpenEAP's own shows its lines
    monkeypatch.setattr(kept_runs, "ROOM_GB", 0.0)  # on a computer with a full disk OpenEAP keeps no finished floods, and the tests of them would fail there
    if request.module.__name__ != "test_hec_live":
        for name in ("OPENEAP_HMS", "OPENEAP_RAS"):
            monkeypatch.setenv(name, str(d / "no HEC here"))
    return d
