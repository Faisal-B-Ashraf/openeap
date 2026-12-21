import shutil
from pathlib import Path

import pytest

EX = Path(__file__).parents[1] / "examples" / "lake_needwood"


@pytest.fixture
def example(tmp_path):
    """Copy of the worked example with no sign-offs and fresh synthetic results."""
    dst = tmp_path / "lake_needwood"
    shutil.copytree(EX, dst, ignore=shutil.ignore_patterns("out", "signoffs.yaml", "ras_results", "research", "sample_output"))
    return dst
