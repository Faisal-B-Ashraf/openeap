"""Finished runs kept small: what case.py reads from HEC-RAS's result file, and the texts of the model beside it. When the measuring changes, all runs can then be measured
again within minutes, where HEC-RAS needs days.

    python kept.py again <folder of runs> [workers]    measures every kept run again
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import h5py
import numpy as np

from openeap.expert.case import read_ras, text

SMALL = 4096  # bytes: a dataset up to this size is kept whether it was read or not
LARGE = 200_000  # bytes: from here on numbers are rounded to what matters, so that they pack well
STEPS = (("Water Surface", 128.0), ("Cells", 1024.0), ("Velocity", 256.0), ("Flow", 16.0))  # parts of a foot, of a foot per second, of a cfs


def measured(hdf: Path):
    """(the case, the names of the datasets it was read from)."""
    names, plain = set(), h5py.Dataset.__getitem__

    def noted(self, *args, **kw):
        names.add(self.name)
        return plain(self, *args, **kw)

    h5py.Dataset.__getitem__ = noted
    try:
        return read_ras(hdf), names
    finally:
        h5py.Dataset.__getitem__ = plain


def _rounded(name: str, x: np.ndarray) -> np.ndarray:
    if x.dtype != np.float32 or x.nbytes < LARGE:
        return x
    k = next((k for word, k in STEPS if name.rsplit("/", 1)[-1].endswith(word)), None)
    return x if k is None else np.where(np.isfinite(x) & (np.abs(x) < 1e6), np.round(x.astype(float) * k) / k, x).astype(np.float32)


def keep(hdf: Path, to: Path, names: set) -> None:
    """Writes `to` (.zip): the datasets in `names` with everything small, and the model's own texts."""
    with tempfile.TemporaryDirectory() as tmp:
        slim = Path(tmp) / hdf.name
        with h5py.File(hdf, "r") as f, h5py.File(slim, "w") as g:
            def attributes(a, b):
                for k, v in a.attrs.items():
                    b.attrs[k] = v

            def copy(name, x):
                if not hasattr(x, "dtype"):
                    attributes(x, g.require_group(name))
                elif f"/{name}" in names or x.nbytes <= SMALL:
                    v = x[()]
                    small = x.shape == () or x.nbytes < 400
                    attributes(x, g.create_dataset(name, data=v if small else _rounded(name, v), **({} if small else {"compression": "gzip", "compression_opts": 6, "shuffle": True})))

            attributes(f, g)
            f.visititems(copy)
            plan = f["Plan Data/Plan Information"].attrs if "Plan Data/Plan Information" in f else {}
            texts = [hdf.parent / text(plan.get(f"{k} Filename", "")) for k in ("Plan", "Flow", "Geometry")]
        to.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(f"{to}.tmp", "w", zipfile.ZIP_DEFLATED) as z:
            z.write(slim, hdf.name, compress_type=zipfile.ZIP_STORED)
            for p in texts:
                if p.is_file():
                    z.write(p, p.name)
    os.replace(f"{to}.tmp", to)


def again(kept: Path):
    """The case of a kept run, measured anew."""
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(io.BytesIO(kept.read_bytes())) as z:
        z.extractall(tmp)
        return read_ras(next(Path(tmp).glob("*.hdf")))


def _one(kept: Path) -> str:
    out = kept.parent.parent / f"{kept.stem}.npz"
    again(kept).save(out.with_suffix(".tmp.npz"))
    os.replace(out.with_suffix(".tmp.npz"), out)
    return str(kept)


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "again":
        sys.exit(__doc__)
    from concurrent.futures import ProcessPoolExecutor

    todo = sorted(Path(sys.argv[2]).glob("*/kept/*.zip"))
    with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 2) as pool:
        for i, name in enumerate(pool.map(_one, todo), 1):
            if i % 50 == 0 or i == len(todo):
                print(i, "of", len(todo), name, flush=True)
