"""The scene that a HEC-RAS model was made from, kept beside the model: where the river, the dam, the roads and the cross sections are. With it OpenEAP can read the model's results again without making the
model again, which would need HEC-RAS for its first looks."""

from __future__ import annotations

import io
import pickle
from dataclasses import is_dataclass
from pathlib import Path

from .ground import Ground

GROUND = Path("Terrain") / "ground_ft.tif"  # in the model's folder, as it is: the largest part of a scene
NUMPY = {("numpy", "ndarray"), ("numpy", "dtype"), *((f"numpy.{core}.{m}", f) for core in ("core", "_core") for m, f in (("multiarray", "_reconstruct"), ("multiarray", "scalar"), ("numeric", "_frombuffer")))}
SHAPES = {("shapely.io", "from_wkb"), ("shapely", "from_wkb")}
PLAIN = {("builtins", "set"), ("datetime", "datetime")}


class _Writer(pickle.Pickler):
    def persistent_id(self, x):
        from .ras_scene import Cover, Site

        return "ground" if isinstance(x, Ground) else "only for making it" if isinstance(x, (Cover, Site)) else None


class _Reader(pickle.Unpickler):
    """Makes nothing but OpenEAP's own data classes, numbers of numpy and shapes. A project can come from somebody else, and this kind of file could otherwise start any program."""

    def __init__(self, f, ground: Ground):
        super().__init__(f)
        self.ground = ground

    def persistent_load(self, x):
        return self.ground if x == "ground" else None

    def find_class(self, module, name):
        known = (module, name) in NUMPY | SHAPES | PLAIN
        if known or module.startswith("openeap."):
            x = super().find_class(module, name)
            if known or is_dataclass(x) or (isinstance(x, type) and issubclass(x, tuple) and hasattr(x, "_fields")):
                return x
        raise pickle.UnpicklingError(f"{module}.{name} does not belong into this file")


def pack(built, plans: list) -> bytes:
    f = io.BytesIO()
    _Writer(f, protocol=4).dump((built, plans))
    return f.getvalue()


def unpack(data: bytes, model: Path) -> tuple:
    """(built, plans) of the model in this folder. Raises ValueError where the file is from another OpenEAP, or no such file at all."""
    try:
        return _Reader(io.BytesIO(data), Ground.load(Path(model) / GROUND)).load()
    except (pickle.UnpicklingError, AttributeError, ImportError, IndexError, KeyError, TypeError, EOFError, OSError) as e:
        raise ValueError(f"what this model was made from can't be read ({e})") from None


__all__ = ["pack", "unpack"]
