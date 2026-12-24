"""Shapes made smaller, and made sure of."""

from __future__ import annotations


def shrunk(g, by: float, **how):
    """g.buffer(-by). The geometry library (GEOS, seen with 3.14) now and then loses nearly all of a shape that it makes smaller: of the valley below a dam in Oklahoma buffer(-150) left
    nothing, and buffer(-149.5) and buffer(-150.5) left 252 acres. Made smaller by a hair more, a shape can only be smaller, so a first result with less area is such a loss."""
    a, b = g.buffer(-by, **how), g.buffer(-1.002 * by, **how)
    return a if a.area >= b.area else b
