"""Unit conversions. OpenEAP reads and reports US customary units (ft, ac-ft, cfs, in)
and converts to SI only where a published equation is defined in SI."""

FT_TO_M = 0.3048
M_TO_FT = 1.0 / FT_TO_M
ACFT_TO_M3 = 1233.48183754752
M3_TO_ACFT = 1.0 / ACFT_TO_M3
CMS_TO_CFS = 35.3146667
CFS_TO_CMS = 1.0 / CMS_TO_CFS
SQMI_TO_ACRE = 640.0
SQMI_TO_SQFT = 27_878_400.0
ACRE_TO_SQFT = 43_560.0
G_SI = 9.80665  # m/s^2


def ft_to_m(x: float) -> float:
    return x * FT_TO_M


def m_to_ft(x: float) -> float:
    return x * M_TO_FT


def acft_to_m3(x: float) -> float:
    return x * ACFT_TO_M3


def m3_to_acft(x: float) -> float:
    return x * M3_TO_ACFT


def cms_to_cfs(x: float) -> float:
    return x * CMS_TO_CFS


def cfs_to_cms(x: float) -> float:
    return x * CFS_TO_CMS


def cfs_hr_to_acft(x: float) -> float:
    """Volume of a flow of `x` cfs lasting one hour, in acre-feet."""
    return x * 3600.0 / ACRE_TO_SQFT
