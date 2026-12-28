"""US state names and two-letter codes. NID records give the full name ("New York"); the registries in
config/ are keyed by the code ("NY")."""

from __future__ import annotations

from typing import Optional

NAMES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
    "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia", "FL": "Florida", "GA": "Georgia",
    "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas",
    "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts",
    "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
    "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico",
    "NY": "New York", "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
    "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota",
    "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
    "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming", "PR": "Puerto Rico", "GU": "Guam",
    "VI": "U.S. Virgin Islands", "AS": "American Samoa", "MP": "Northern Mariana Islands",
}
_BY_NAME = {v.lower(): k for k, v in NAMES.items()}
BEYOND = ("AK", "HI", "PR", "GU", "VI", "AS", "MP")  # not on NHDPlus, the stream map: https://www.epa.gov/waterdata/nhdplus-national-data


def code(state: Optional[str]) -> Optional[str]:
    """Two-letter code for a state given by code or name, in any case ("New York", "ny", "NY" -> "NY")."""
    if not state:
        return None
    s = " ".join(str(state).replace(".", " ").split()).strip()
    if s.upper() in NAMES:
        return s.upper()
    return _BY_NAME.get(s.lower())


def name(state: Optional[str]) -> Optional[str]:
    """Full name for a state given by code or name."""
    c = code(state)
    return NAMES.get(c) if c else None


def beyond(state: Optional[str]) -> str:
    """What OpenEAP can't do for a dam outside the 48 contiguous states, or nothing for the others."""
    c = code(state)
    if c not in BEYOND:
        return ""
    return (f"This dam is in {'the ' if c in ('VI', 'MP') else ''}{NAMES[c]}. The stream map that OpenEAP follows (NHDPlus) covers the 48 contiguous states only, so OpenEAP finds neither the river "
            "below the dam nor its watershed, and it can't build the HEC-RAS model. HEC-HMS, the calculations and the EAP work with the numbers that you give. A HEC-RAS model of your own can be "
            "looked over on the page \"Check a model made elsewhere\". No dam outside the 48 states has been tried with OpenEAP.")
