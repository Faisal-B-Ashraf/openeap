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
