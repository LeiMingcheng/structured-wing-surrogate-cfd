"""Shared schema constants for whole-case structured wing surrogate data."""

STATE_FIELDS = (
    "Density",
    "VelocityX",
    "VelocityY",
    "VelocityZ",
    "Pressure",
    "TurbulentSANuTilde",
)

FLOW_NAMES = ("mach", "aoa", "reynolds")
FORCE_NAMES = ("wing_cl", "wing_cd", "wing_cmz")
MODEL_COORD_FIELDS = ("x", "y", "z", "i_norm", "j_norm", "k_norm")
PDE_COORD_FIELDS = ("x", "y", "z")
CST7_SECTION_ROLES = (
    "cabin",
    "cabin_kink_mid",
    "kink",
    "outer_25",
    "outer_50",
    "outer_75",
    "tip",
)
CST7_PROFILE_SIDES = ("upper", "lower")
CST7_PROFILE_COORDINATES = ("x_over_c", "z_over_c")
CST7_PROFILE_POINTS = 117
CST7_MACRO_FIELDS = (
    "SA",
    "DA",
    "DA_kink",
    "AR",
    "TR",
    "kink",
    "rootadj",
    *(f"section_twist_absolute_{index}" for index in range(7)),
)
CST7_GEOMETRY_DIM = len(CST7_MACRO_FIELDS) + (
    len(CST7_SECTION_ROLES)
    * len(CST7_PROFILE_SIDES)
    * CST7_PROFILE_POINTS
    * len(CST7_PROFILE_COORDINATES)
)

__all__ = [
    "CST7_GEOMETRY_DIM",
    "CST7_MACRO_FIELDS",
    "CST7_PROFILE_COORDINATES",
    "CST7_PROFILE_POINTS",
    "CST7_PROFILE_SIDES",
    "CST7_SECTION_ROLES",
    "FLOW_NAMES",
    "FORCE_NAMES",
    "MODEL_COORD_FIELDS",
    "PDE_COORD_FIELDS",
    "STATE_FIELDS",
]
