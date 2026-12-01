from enum import Enum, StrEnum


class Systems(StrEnum):
    FLUID_TANK = "fluid_tank"
    PENDULUM = "pendulum"
    CART_POLE = "cart_pole"
    PMSM_NOMINAL = "pmsm_nominal"


class ExcitationObjective(StrEnum):
    DMPE_UNIFORM = "dmpe_uniform"
    DMPE_STATIC_DYNAMICS = "dmpe_static_dynamics"
    DMPE_STATIC_MIXTURE_DYNAMICS = "dmpe_static_mixture_dynamics"
    DMPE_STATIC_CURV = "dmpe_static_curv"
    DMPE_STATIC_MIXTURE_CURV = "dmpe_static_mixture_curv"

    # # Declared objectives; target construction is not implemented yet.
    # DMPE_STATIC_LOLA_LS = "dmpe_static_LOLA_ls"
    # DMPE_STATIC_LOLA_ANALYTICAL = "dmpe_static_LOLA_analytical"

    # GP_GRID = "gp_grid"
    # GP_TRAJECTORY = "gp_trajectory"


class ModelFamily(StrEnum):
    PERFECT = "perfect"
    NEURAL_EULER = "neural_euler"
    BOUNDED_NEURAL_EULER = "bounded_neural_euler"
    GRU = "gru"
    GP_TRANSITION = "gp_transition"
    # GP_SEQUENCE = "gp_sequence"  # Not implemented yet.


class ModelSize(StrEnum):
    TINY = "tiny"
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"
