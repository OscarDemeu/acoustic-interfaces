"""Material data from textbooks.

Units: density [kg/m^3], speeds [m/s], moduli [Pa].

The fields are in the order expected by the functions of reflection.py:

    calc_RT_coeff_interface(theta_I, *KEROSENE, *WATER)
    calc_RT_coeff_liquid_solid_interface(theta_I, *WATER_FIG_2_8, *MILD_STEEL)

Source: B. Banerjee, An Introduction to Metamaterials and Waves in
Composites, CRC Press (2011).
"""

from math import sqrt
from typing import NamedTuple


class Fluid(NamedTuple):
    rho: float  # density
    c: float  # sound speed


class Solid(NamedTuple):
    rho: float  # density
    c: float  # longitudinal sound speed
    v: float  # shear sound speed


def lame_parameters(E, nu):
    """Lame parameters (lambda, mu) from Young's modulus and Poisson's ratio"""
    mu = E / (2 * (1 + nu))
    return 2 * mu * nu / (1 - 2 * nu), mu


# Problem 2.4, p. 90
KEROSENE = Fluid(rho=820, c=1320)
WATER = Fluid(rho=1000, c=1500)

# Figure 2.8, p. 68. Water is defined there by its bulk modulus, which gives
# a slightly different sound speed (1483 m/s).
WATER_BULK_MODULUS = 2.2e9
WATER_FIG_2_8 = Fluid(rho=1000, c=sqrt(WATER_BULK_MODULUS / 1000))

STEEL_YOUNG_MODULUS = 200e9
STEEL_POISSON_RATIO = 0.3
STEEL_LAMBDA, STEEL_MU = lame_parameters(STEEL_YOUNG_MODULUS, STEEL_POISSON_RATIO)
MILD_STEEL = Solid(
    rho=7850,
    c=sqrt((STEEL_LAMBDA + 2 * STEEL_MU) / 7850),  # 5856 m/s
    v=sqrt(STEEL_MU / 7850),  # 3130 m/s
)
