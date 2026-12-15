"""Values stated in the textbook.

B. Banerjee, An Introduction to Metamaterials and Waves in Composites,
CRC Press (2011): Problem 2.4 p. 90 (and its solution), Figure 2.8 p. 68.
"""

import numpy as np
import pytest

from materials import (
    KEROSENE,
    MILD_STEEL,
    STEEL_LAMBDA,
    STEEL_MU,
    WATER,
    WATER_FIG_2_8,
)
from reflection import (
    calc_RT_coeff_interface,
    calc_RT_coeff_liquid_solid_interface,
    calc_TIR_angle,
)

# Kerosene / water
# Problem 2.4 p. 90 (and its solution)

def test_kerosene_water_total_internal_reflection():
    """Critical angle near 62 degrees; beyond it |R| = 1 and the phase varies."""
    assert calc_TIR_angle(KEROSENE.c, WATER.c) == pytest.approx(62, abs=0.5)

    R = [calc_RT_coeff_interface(t, *KEROSENE, *WATER)[0] for t in range(62, 90)]
    assert np.abs(R) == pytest.approx(1)
    assert np.all(np.diff(np.angle(R)) > 0)

def test_kerosene_absorbing_water():
    """With absorption: no total internal reflection, phase lag at all angles."""
    water = WATER._replace(c=WATER.c / (1 - 0.01j))
    R = [calc_RT_coeff_interface(t, *KEROSENE, *water)[0] for t in range(90)]
    assert np.all(np.abs(R) < 1)
    assert np.all(np.angle(R) > 0)


# Water / mild steel
# Figure 2.8 p. 68.

def test_steel_constants():
    assert STEEL_MU == pytest.approx(76.9e9, abs=0.05e9)
    assert STEEL_LAMBDA == pytest.approx(115.4e9, abs=0.05e9)
    assert MILD_STEEL.c == pytest.approx(5856, abs=0.5)
    assert MILD_STEEL.v == pytest.approx(3130, abs=0.5)


@pytest.mark.filterwarnings("ignore:Total internal reflection")
@pytest.mark.parametrize(
    "speed, theta_book", [(MILD_STEEL.c, 14.5), (MILD_STEEL.v, 28)]
)
@pytest.mark.parametrize("part", [np.abs, np.angle])
def test_water_steel_slope_discontinuities(speed, theta_book, part):
    """The slopes of |R| and of its phase jump at ~14.5 and ~28 degrees."""
    theta_c = calc_TIR_angle(WATER_FIG_2_8.c, speed)
    assert theta_c == pytest.approx(theta_book, abs=0.5)

    def f(theta_I):
        return part(
            calc_RT_coeff_liquid_solid_interface(theta_I, *WATER_FIG_2_8, *MILD_STEEL)[0]
        )

    def slope_jump(theta, d=1e-4):
        return abs(f(theta + d) - 2 * f(theta) + f(theta - d)) / d

    assert slope_jump(theta_c) > 0.1
    assert slope_jump(theta_c - 2) < 1e-3
    assert slope_jump(theta_c + 2) < 1e-3
