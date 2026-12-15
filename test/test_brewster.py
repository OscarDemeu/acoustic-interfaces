"""Brewster angle, checked against the reflection coefficient.

No textbook value: the two fluids are made up so that the angle exists.
"""

import pytest

from reflection import calc_Brewster_angle, calc_RT_coeff_interface

FLUID_1 = (1000, 2000)  # density [kg/m^3], sound speed [m/s]
FLUID_2 = (1500, 1500)


def test_no_reflection_at_brewster_angle():
    theta_B = calc_Brewster_angle(*FLUID_1, *FLUID_2)
    assert 0 < theta_B < 90

    def R(theta_I):
        return abs(calc_RT_coeff_interface(theta_I, *FLUID_1, *FLUID_2)[0])

    assert R(theta_B) == pytest.approx(0, abs=1e-12)
    # reflection vanishes only there
    assert R(theta_B - 5) > 0.01
    assert R(theta_B + 5) > 0.01
