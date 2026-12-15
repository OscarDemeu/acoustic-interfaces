"""Fluid layers, compared with the closed-form solution for one layer.

With r12, r23 the pressure reflection coefficients of the two interfaces and
p = exp(i kz2 h):

    R = (r12 + r23 p^2) / (1 + r12 r23 p^2)
    T = (1 + r12) (1 + r23) p / (1 + r12 r23 p^2)      (pressure)
"""

import numpy as np
import pytest

from reflection import (
    calc_energy_RT_3layer,
    calc_energy_RT_4layer_normalinc,
    calc_RT_4layer_normalinc,
    calc_RT_coeff_3layer,
    calc_RT_coeff_interface,
)

FREQ = 1e6
H = 3e-4
RHO1, C1 = 1000, 1500
RHO2, C2 = 2500, 3000  # critical angle 30 degrees
RHO3, C3 = 1800, 2200  # critical angle 43 degrees
LOSSY = 1 + 0.05j  # the layer functions use exp(+ikz): divide c by this

ANGLES = [0, 10, 25, 35, 42, 50, 80]


def closed_form(theta_I, c2=C2, c3=C3, h=H):
    """R, T (pressure), and the energy coefficients of one layer."""
    omega = 2 * np.pi * FREQ
    kx = omega / C1 * np.sin(np.radians(theta_I))
    kz1, kz2, kz3 = (np.sqrt((omega / c) ** 2 - kx**2 + 0j) for c in (C1, c2, c3))
    Y1, Y2, Y3 = kz1 / RHO1, kz2 / RHO2, kz3 / RHO3  # admittances
    r12, r23 = (Y1 - Y2) / (Y1 + Y2), (Y2 - Y3) / (Y2 + Y3)
    p = np.exp(1j * kz2 * h)
    den = 1 + r12 * r23 * p**2
    R = (r12 + r23 * p**2) / den
    T = (1 + r12) * (1 + r23) * p / den
    return R, T, abs(R) ** 2, abs(T) ** 2 * Y3.real / Y1.real


def three_layer(theta_I, c2=C2, c3=C3, h=H):
    return FREQ, h, theta_I, RHO1, C1, RHO2, c2, RHO3, c3


def four_layer(c2=C2, c3=C3, h=H):
    """Same system, with the layer split into two unequal parts."""
    return FREQ, h / 3, 2 * h / 3, C1, RHO1, c2, RHO2, c2, RHO2, c3, RHO3


@pytest.mark.parametrize("c2", [C2, C2 / LOSSY])
@pytest.mark.parametrize("c3", [C3, C3 / LOSSY])
@pytest.mark.parametrize("theta_I", ANGLES)
def test_3layer_closed_form(theta_I, c2, c3):
    R, T, Ri, Ti = closed_form(theta_I, c2, c3)
    R3, T3 = calc_RT_coeff_3layer(*three_layer(theta_I, c2, c3))
    assert R3 == pytest.approx(R)
    assert T3 * RHO3 / RHO1 == pytest.approx(T)  # potential -> pressure
    energy = calc_energy_RT_3layer(*three_layer(theta_I, c2, c3))
    assert energy == pytest.approx((Ri, Ti))


@pytest.mark.parametrize("c2", [C2, C2 / LOSSY])
@pytest.mark.parametrize("c3", [C3, C3 / LOSSY])
def test_4layer_closed_form(c2, c3):
    R, T, Ri, Ti = closed_form(0, c2, c3)
    R4, T4 = calc_RT_4layer_normalinc(*four_layer(c2, c3))
    assert R4 == pytest.approx(R)
    # T4 is referred to the upper interface
    assert T4 * np.exp(2j * np.pi * FREQ / c3 * H) == pytest.approx(T)
    assert calc_energy_RT_4layer_normalinc(*four_layer(c2, c3)) == pytest.approx((Ri, Ti))


def test_4layer_distinct_layers():
    """Two different lossless layers."""
    energy = calc_energy_RT_4layer_normalinc(
        FREQ, 2e-4, 5e-4, C1, RHO1, C2, RHO2, 5000, 4000, C3, RHO3
    )
    assert sum(energy) == pytest.approx(1)


@pytest.mark.parametrize("theta_I", ANGLES)
def test_lossless_energy_conservation(theta_I):
    """Including tunnelling (35, 42) and total internal reflection (50, 80)."""
    Ri, Ti = calc_energy_RT_3layer(*three_layer(theta_I))
    assert Ri + Ti == pytest.approx(1)
    if theta_I > 43:
        assert Ti == pytest.approx(0)
    else:
        assert Ti > 0


def test_absorption():
    """An absorbing layer dissipates energy; more so if it is thicker."""
    for calc in (
        lambda h: calc_energy_RT_3layer(*three_layer(0, C2 / LOSSY, h=h)),
        lambda h: calc_energy_RT_4layer_normalinc(*four_layer(C2 / LOSSY, h=h)),
    ):
        thin, thick = calc(H), calc(20 * H)
        assert 0 < sum(thick) < sum(thin) < 1
        assert thick[1] < thin[1]


@pytest.mark.parametrize("theta_I", ANGLES)
def test_no_layer(theta_I):
    """With h = 0, only the interface between media 1 and 3 remains.

    The time conventions are opposite, hence the conjugate.
    """
    R, T, Ri, Ti = calc_RT_coeff_interface(theta_I, RHO1, C1, RHO3, C3)
    R3, T3 = calc_RT_coeff_3layer(*three_layer(theta_I, h=0))
    assert R3 == pytest.approx(np.conj(R))
    assert T3 * RHO3 / RHO1 == pytest.approx(np.conj(T))
    energy = calc_energy_RT_3layer(*three_layer(theta_I, h=0))
    assert energy == pytest.approx((abs(Ri), abs(Ti)))
