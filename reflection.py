#################################################################
# reflection.py
# calculate reflection & transmission coefficients
# @authors : Athanasios G. Athanassiadis (thanasi), Oscar Demeulenaere
#
# CHANGELOG
#
# NOTATION (see figure_notation.png)
# theta_I : incidence angle
# theta_T : transmission angle of the longitudinal wave
# delta_T : transmission angle of the shear (SV) wave
# rho, c, v : density, longitudinal sound speed, shear sound speed
# 1, 2 : incident medium, transmission medium
# All angles are in degrees, measured from the normal to the interface.
#################################################################
import warnings

import numpy as np
from numpy import arcsin, cos, degrees, exp, pi, radians, sin, sqrt

# define some shorthand functions
abs = np.absolute
i = 1j


def calc_TIR_angle(c1, c2):
    """
    Calculate critical angle of total internal reflection

    Parameters
    ----------
    c1 : sound speed in medium 1 [m/s]
    c2 : sound speed in medium 2 [m/s]
         (for a solid, use either the longitudinal or the shear speed)

    Returns
    -------
    theta_c : critical incidence angle [deg], nan if there is none

    """

    if c2 < c1:
        warnings.warn("no internal reflection for c2<c1")
        return np.nan

    return degrees(arcsin(c1 / c2))


def calc_Brewster_angle(rho1, c1, rho2, c2):
    """
    Calculate Brewster angle at which the entire wave is transmitted across
    the interface between two fluids without any reflection.

    Parameters
    ----------
    rho1 : density in fluid 1 [kg/m^3]
    c1 : sound speed in fluid 1 [m/s]
    rho2 : density in fluid 2 [kg/m^3]
    c2 : sound speed in fluid 2 [m/s]

    Returns
    -------
    theta_B : Brewster incidence angle [deg], nan if there is none

    """

    eps = rho2 / rho1
    n = c1 / c2
    if eps**2 == 1:
        warnings.warn("undefined Brewster angle")
        return np.nan

    a = (eps**2 - n**2) / (eps**2 - 1)
    if a < 0 or a > 1:
        warnings.warn("undefined Brewster angle")
        return np.nan

    return degrees(arcsin(sqrt(a)))


###########################################################
# Single interface
###########################################################


def calc_RT_coeff_interface(theta_I, rho1, c1, rho2, c2):
    """
    Calculate complex reflection and transmission coefficients
    for a plane wave incident on the interface between two fluids

    Parameters
    ----------
    theta_I : incidence angle, from the normal [deg] (scalar)
    rho1 : density in fluid 1 [kg/m^3]
    c1 : sound speed in fluid 1 [m/s]
    rho2 : density in fluid 2 [kg/m^3]
    c2 : sound speed in fluid 2 [m/s]

    Returns
    -------
    R, T : complex PRESSURE reflection and transmission coefficients
    Ri, Ti : reflection and transmission energy coefficients
             (complex, use their magnitude)

    """

    # make angle a complex number so that the trig functions
    # behave properly beyond the critical angle
    th_I = radians(theta_I) + 0j

    # transmission angle (Snell's law)
    sin_T = (c2 / c1) * sin(th_I)
    th_T = arcsin(sin_T)

    # impedances
    Z1 = rho1 * c1 / cos(th_I)
    Z2 = rho2 * c2 / cos(th_T)

    # pressure coefficients
    R = (Z2 - Z1) / (Z2 + Z1)
    T = 1 + R

    # energy coefficients
    Ri = R**2
    if sin_T.real > 1:  # evanescent wave
        Ti = 0
    else:
        Ti = T**2 * (Z1 / Z2)

    return R, T, Ri, Ti


def calc_RT_coeff_liquid_solid_interface(theta_I, rho1, c1, rho2, c2, v2):
    """
    Calculate complex reflection and transmission coefficients
    for a plane wave incident from a fluid medium onto a solid medium.
    In that case there is an additional SV-wave (in-plane shear wave) in
    medium 2 because the solid medium is able to support shear deformations

    Parameters
    ----------
    theta_I : incidence angle, from the normal [deg] (scalar)
    rho1 : density in fluid 1 [kg/m^3]
    c1 : sound speed in fluid 1 [m/s]
    rho2 : density in solid 2 [kg/m^3]
    c2 : longitudinal (P) sound speed in solid 2 [m/s]
    v2 : shear (SV) sound speed in solid 2 [m/s]

    Returns
    -------
    R : complex reflection coefficient
    Tp : complex DISPLACEMENT transmission coefficient for P-waves
    Ts : complex DISPLACEMENT transmission coefficient for SV-waves
    Ri : reflection energy coefficient
    Tpi : transmission energy coefficient for P-waves
    Tsi : transmission energy coefficient for SV-waves
          (energy coefficients are complex, use their magnitude)

    """

    # make angle a complex number so that the trig functions
    # behave properly beyond the critical angles
    th_I = radians(theta_I) + 0j

    # transmission angle of P wave
    sin_th_T = (c2 / c1) * sin(th_I)
    if sin_th_T.real > 1:
        warnings.warn("Total internal reflection for P wave")
    th_T = arcsin(sin_th_T)

    # transmission angle of SV wave
    sin_de_T = (v2 / c1) * sin(th_I)
    if sin_de_T.real > 1:
        warnings.warn("Total internal reflection for SV wave")
    de_T = arcsin(sin_de_T)

    # Zoeppritz's coefficients from displacements Ai,Bi
    # see https://wiki.seg.org/wiki/Reflection/refraction_at_a_liquid/solid_interface
    z1 = rho1 * c1
    z2 = rho2 * c2
    w2 = rho2 * v2
    M = np.array(
        [
            [cos(th_I), cos(th_T), sin(de_T)],
            [z1, -z2 * cos(2 * de_T), -w2 * sin(2 * de_T)],
            [0, (v2 / c2) * sin(2 * th_T), -cos(2 * de_T)],
        ]
    )
    Y = np.array([cos(th_I), -z1, 0])

    # Solve Zoeppritz's equations
    if np.linalg.det(M) == 0:
        warnings.warn("Zoeppritz's matrix is not invertible")
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

    # A1/A0, A2/A0, B2/A0
    R, Tp, Ts = np.linalg.inv(M) @ Y

    # Energy coefficients
    Ri = R**2
    if sin_th_T.real > 1:  # evanescent wave
        Tpi = 0
    else:
        Tpi = Tp**2 * (z2 * cos(th_T)) / (z1 * cos(th_I))
    if sin_de_T.real > 1:  # evanescent wave
        Tsi = 0
    else:
        Tsi = Ts**2 * (w2 * cos(de_T)) / (z1 * cos(th_I))

    return R, Tp, Ts, Ri, Tpi, Tsi


###########################################################
# Fluid layers
###########################################################


def calc_RT_coeff_3layer(freq, h, theta_I, rho1, c1, rho2, c2, rho3, c3):
    """
    Calculate complex reflection and transmission coefficients for arbitrary incidence angle
    for a 3-layer system, using the global matrix approach described in
    COA eqns 2.183/2.184

    Parameters
    ----------
    freq : source frequency [Hz]
    h : height of fluid layer [m]
    theta_I : incidence angle in upper half space, from the normal [deg]
    rho1 : density in fluid upper halfspace [kg/m^3]
    c1 : sound speed in fluid upper halfspace [m/s]
    rho2 : density in fluid layer [kg/m^3]
    c2 : sound speed in fluid layer [m/s]
    rho3 : density in fluid lower halfspace [kg/m^3]
    c3 : sound speed in fluid lower halfspace [m/s]


    Returns
    -------
    R : complex reflection coefficient
    T : complex transmission coefficient for the VELOCITY POTENTIAL,
        at the lower interface (multiply by rho3/rho1 to get pressure)

    """

    th_I = radians(theta_I) + 0j
    omega = 2 * pi * freq

    k1 = omega / c1
    k2 = omega / c2
    k3 = omega / c3

    kx = k1 * sin(th_I)

    kz1 = sqrt(k1**2 - kx**2)
    kz2 = sqrt(k2**2 - kx**2)
    kz3 = sqrt(k3**2 - kx**2)

    ex1 = exp(-i * kz2 * h)

    # build system matrix to invert for solution from boundary equation eqns
    # adjust the second column to avoid the diverging exp() instability
    M = np.empty((4, 4), dtype=complex)

    M[0, 0] = kz1
    M[0, 1] = kz2 * ex1
    M[0, 2] = -kz2
    M[0, 3] = 0

    M[1, 0] = 0
    M[1, 1] = kz2
    M[1, 2] = -kz2 * ex1
    M[1, 3] = -kz3

    M[2, 0] = rho1
    M[2, 1] = -rho2 * ex1
    M[2, 2] = -rho2
    M[2, 3] = 0

    M[3, 0] = 0
    M[3, 1] = rho2
    M[3, 2] = rho2 * ex1
    M[3, 3] = -rho3

    # 'constant' RHS that emerges from boundary condition equations
    RHS = np.array([kz1, 0, -rho1, 0])

    # invert the system matrix and dot with the RHS of the BC equations
    soln = np.linalg.inv(M) @ RHS

    # adjust second term coeff in second medium
    # to bring sol'n back to standard coords
    soln[1] = soln[1] * ex1

    # only return reflection & transmission coefficients
    return soln[0], soln[-1]


def calc_RT_4layer_normalinc(f, d1, d2, c0, rho0, c1, rho1, c2, rho2, c3, rho3):
    """
    Calculate complex reflection and transmission coefficients for normally-incident plane wave traveling through 4-layer system
    by solving the matrix equation

    Parameters
    ----------
    f : plane wave frequency
    d1 : thickness of first layer
    d2 : thickness of second layer
    c0 : sound speed in upper halfspace
    rho0 : density in upper halfspace
    c1 : sound speed in first layer
    rho1 : density in first layer
    c2 : sound speed in second layer
    rho2 : density in second layer
    c3 : sound speed in lower halfspace
    rho3 : density in lower halfspace

    Returns
    -------
    R : complex reflection coefficient
    T : complex PRESSURE transmission coefficient, with the phase (and the
        attenuation, if any) referred to the upper interface

    """

    # acoustic impedances
    z0 = c0 * rho0
    z1 = c1 * rho1
    z2 = c2 * rho2
    z3 = c3 * rho3

    # layer positions
    x1 = d1
    x2 = d2 + d1

    # circular freq and wavenumbers
    omega = 2 * pi * f
    k0 = omega / c0
    k1 = omega / c1
    k2 = omega / c2
    k3 = omega / c3

    # set up matrix equation to invert for amplitudes
    # M.A = S

    # source vector (RHS)
    S = np.zeros(6, dtype=complex)
    S[0] = 1
    S[1] = 1

    # coupling between layers
    M = np.zeros((6, 6), dtype=complex)

    M[0, 0] = -1
    M[0, 1] = 1
    M[0, 2] = 1

    M[1, 0] = 1
    M[1, 1] = z0 / z1
    M[1, 2] = -z0 / z1

    M[2, 1] = exp(i * k1 * x1)
    M[2, 2] = exp(-i * k1 * x1)
    M[2, 3] = -exp(i * k2 * x1)
    M[2, 4] = -exp(-i * k2 * x1)

    M[3, 1] = exp(i * k1 * x1)
    M[3, 2] = -exp(-i * k1 * x1)
    M[3, 3] = -z1 / z2 * exp(i * k2 * x1)
    M[3, 4] = z1 / z2 * exp(-i * k2 * x1)

    M[4, 3] = exp(i * k2 * x2)
    M[4, 4] = exp(-i * k2 * x2)
    M[4, 5] = -exp(i * k3 * x2)

    M[5, 3] = exp(i * k2 * x2)
    M[5, 4] = -exp(-i * k2 * x2)
    M[5, 5] = -z2 / z3 * exp(i * k3 * x2)

    A = np.linalg.solve(M, S)

    # return reflection and transmission coefficient
    return A[0], A[-1]


###########################################################
# Energy transmission of fluid layers
###########################################################


def calc_energy_RT_3layer(freq, h, theta_I, rho1, c1, rho2, c2, rho3, c3):
    """
    Calculate reflection and transmission energy coefficients for a 3-layer
    system. Same parameters as calc_RT_coeff_3layer.

    Absorption in medium 2 or 3 is represented by a complex sound speed
    c / (1 + 1j * alpha), with alpha > 0. Medium 1 must be lossless.

    Returns
    -------
    Ri : reflection energy coefficient
    Ti : transmission energy coefficient, at the lower interface
         (1 - Ri - Ti is the fraction of energy absorbed in the layer)

    """
    R, T = calc_RT_coeff_3layer(freq, h, theta_I, rho1, c1, rho2, c2, rho3, c3)

    # vertical wavenumbers in the halfspaces
    omega = 2 * pi * freq
    th_I = radians(theta_I) + 0j
    kz1 = omega / c1 * cos(th_I)
    kz3 = sqrt((omega / c3) ** 2 - (omega / c1 * sin(th_I)) ** 2)

    # normal energy flux of a potential wave is proportional to rho * Re(kz) * |T|^2
    # (zero for an evanescent wave, where kz3 is imaginary)
    Ti = abs(T) ** 2 * (rho3 * kz3.real) / (rho1 * kz1.real)

    return abs(R) ** 2, Ti


def calc_energy_RT_4layer_normalinc(f, d1, d2, c0, rho0, c1, rho1, c2, rho2, c3, rho3):
    """
    Calculate reflection and transmission energy coefficients for a 4-layer
    system at normal incidence. Same parameters as calc_RT_4layer_normalinc.

    Absorption in media 1, 2 or 3 is represented by a complex sound speed
    c / (1 + 1j * alpha), with alpha > 0. Medium 0 must be lossless.

    Returns
    -------
    Ri : reflection energy coefficient
    Ti : transmission energy coefficient, at the lowest interface
         (1 - Ri - Ti is the fraction of energy absorbed in the layers)

    """
    R, T = calc_RT_4layer_normalinc(f, d1, d2, c0, rho0, c1, rho1, c2, rho2, c3, rho3)

    # pressure amplitude at the lowest interface
    T = T * exp(i * 2 * pi * f / c3 * (d1 + d2))

    # normal energy flux of a pressure wave is proportional to Re(1/Z) * |T|^2
    Ti = abs(T) ** 2 * np.real((c0 * rho0) / (c3 * rho3))

    return abs(R) ** 2, Ti
