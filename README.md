# acoustic-interfaces

Reflection and transmission coefficients of a plane acoustic wave at fluid/fluid and fluid/solid interfaces.

## Notation

![Notation](figure_notation.png)

All angles are in degrees, measured from the **normal** to the interface.

| Symbol | Code | Meaning |
|---|---|---|
| θ_I | `theta_I` | incidence angle |
| θ_T | `theta_T` | transmission angle, longitudinal wave |
| δ_T | `delta_T` | transmission angle, shear wave (solid only) |
| ρ | `rho1`, `rho2` | density |
| C | `c1`, `c2` | longitudinal sound speed |
| V | `v2` | shear sound speed (solid only) |

Medium 1 is the incident side, medium 2 the transmission side. With a fluid layer, medium 2 is the layer and medium 3 the transmission side.

## Installation

With [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

## Contents

- `reflection.py`: the functions (single interfaces, fluid layers).
- `materials.py`: textbook data for water, kerosene and mild steel.
- `examples.ipynb`: equations, and examples for a fluid/fluid interface, a fluid/solid interface and fluid layers.

## Usage

```python
from materials import KEROSENE, MILD_STEEL, WATER
from reflection import calc_RT_coeff_interface, calc_RT_coeff_liquid_solid_interface

# kerosene / water, 20 degrees incidence
R, T, Ri, Ti = calc_RT_coeff_interface(20, *KEROSENE, *WATER)

# water / mild steel
R, Tp, Ts, Ri, Tpi, Tsi = calc_RT_coeff_liquid_solid_interface(20, *WATER, *MILD_STEEL)
```

`T` (fluid/fluid) is a pressure coefficient, while `Tp` and `Ts` (fluid/solid) are displacement coefficients: compare media with the energy coefficients `Ri`, `Ti`, `Tpi`, `Tsi`. These are complex; use their magnitude.

```bash
uv run jupyter lab examples.ipynb    # equations and examples
uv run pytest                        # run the tests
```

## Validation

`test/test_textbook.py` checks the values stated in the textbook (kerosene/water and water/mild steel). `test/test_brewster.py` checks that reflection vanishes at the Brewster angle. `test/test_fluid_layers.py` compares the fluid layers with the closed-form solution.

## References

- Jensen *et al*., *[Computational Ocean Acoustics](https://link.springer.com/book/10.1007/978-1-4419-8678-8)*, Springer, 2011.
- B. Banerjee, *An Introduction to Metamaterials and Waves in Composites*, CRC Press, 2011.
- T. L. Szabo, *Diagnostic Ultrasound Imaging: Inside Out*, Academic Press, 2004.
- R. T. Shuey, "A simplification of the Zoeppritz equations", *Geophysics* 50, 609–614, 1985.
- [SEG wiki: Reflection/refraction at a liquid/solid interface](https://wiki.seg.org/wiki/Reflection/refraction_at_a_liquid/solid_interface)

## Authors

Oscar Demeulenaere and [Athanasios G. Athanassiadis](https://github.com/thanasi)

## Licence

The code is released under the [MIT licence](LICENSE).

The licence does **not** cover third-party material: figures, excerpts, problems and data from the textbooks and articles cited here remain the property of their respective copyright holders.
