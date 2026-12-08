"""Check the Saha ion fractions where a ratio coefficient is outside the range of double precision."""

import itertools
import math
import sys
from decimal import Decimal
from fractions import Fraction
from typing import Any

import numpy as np
import pytest

import pynonthermal.collion
import pynonthermal.ionbalance

IONPOTS_EV = pynonthermal.collion.get_nist_ionisation_energies_ev()

# the partition functions of H I and H II
PARTFUNCS_H = {1: 2.0, 2: 1.0}


def get_exact_fractions(
    temperature: float,
    ionpot_ev: float,
    partfunc_lower: float,
    partfunc_upper: float,
    lowest_charge: int,
    *,
    n_elem: float | None = None,
    n_e: float | None = None,
) -> tuple[Decimal, Decimal]:
    # the fractions of the lower and the upper stage of a chain of two stages, from a calculation with the 28
    # digits of a Decimal. A Decimal has a much larger range of exponents than a double, so the coefficient K
    # is in its range.
    saha_factor = (
        (
            Decimal(2) * Decimal(partfunc_upper) / Decimal(partfunc_lower) * Decimal(pynonthermal.ionbalance.SAHA_CONST)
        ).ln()
        + Decimal("1.5") * Decimal(temperature).ln()
        - Decimal(ionpot_ev) / Decimal(temperature) / Decimal(pynonthermal.ionbalance.K_B)
    ).exp()
    if n_e is not None:
        # the ratio of the upper fraction to the lower fraction is K / n_e
        total = saha_factor + Decimal(n_e)
        return Decimal(n_e) / total, saha_factor / total
    assert n_elem is not None
    # The upper fraction x gives n_e = n (q + x) with the lowest charge q, and x n_e / (1 - x) = K. Thus
    # n x^2 + (n q + K) x - K = 0, with the positive solution x = 2 K / (b + s). Here b = n q + K and
    # s = sqrt(b^2 + 4 n K). The lower fraction is (n q + s - K) / (b + s). Each form below has no difference
    # of two almost equal terms.
    charge_density = Decimal(n_elem) * lowest_charge
    linear = charge_density + saha_factor
    root = (linear * linear + 4 * Decimal(n_elem) * saha_factor).sqrt()
    root_minus_saha_factor = (
        charge_density * charge_density + 2 * charge_density * saha_factor + 4 * Decimal(n_elem) * saha_factor
    ) / (root + saha_factor)
    return (charge_density + root_minus_saha_factor) / (linear + root), 2 * saha_factor / (linear + root)


def test_saha_ion_fractions_with_a_coefficient_below_the_range() -> None:
    # the coefficient of hydrogen at 150 K is about 5.75e-439, which is 0.0 as a double. The function gave
    # an ionised fraction of exactly 0.0, and the fraction is 7.58e-225.
    ionpot_ev = IONPOTS_EV[(1, 1)]
    assert pynonthermal.ionbalance.get_saha_factor(150.0, ionpot_ev, 2.0, 1.0) == 0.0
    fractions = pynonthermal.ionbalance.get_saha_ion_fractions(1, [1, 2], 150.0, n_elem=1e10, partfuncs=PARTFUNCS_H)
    assert math.isclose(fractions[2], 7.583182e-225, rel_tol=1e-6)
    assert math.isclose(fractions[2], get_exact_fractions(150.0, ionpot_ev, 2.0, 1.0, 0, n_elem=1e10)[1], rel_tol=1e-9)
    assert fractions[1] == 1.0

    # the same coefficient at a given free electron density
    fractions = pynonthermal.ionbalance.get_saha_ion_fractions(1, [1, 2], 150.0, n_e=1e-200, partfuncs=PARTFUNCS_H)
    assert math.isclose(fractions[2], 5.750465e-239, rel_tol=1e-6)
    assert math.isclose(fractions[2], get_exact_fractions(150.0, ionpot_ev, 2.0, 1.0, 0, n_e=1e-200)[1], rel_tol=1e-9)

    # a lowest stage with a charge: the free electron density is almost n_elem. The coefficient of O II at
    # 400 K is about 1.2e-423.
    ionpot_ev = IONPOTS_EV[(8, 2)]
    assert pynonthermal.ionbalance.get_saha_factor(400.0, ionpot_ev, 2.0, 2.0) == 0.0
    fractions = pynonthermal.ionbalance.get_saha_ion_fractions(
        8, [2, 3], 400.0, n_elem=1e-200, partfuncs={2: 2.0, 3: 2.0}
    )
    assert math.isclose(fractions[3], 1.203216e-223, rel_tol=1e-6)
    assert math.isclose(
        fractions[3], get_exact_fractions(400.0, ionpot_ev, 2.0, 2.0, 1, n_elem=1e-200)[1], rel_tol=1e-9
    )


def test_saha_ion_fractions_with_a_subnormal_coefficient() -> None:
    # between about 200.13 K and 209.9 K the coefficient of hydrogen is a subnormal double. At 200.14 K it has
    # one significant bit, and the function gave a fraction of 2.2228e-167, which is 39 % too large.
    ionpot_ev = IONPOTS_EV[(1, 1)]
    for temperature in (200.14, 201.0, 205.0, 209.0):
        assert 0.0 < pynonthermal.ionbalance.get_saha_factor(temperature, ionpot_ev, 2.0, 1.0) < sys.float_info.min
        fractions = pynonthermal.ionbalance.get_saha_ion_fractions(
            1, [1, 2], temperature, n_elem=1e10, partfuncs=PARTFUNCS_H
        )
        exact = get_exact_fractions(temperature, ionpot_ev, 2.0, 1.0, 0, n_elem=1e10)[1]
        assert math.isclose(fractions[2], exact, rel_tol=1e-9)
    fractions = pynonthermal.ionbalance.get_saha_ion_fractions(1, [1, 2], 200.14, n_elem=1e10, partfuncs=PARTFUNCS_H)
    assert math.isclose(fractions[2], 1.60156e-167, rel_tol=1e-5)


def test_saha_ion_fractions_at_an_extreme_element_density() -> None:
    # at 210 K the root find in doubles raised an error for n_elem above about 1.3e76 cm^-3 and below about
    # 2.5e-264 cm^-3. The root find in logarithms has no trial bracket that can underflow.
    ionpot_ev = IONPOTS_EV[(1, 1)]
    for n_elem in (1e-300, 1e-280, 1e100, 1e300):
        fractions = pynonthermal.ionbalance.get_saha_ion_fractions(
            1, [1, 2], 210.0, n_elem=n_elem, partfuncs=PARTFUNCS_H
        )
        exact = get_exact_fractions(210.0, ionpot_ev, 2.0, 1.0, 0, n_elem=n_elem)[1]
        assert math.isclose(fractions[2], exact, rel_tol=1e-9)
        assert math.isclose(sum(fractions.values()), 1.0, rel_tol=1e-12)


def test_saha_ion_fractions_with_a_coefficient_above_the_range() -> None:
    # at 1e200 K the coefficient of hydrogen is about 2.4e315, which is inf as a double. The function raised
    # an error about a ratio coefficient that is not finite. The neutral fraction is n_e / K.
    ionpot_ev = IONPOTS_EV[(1, 1)]
    assert pynonthermal.ionbalance.get_saha_factor(1e200, ionpot_ev, 2.0, 1.0) == math.inf
    for n_elem, n_e in ((1e10, None), (None, 1e10)):
        fractions = pynonthermal.ionbalance.get_saha_ion_fractions(
            1, [1, 2], 1e200, n_elem=n_elem, n_e=n_e, partfuncs=PARTFUNCS_H
        )
        assert fractions[2] == 1.0
        assert math.isclose(fractions[1], 4.14133e-306, rel_tol=1e-5)
        exact = get_exact_fractions(1e200, ionpot_ev, 2.0, 1.0, 0, n_elem=n_elem, n_e=n_e)[0]
        assert math.isclose(fractions[1], exact, rel_tol=1e-9)


def test_saha_ion_fractions_agree_with_the_root_find_in_doubles() -> None:
    # where each coefficient is a normal double, the fractions are those of solve_charge_neutral_n_e_ratios()
    # and get_ion_fractions(). Most chains have more than two stages, and some have a lowest stage with a
    # charge. Thus a wrong charge of a stage in the root find in logarithms gives different fractions.
    ionbalance = pynonthermal.ionbalance
    for (Z, stages), temperature, n_elem in itertools.product(
        ((8, [1, 2, 3]), (8, [2, 3, 4]), (26, [1, 2, 3, 4, 5]), (26, [3, 4, 5, 6]), (2, [1, 2, 3]), (2, [2, 3])),
        (3000.0, 6000.0, 12000.0, 1e5),
        (1e-5, 1e6, 1e10, 1e20),
    ):
        partfuncs = {ion_stage: 1.0 + 0.5 * ion_stage for ion_stage in stages}
        saha_factors = [
            ionbalance.get_saha_factor(
                temperature, IONPOTS_EV[(Z, ion_stage)], partfuncs[ion_stage], partfuncs[ion_stage + 1]
            )
            for ion_stage in stages[:-1]
        ]
        assert all(1e-250 < saha_factor < 1e250 for saha_factor in saha_factors)
        n_e = ionbalance.solve_charge_neutral_n_e_ratios(0.0, [(n_elem, stages[0], saha_factors)])
        fractions = ionbalance.get_saha_ion_fractions(Z, stages, temperature, n_elem=n_elem, partfuncs=partfuncs)
        for ion_stage, fraction_doubles in zip(stages, ionbalance.get_ion_fractions(saha_factors, n_e), strict=True):
            # math.isclose() has no absolute tolerance by default, so the test also compares the small
            # fractions. The smallest fraction here is about 1.9e-268.
            assert math.isclose(fractions[ion_stage], fraction_doubles, rel_tol=1e-11)


def test_charge_neutral_ln_n_e_is_a_root() -> None:
    # the lower bracket of the root find in logarithms comes from a bound and not from a search. If the
    # bound is wrong, the bisection converges to an end of the bracket, and that end is not a solution.
    ionbalance = pynonthermal.ionbalance
    rng = np.random.default_rng(161)
    for _ in range(300):
        ln_ratio_coeffs = rng.uniform(-60.0, 60.0, size=rng.integers(1, 7)).tolist()
        lowest_charge = int(rng.integers(0, 4))
        ln_n_elem = float(rng.uniform(-60.0, 60.0))
        ln_n_e = ionbalance._solve_charge_neutral_ln_n_e(ln_n_elem, lowest_charge, ln_ratio_coeffs)

        fractions = ionbalance.get_ion_fractions([math.exp(ln_c) for ln_c in ln_ratio_coeffs], math.exp(ln_n_e))
        mean_charge = sum((lowest_charge + index) * fraction for index, fraction in enumerate(fractions))
        assert math.isclose(math.exp(ln_n_elem) * mean_charge, math.exp(ln_n_e), rel_tol=1e-10)


def test_charge_neutral_ln_n_e_rejects_a_bad_logarithm() -> None:
    # get_saha_ion_fractions() gives no such argument. A nan residual makes each comparison of the bisection
    # False, so the root find gave a wrong result and no error.
    solve = pynonthermal.ionbalance._solve_charge_neutral_ln_n_e
    for ln_n_elem, lowest_charge, ln_ratio_coeffs in (
        (23.0, 0, [-math.inf]),
        (23.0, 0, [-math.inf, 5.0]),
        (23.0, 1, [-math.inf]),
        (23.0, 0, [10.0, math.nan]),
        (23.0, 0, [math.inf]),
        (23.0, 0, []),
        (math.nan, 0, [10.0]),
        (math.inf, 0, [10.0]),
    ):
        with pytest.raises(ValueError, match="must be finite"):
            solve(ln_n_elem, lowest_charge, ln_ratio_coeffs)
    # a logarithm of -inf after the first one is a coefficient of zero, so the stage above it is empty
    assert math.isclose(solve(23.0, 0, [5.0, -math.inf]), solve(23.0, 0, [5.0]), rel_tol=1e-12)


def test_saha_ion_fractions_at_the_limits_of_the_range() -> None:
    # each argument at the two ends of the range of double precision. A sum of two large logarithms of
    # opposite sign must not give nan, and the root find must not raise an error.
    temperatures = (5e-324, 1e-310, 1e-304, 1e-303, 1e-300, 1e-100, 1.0, 200.0, 1e4, 1e100, 1e300, 1.7e308)
    densities = (5e-324, 1e-308, 1e-300, 1e-100, 1.0, 1e10, 1e100, 1e300, 1.7e308)
    for (Z, stages), temperature, density, (partfunc_odd, partfunc_even) in itertools.product(
        ((1, [1, 2]), (8, [1, 2, 3]), (8, [3, 4, 5, 6]), (26, list(range(1, 28)))),
        temperatures,
        densities,
        ((1.0, 1.0), (1e-300, 1e300), (1e300, 1e-300)),
    ):
        partfuncs = {ion_stage: partfunc_odd if ion_stage % 2 else partfunc_even for ion_stage in stages}
        for n_elem, n_e in ((density, None), (None, density)):
            fractions = pynonthermal.ionbalance.get_saha_ion_fractions(
                Z, stages, temperature, n_elem=n_elem, n_e=n_e, partfuncs=partfuncs
            )
            assert all(0.0 <= fraction <= 1.0 for fraction in fractions.values())
            assert math.isclose(sum(fractions.values()), 1.0, rel_tol=1e-12)

    # at 1e-320 K the quotient chi / (k_B T) is above the range, so the coefficient is exactly zero. Then
    # each atom is in the lowest stage, which is neutral in the first chain and has a charge in the second.
    for stages, (n_elem, n_e) in itertools.product(([1, 2, 3], [2, 3, 4]), ((1e10, None), (None, 1e10))):
        fractions = pynonthermal.ionbalance.get_saha_ion_fractions(
            8, stages, 1e-320, n_elem=n_elem, n_e=n_e, partfuncs=dict.fromkeys(stages, 1.0)
        )
        assert fractions == {stages[0]: 1.0, stages[1]: 0.0, stages[2]: 0.0}


def test_saha_ion_fractions_reject_a_density_outside_the_range() -> None:
    # the function takes the logarithm of each density. Fraction(1, 10**400) is greater than zero, but it is
    # 0.0 as a float, and math.log() of 0.0 raises an error that names no argument. Decimal("1e400") is
    # finite, but it is inf as a float. Its logarithm is inf, which gave a fraction of 0.0 and no error. The
    # fraction of H II at 1e200 K and this n_e is 2.4e-85.
    get_fractions = pynonthermal.ionbalance.get_saha_ion_fractions
    outside_the_range: tuple[Any, ...] = (
        Fraction(1, 10**400),
        Decimal("1e-400"),
        Decimal("1e400"),
        Fraction(10**400),
    )
    for density in outside_the_range:
        with pytest.raises(ValueError, match="n_elem must be greater than zero and finite as a double precision"):
            get_fractions(1, [1, 2], 6000.0, n_elem=density, partfuncs=PARTFUNCS_H)
        with pytest.raises(ValueError, match="n_e must be greater than zero and finite as a double precision"):
            get_fractions(1, [1, 2], 1e200, n_e=density, partfuncs=PARTFUNCS_H)

    # the function does not call get_ion_fractions(), so it has its own check of n_e. A bool is an int in
    # Python, and math.log(True) is 0.0.
    for bad in (0.0, -1.0, math.nan, math.inf, True):
        with pytest.raises(ValueError, match="n_e must be greater than zero"):
            get_fractions(1, [1, 2], 6000.0, n_e=bad, partfuncs=PARTFUNCS_H)

    # below about 1e-303 K the coefficient of the lowest stage is exactly zero, and the function returns
    # before the root find. The check of n_elem must run before that return.
    assert get_fractions(8, [1, 2], 1e-320, n_elem=1e10, partfuncs={1: 1.0, 2: 1.0}) == {1: 1.0, 2: 0.0}
    for bad in (0.0, -1.0, math.nan, math.inf, True):
        with pytest.raises(ValueError, match="n_elem must be greater than zero"):
            get_fractions(8, [1, 2], 1e-320, n_elem=bad, partfuncs={1: 1.0, 2: 1.0})


def test_saha_ion_fractions_with_an_integer_density_above_the_range() -> None:
    # math.log() takes an int above the range of double precision, so 10**400 is a valid density. The
    # function raised an OverflowError for this n_elem, and the fractions are in the range.
    get_fractions = pynonthermal.ionbalance.get_saha_ion_fractions
    ionpot_ev = IONPOTS_EV[(1, 1)]
    fractions = get_fractions(1, [1, 2], 6000.0, n_elem=10**400, partfuncs=PARTFUNCS_H)
    assert math.isclose(fractions[2], 6.5156e-196, rel_tol=1e-4)
    exact = get_exact_fractions(6000.0, ionpot_ev, 2.0, 1.0, 0, n_elem=10**400)[1]
    assert math.isclose(fractions[2], exact, rel_tol=1e-9)
    # at 100 K the ionised fraction is below the range
    assert get_fractions(1, [1, 2], 100.0, n_elem=10**400, partfuncs=PARTFUNCS_H) == {1: 1.0, 2: 0.0}

    # the same density as n_e. At 6000 K the fraction of H II is below the range, and at 1e60 K it is in it.
    assert get_fractions(1, [1, 2], 6000.0, n_e=10**400, partfuncs=PARTFUNCS_H) == {1: 1.0, 2: 0.0}
    fractions = get_fractions(1, [1, 2], 1e60, n_e=10**400, partfuncs=PARTFUNCS_H)
    assert math.isclose(fractions[2], 2.41468e-295, rel_tol=1e-5)
    exact = get_exact_fractions(1e60, ionpot_ev, 2.0, 1.0, 0, n_e=10**400)[1]
    assert math.isclose(fractions[2], exact, rel_tol=1e-9)
