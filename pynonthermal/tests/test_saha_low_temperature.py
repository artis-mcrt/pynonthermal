"""Check the Saha ratio coefficient at the limits of the range of double precision."""

import math
import sys
from decimal import Decimal
from fractions import Fraction
from typing import Any

import numpy as np
import pytest

import pynonthermal.collion
import pynonthermal.ionbalance

# the NIST ionisation potential of hydrogen [eV], from the table that get_saha_ion_fractions() reads
IONPOT_H_EV = pynonthermal.collion.get_nist_ionisation_energies_ev()[(1, 1)]


def test_saha_factor_at_a_low_temperature() -> None:
    # exp(-chi / (k_B T)) is 4.5e-327 at 210 K, below the smallest double of 4.9e-324. The complete
    # coefficient is in the range, and the product of the factors gave zero.
    assert math.exp(-IONPOT_H_EV / pynonthermal.ionbalance.K_B / 210.0) == 0.0
    saha_factor = pynonthermal.ionbalance.get_saha_factor(210.0, IONPOT_H_EV, 2.0, 1.0)
    # math.isclose() has no absolute tolerance by default. pytest.approx() has one of 1e-12, which accepts zero.
    assert math.isclose(saha_factor, 3.2970e-308, rel_tol=1e-4)

    # the charge-neutral ionised fraction x of hydrogen satisfies x^2 n / (1 - x) = K, so x is sqrt(K / n)
    n_elem = 1e10
    fractions = pynonthermal.ionbalance.get_saha_ion_fractions(
        1, [1, 2], 210.0, n_elem=n_elem, partfuncs={1: 2.0, 2: 1.0}
    )
    # the quotient K / n is 3.3e-318, a subnormal double with few digits, so each factor has its own square root
    assert math.isclose(fractions[2], math.sqrt(saha_factor) / math.sqrt(n_elem), rel_tol=1e-10)
    assert math.isclose(fractions[2], 1.8158e-159, rel_tol=1e-4)
    assert fractions[1] == 1.0

    # at 205 K the coefficient is a subnormal double with about 8 significant digits. The fraction comes
    # from the logarithm of the coefficient, so it agrees with the square root of that double to 7 digits only.
    saha_factor = pynonthermal.ionbalance.get_saha_factor(205.0, IONPOT_H_EV, 2.0, 1.0)
    assert 0.0 < saha_factor < sys.float_info.min
    assert math.isclose(saha_factor, 3.489e-316, rel_tol=1e-3)
    fractions = pynonthermal.ionbalance.get_saha_ion_fractions(
        1, [1, 2], 205.0, n_elem=n_elem, partfuncs={1: 2.0, 2: 1.0}
    )
    assert math.isclose(fractions[2], math.sqrt(saha_factor) / math.sqrt(n_elem), rel_tol=1e-7)
    # the exact fraction, from a calculation with 50 decimal digits
    assert math.isclose(fractions[2], 1.86791598071e-163, rel_tol=1e-10)
    assert fractions[1] == 1.0


def test_saha_factor_agrees_with_the_product_of_its_factors() -> None:
    for temperature, ionpot_ev, partfunc_lower, partfunc_upper in (
        (6000.0, IONPOT_H_EV, 2.0, 1.0),
        (1000.0, 7.9024681, 25.0, 30.0),
        (1e5, 54.4177655, 2.0, 1.0),
    ):
        product = (
            2.0
            * partfunc_upper
            / partfunc_lower
            * pynonthermal.ionbalance.SAHA_CONST
            * math.pow(temperature, 1.5)
            * math.exp(-ionpot_ev / pynonthermal.ionbalance.K_B / temperature)
        )
        assert product > 0.0
        assert math.isclose(
            pynonthermal.ionbalance.get_saha_factor(temperature, ionpot_ev, partfunc_lower, partfunc_upper),
            product,
            rel_tol=1e-12,
        )


def test_saha_factor_below_the_range_is_zero() -> None:
    # at 100 K the coefficient of hydrogen is about 1e-667, so zero is the correct double. The ionised
    # fraction of the charge-neutral gas is about 3.4e-339, so zero is the correct double there also.
    assert pynonthermal.ionbalance.get_saha_factor(100.0, IONPOT_H_EV, 2.0, 1.0) == 0.0
    fractions = pynonthermal.ionbalance.get_saha_ion_fractions(
        1, [1, 2], 100.0, n_elem=1e10, partfuncs={1: 2.0, 2: 1.0}
    )
    assert fractions == {1: 1.0, 2: 0.0}


def test_saha_factor_with_a_partition_function_ratio_below_the_range() -> None:
    # the ratio 2 * 5e-324 / 1e100 is zero in double precision, and the complete coefficient is in the range
    saha_factor = pynonthermal.ionbalance.get_saha_factor(1e100, 1e-300, 1e100, 5e-324)
    expected_ln = (
        math.log(2.0)
        + math.log(5e-324)
        - math.log(1e100)
        + math.log(pynonthermal.ionbalance.SAHA_CONST)
        + 150.0 * math.log(10.0)
    )
    assert math.isclose(math.log(saha_factor), expected_ln, rel_tol=1e-12)
    assert math.isclose(saha_factor, 2.4e-258, rel_tol=0.05)


def test_saha_factor_with_a_quotient_of_the_potential_above_the_range() -> None:
    # chi / k_B is 2.3e308, above the largest double of 1.8e308, and chi / (k_B T) is 2.3
    assert math.isinf(2e304 / pynonthermal.ionbalance.K_B)
    saha_factor = pynonthermal.ionbalance.get_saha_factor(1e308, 2e304, 1e308, 5e-324)
    expected_ln = (
        math.log(2.0)
        + math.log(5e-324)
        - math.log(1e308)
        + math.log(pynonthermal.ionbalance.SAHA_CONST)
        + 462.0 * math.log(10.0)
        - 2e-4 / pynonthermal.ionbalance.K_B
    )
    assert math.isclose(math.log(saha_factor), expected_ln, rel_tol=1e-12)
    assert math.isclose(saha_factor, 2.34e-155, rel_tol=0.01)


def test_saha_factor_above_the_range_is_infinite() -> None:
    # at 1e200 K the coefficient is about 4.8e315, above the largest double. math.exp() raises an OverflowError
    # there, and the product of the factors gave inf.
    assert pynonthermal.ionbalance.get_saha_factor(1e200, 1.0, 1.0, 1.0) == math.inf
    # at 1e195 K the coefficient is about 1.5e308, below the largest double, and it stays finite
    assert 1e300 < pynonthermal.ionbalance.get_saha_factor(1e195, 1.0, 1.0, 1.0) < math.inf


def test_saha_factor_rejects_an_argument_outside_the_range_of_a_float() -> None:
    # Fraction(1, 10**400) is greater than zero, but it is 0.0 as a float. Then math.log() raised an error
    # that named no argument.
    small = Fraction(1, 10**400)
    with pytest.raises(ValueError, match="partfunc_upper must be greater than zero and finite as a double precision"):
        pynonthermal.ionbalance.get_saha_factor(1e4, 13.6, 2.0, small)  # ty: ignore[invalid-argument-type]
    # Decimal("1e400") is finite, but it is inf as a float. Two such partition functions gave nan.
    large = Decimal("1e400")
    with pytest.raises(ValueError, match="partfunc_lower must be greater than zero and finite as a double precision"):
        pynonthermal.ionbalance.get_saha_factor(6000.0, 13.6, large, large)  # ty: ignore[invalid-argument-type]

    # float() raises an OverflowError for an int or a Fraction above the range of a float. That error names
    # no argument, so the function gives the error of a value that is inf as a float.
    for position, name in enumerate(("temperature", "ionpot_ev", "partfunc_lower", "partfunc_upper")):
        for above_the_range in (10**400, Fraction(10**400)):
            arguments: list[Any] = [1e4, 13.6, 2.0, 1.0]
            arguments[position] = above_the_range
            with pytest.raises(ValueError, match=f"{name} must be greater than zero and finite as a double precision"):
                pynonthermal.ionbalance.get_saha_factor(*arguments)


def test_saha_factor_with_a_float16_ionisation_potential() -> None:
    # without the conversion to Python floats, NumPy changes the temperature 1e5 K to float16 inf in the
    # quotient with a float16 ionpot_ev. Then the coefficient is 4.8 times too large.
    ionpot_ev = np.float16(13.6)
    assert math.isclose(
        pynonthermal.ionbalance.get_saha_factor(1e5, ionpot_ev, 2.0, 1.0),  # ty: ignore[invalid-argument-type]
        pynonthermal.ionbalance.get_saha_factor(1e5, float(ionpot_ev), 2.0, 1.0),
        rel_tol=1e-12,
    )
