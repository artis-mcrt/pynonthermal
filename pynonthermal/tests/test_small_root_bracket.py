"""Check the charge-neutral root find for a free electron density near the lower limit of double precision."""

import math
import sys

import numpy as np
import pytest

import pynonthermal.ionbalance


def test_upper_bracket_is_the_root() -> None:
    # the upper bracket is the root, and the function returns it before the first trial. That trial is the
    # product 1e-270 * 1e-60, which is zero in double precision.
    assert pynonthermal.ionbalance.solve_charge_neutral_n_e(0.0, lambda _n_e: 1e-270, 0.0, 1e-270) == 1e-270


@pytest.mark.parametrize("root", [1e-280, 1e-300, 3e-308, sys.float_info.min])
def test_root_inside_a_bracket_with_a_first_trial_that_underflows(root: float) -> None:
    # the product 1e-270 * 1e-60 underflows to zero, so the first trial is the smallest normal double. The
    # root is between that double and the upper bracket, or it is that double.
    n_e = pynonthermal.ionbalance.solve_charge_neutral_n_e(0.0, lambda _n_e: root, 0.0, 1e-270)
    # math.isclose() has no absolute tolerance by default
    assert math.isclose(n_e, root, rel_tol=1e-9)


@pytest.mark.parametrize(("root", "n_e_upper"), [(1e-300, 1e10), (1e-305, 1.0), (3e-308, 1.0), (1e-280, 1e-210)])
def test_root_above_a_later_trial_that_underflows(root: float, n_e_upper: float) -> None:
    # the first product is a normal double, but a later product underflows to zero. The smallest normal
    # double is then the next trial.
    n_e = pynonthermal.ionbalance.solve_charge_neutral_n_e(0.0, lambda _n_e: root, 0.0, n_e_upper)
    assert math.isclose(n_e, root, rel_tol=1e-9)


def test_trace_element_with_a_later_trial_that_underflows() -> None:
    # an element that cannot ionise sets charge_density_max to 1e10, and a trace element of 1e-300 sets the root
    n_e = pynonthermal.ionbalance.solve_charge_neutral_n_e_ratios(0.0, [(1e10, 1, [0.0]), (1e-300, 1, [1e-3])])
    assert math.isclose(n_e, 1e-300, rel_tol=1e-9)


@pytest.mark.parametrize("n_e_upper", [1e-270, math.nextafter(sys.float_info.min, math.inf)])
def test_trial_that_is_the_root_comes_back_exactly(n_e_upper: float) -> None:
    # the first trial is the smallest normal double, and the charge density there is equal to the trial.
    # Without the equality test, the bisection in ln(n_e) gives a value near the trial. For the second upper
    # bracket, that value is above the bracket.
    root = sys.float_info.min
    assert pynonthermal.ionbalance.solve_charge_neutral_n_e(0.0, lambda _n_e: root, 0.0, n_e_upper) == root


@pytest.mark.parametrize("root", [1e-310, 2 * math.ulp(0.0), math.ulp(0.0)])
def test_subnormal_root_keeps_its_error(root: float) -> None:
    # the first trial is the smallest normal double, and the root is below it. The next product underflows
    # to zero. The last trial is not above the smallest normal double, so the function raises the error.
    with pytest.raises(ValueError, match="below the range of a double precision number"):
        pynonthermal.ionbalance.solve_charge_neutral_n_e(0.0, lambda _n_e: root, 0.0, 1e-270)


def test_subnormal_upper_bracket_keeps_its_error() -> None:
    # the upper bracket 1e-310 is below the smallest normal double, so that double is not a trial. The charge
    # density at that double is zero, but the root is not zero.
    with pytest.raises(ValueError, match="below the range of a double precision number"):
        pynonthermal.ionbalance.solve_charge_neutral_n_e_ratios(0.0, [(1e-310, 1, [1e-322])])


def test_subnormal_first_trial_brackets_a_subnormal_root() -> None:
    # the product 1e-250 * 1e-60 is the subnormal 1e-310, which is below the root. Thus the product stays the
    # first trial, and it brackets the root.
    n_e = pynonthermal.ionbalance.solve_charge_neutral_n_e(0.0, lambda _n_e: 1e-309, 0.0, 1e-250)
    assert math.isclose(n_e, 1e-309, rel_tol=1e-9)


@pytest.mark.parametrize("n_e_upper", [1e3, 1e-270])
@pytest.mark.parametrize("zero", [0.0, np.float32(0.0), np.float16(0.0)])
def test_no_charge_gives_the_zero_charge_error(zero: float, n_e_upper: float) -> None:
    # NumPy calculates and compares a float32 or float16 zero and a Python float in that type. In that type,
    # the trial 1e-57 is equal to the zero, and the residual at the upper bracket 1e-270 is zero. Thus the
    # function makes the value a Python float. The upper bracket 1e3 is below 65504, the maximum of float16.
    # NumPy gives an overflow warning for a float16 value and a larger bound.
    with pytest.raises(ValueError, match="free electron density is zero"):
        pynonthermal.ionbalance.solve_charge_neutral_n_e(0.0, lambda _n_e: zero, 0.0, n_e_upper)


def test_float32_charge_density_at_a_bound() -> None:
    # float32 rounds 0.1 up and 1e8 + 3 down, so each value is outside its bound in double precision. The
    # check of the bounds compares in float32, so the function gives the bound.
    solve = pynonthermal.ionbalance.solve_charge_neutral_n_e
    assert solve(0.0, lambda _n_e: np.float32(0.1), 0.0, 0.1) == 0.1  # ty: ignore[invalid-argument-type]
    assert solve(0.0, lambda _n_e: np.float32(1e8 + 3), 1e8 + 3, 1e8 + 3) == 1e8 + 3  # ty: ignore[invalid-argument-type]
    # a float32 model of one element with two stages. The root agrees to float32 precision.
    n_e = solve(0.0, lambda n_e: np.float32(0.1) * np.float32(1e6 / (1e6 + n_e)), 0.0, 0.1)  # ty: ignore[invalid-argument-type]
    assert math.isclose(n_e, 0.1 * 1e6 / (1e6 + 0.1), rel_tol=1e-6)


def test_charge_density_that_is_a_string_gives_an_error() -> None:
    # float() takes the string "5" as 5.0, so the check of the bounds runs before it
    with pytest.raises(TypeError, match="not supported between"):
        pynonthermal.ionbalance.solve_charge_neutral_n_e(0.0, lambda _n_e: "5", 0.0, 100.0)  # ty: ignore[invalid-argument-type]


def test_fully_ionised_plasma_gives_the_upper_bracket() -> None:
    # the ratio coefficient is much larger than n_elem, so the upper bracket is the root. The function returns
    # that value exactly, and not a value of the bisection near it.
    assert pynonthermal.ionbalance.solve_charge_neutral_n_e_ratios(0.0, [(1e8, 1, [1e25])]) == 1e8


def test_ordinary_root_does_not_change() -> None:
    # x^2 n / (1 - x) = K for one element with two stages
    n_elem, ratio_coeff = 1e8, 1e6
    n_e = pynonthermal.ionbalance.solve_charge_neutral_n_e_ratios(0.0, [(n_elem, 1, [ratio_coeff])])
    expected = 0.5 * (-ratio_coeff + math.sqrt(ratio_coeff**2 + 4.0 * ratio_coeff * n_elem))
    assert math.isclose(n_e, expected, rel_tol=1e-12)
