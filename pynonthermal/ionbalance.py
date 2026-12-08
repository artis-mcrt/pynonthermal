"""Ionisation balance helpers that do not depend on the Spencer-Fano solver.

Most functions here use the ratio coefficient c_i = n_{i+1} n_e / n_i [cm^-3] of two adjacent
ion stages i and i+1. The functions with the suffix _cuts use the cut coefficients below. The
Saha equation gives c_i from a temperature (get_saha_factor()).
A balance of non-thermal ionisation against recombination gives c_i = Gamma_i / alpha_{i+1},
with Gamma_i [s^-1] the ionisation rate coefficient of stage i and alpha_{i+1} [cm^3 s^-1] the
recombination rate coefficient of stage i+1. In both cases n_{i+1} / n_i = c_i / n_e, so the same
two functions give the ion fractions (get_ion_fractions()) and the charge-neutral free electron
density (solve_charge_neutral_n_e_ratios()). solve_charge_neutral_n_e() is the general root find
behind it, for any population model whose charge density divided by n_e decreases with n_e.

A multiple ionisation takes stage i to stage i+k with k > 1, and recombination still takes stage
i+1 to stage i. The ratio of two adjacent stages then depends on the stages below them, so a
single ratio coefficient is not sufficient. In a steady state, the net flux across the cut between
each pair of adjacent stages j and j+1 is zero:

    sum over i <= j of n_i * (sum over k > j - i of Gamma_{i,k}) = n_{j+1} n_e alpha_{j+1}

The cut coefficient C_{j,i} = (sum over k > j - i of Gamma_{i,k}) / alpha_{j+1} [cm^-3] then gives
n_{j+1} = (sum over i <= j of n_i C_{j,i}) / n_e. get_ion_fractions_cuts() and
solve_charge_neutral_n_e_cuts() use these coefficients. With single ionisation only, C_{j,j} is the
ratio coefficient c_j and every other C_{j,i} is zero.

The Saha equation describes a gas whose ionisation is thermal, which a gas with non-thermal
ionisation is not. SpencerFanoSolver.add_element() therefore has no Saha rule, and
get_saha_ion_fractions() gives the LTE populations of one element for a comparison with the
populations that the solver finds. It uses the logarithm of each Saha ratio coefficient, because
the coefficient at a low temperature is below the range of double precision.
"""

import math
import numbers
import sys
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import polars as pl

import pynonthermal
from pynonthermal.base import _check_ion
from pynonthermal.base import _is_bool
from pynonthermal.base import _is_integer
from pynonthermal.collion import _get_nist_ionisation_energies_ev_cached
from pynonthermal.constants import EV
from pynonthermal.constants import H
from pynonthermal.constants import K_B
from pynonthermal.constants import ME

# (2 pi m_e k_B / h^2)^(3/2) in cm^-3 K^-3/2, the thermal factor of the Saha equation. K_B is in
# eV/K, so EV converts it to erg/K to match ME [g] and H [erg s].
SAHA_CONST: float = math.pow(2.0 * math.pi * ME * (K_B * EV) / H**2, 1.5)

# the number of bisection steps in ln(n_e). Each step halves the bracket, so 100 steps take a
# bracket of 60 decades down to a relative width far below the double precision limit.
_N_BISECTION_STEPS: int = 100

# the factor between two trials of the lower bracket when no exact lower bound exists. Each trial is
# this fraction of the last trial, or of the upper bracket for the first trial. The trials fall until the
# residual is at least zero there. The populations are smooth in ln(n_e), so a wide bracket costs only
# steps.
_N_E_LOWER_BRACKET_FRACTION: float = 1e-60

# the lowest ln(n_e) of the root find of get_saha_ion_fractions(). The logarithm of the smallest double is
# about -744.4. The number density of the element is at least the smallest double. An ionised fraction that
# is not 0.0 as a double is above half of the smallest double. Thus ln(n_e) is above -1490 for such a
# fraction. Below this limit, each ionised fraction is 0.0.
_LN_N_E_SAHA_MIN: float = -1500.0


def get_saha_factor(temperature: float, ionpot_ev: float, partfunc_lower: float, partfunc_upper: float) -> float:
    """Get the Saha ratio coefficient n_{i+1} n_e / n_i [cm^-3] of two adjacent ion stages.

    The result is 2 (U_{i+1} / U_i) (2 pi m_e k_B T / h^2)^(3/2) exp(-chi_i / (k_B T)), where
    the factor 2 is the statistical weight of the free electron.

    The result is 0.0 below the range of double precision and math.inf above it. A subnormal result,
    below about 2.2e-308, has fewer significant digits than a normal double. get_saha_ion_fractions()
    uses the logarithm of the coefficient, so these limits do not apply to its fractions.

    temperature:
        the temperature in K
    ionpot_ev:
        the ionisation potential chi_i of the lower stage in eV
    partfunc_lower, partfunc_upper:
        the partition functions U_i and U_{i+1} of the lower and the upper stage
    """
    ln_saha_factor = _get_ln_saha_factor(temperature, ionpot_ev, partfunc_lower, partfunc_upper)
    try:
        return math.exp(ln_saha_factor)
    except OverflowError:
        # the coefficient is above the range of double precision, so it is infinite
        return math.inf


def _get_ln_saha_factor(temperature: float, ionpot_ev: float, partfunc_lower: float, partfunc_upper: float) -> float:
    # the logarithm of the Saha ratio coefficient of get_saha_factor(), after the checks of the arguments.
    # The result is -inf if chi / (k_B T) is above the range of double precision.
    if _is_bool(temperature) or not 0.0 < temperature < math.inf:
        msg = f"temperature must be greater than zero and finite but is {temperature}"
        raise ValueError(msg)
    if _is_bool(ionpot_ev) or not 0.0 < ionpot_ev < math.inf:
        msg = f"ionpot_ev must be greater than zero and finite but is {ionpot_ev}"
        raise ValueError(msg)
    if (
        _is_bool(partfunc_lower)
        or _is_bool(partfunc_upper)
        or not 0.0 < partfunc_lower < math.inf
        or not 0.0 < partfunc_upper < math.inf
    ):
        msg = f"partition functions must be greater than zero and finite but are {partfunc_lower}, {partfunc_upper}"
        raise ValueError(msg)
    # Python floats, because NumPy calculates in the type of a float16 or float32 argument. Then the sum below
    # loses precision, and a float16 ionpot_ev changes a temperature above 65504 K to inf.
    #
    # A positive value of another type can be 0.0 or inf as a float, for example Fraction(1, 10**400).
    # math.log() of 0.0 raises an error that names no argument, so each float has the check again. float()
    # raises an OverflowError for an int or a Fraction above the range, for example 10**400. Such a value
    # is inf here.
    floats: list[float] = []
    for name, value in (
        ("temperature", temperature),
        ("ionpot_ev", ionpot_ev),
        ("partfunc_lower", partfunc_lower),
        ("partfunc_upper", partfunc_upper),
    ):
        try:
            value_float = float(value)
        except OverflowError:
            value_float = math.inf
        if not 0.0 < value_float < math.inf:
            msg = f"{name} must be greater than zero and finite as a double precision number but is {value_float}"
            raise ValueError(msg)
        floats.append(value_float)
    temperature, ionpot_ev, partfunc_lower, partfunc_upper = floats

    # get_saha_factor() takes one exponential of the sum of the logarithms. At a low temperature, the Boltzmann
    # factor alone is below the range of double precision. The coefficient with the temperature factor can still
    # be in the range. For hydrogen at 210 K, the product of the factors gave zero, and the coefficient is
    # 3.297e-308. A coefficient below the range still gives zero there.
    #
    # The two partition functions also have one logarithm each, because their ratio alone can be outside the
    # range. The division by the temperature is first, because chi / k_B alone can be above the range.
    return (
        math.log(2.0)
        + math.log(partfunc_upper)
        - math.log(partfunc_lower)
        + math.log(SAHA_CONST)
        + 1.5 * math.log(temperature)
        - ionpot_ev / temperature / K_B
    )


def get_ion_fractions(ratio_coeffs: Sequence[float], n_e: float) -> list[float]:
    """Get the fractions of a contiguous chain of ion stages from the ratio coefficients.

    ratio_coeffs holds c_i = n_{i+1} n_e / n_i [cm^-3] for each pair of adjacent stages, so the
    chain has len(ratio_coeffs) + 1 stages. The calculation runs in log space, so very large
    and very small coefficients do not overflow. A coefficient of exactly zero makes every
    higher stage exactly zero.

    n_e:
        the free electron density in cm^-3
    """
    ln_n_e = _get_ln_density(n_e, "n_e")
    # a list, because the check and the sum below both read the coefficients. A second pass over an
    # iterator finds nothing, and then the result had one stage.
    ratio_coeffs = list(ratio_coeffs)
    _check_ratio_coeffs(ratio_coeffs)

    # a ratio coefficient is the only term of its cut (see get_ion_fractions_cuts())
    return _get_ion_fractions_ln_terms(
        [[(j, math.log(c))] if c > 0.0 else [] for j, c in enumerate(ratio_coeffs)], ln_n_e
    )


def _check_ratio_coeffs(ratio_coeffs: Sequence[float]) -> None:
    # every ratio coefficient n_{i+1} n_e / n_i must be at least zero and finite. The chained
    # comparison also rejects nan.
    for c in ratio_coeffs:
        if _is_bool(c) or not 0.0 <= c < math.inf:
            msg = f"ratio coefficients must be non-negative and finite but one is {c}"
            raise ValueError(msg)


def get_ion_fractions_cuts(cut_coeffs: Sequence[Sequence[float]], n_e: float) -> list[float]:
    """Get the fractions of a contiguous chain of ion stages from the cut coefficients.

    cut_coeffs[j] holds the cut coefficients C_{j,i} [cm^-3] for i = 0 to j (see the module
    docstring), so cut_coeffs[j] has j + 1 values and the chain has len(cut_coeffs) + 1 stages.
    The index 0 is the lowest stage of the chain. The calculation runs in log space, so very
    large and very small coefficients do not overflow. A stage is exactly zero when each term of
    the cut below it is zero or comes from a stage that is zero.

    With only the last value of each cut greater than zero, the result is that of
    get_ion_fractions() with those values as the ratio coefficients.

    n_e:
        the free electron density in cm^-3
    """
    ln_n_e = _get_ln_density(n_e, "n_e")

    return _get_ion_fractions_ln_terms(_get_ln_cut_terms(cut_coeffs), ln_n_e)


def _get_ln_cut_terms(cut_coeffs: Sequence[Sequence[float]]) -> list[list[tuple[int, float]]]:
    # check the cut coefficients of get_ion_fractions_cuts(), and get the terms of each cut that are
    # not zero, as (i, ln C_{j,i}). A root find calls _get_ion_fractions_ln_terms() many times with
    # the same terms, so it checks the coefficients and takes their logarithms only once.
    ln_cut_terms = []
    for j, cut_values in enumerate(cut_coeffs):
        # a list, because the checks and the logarithms below read the values two times
        cut = list(cut_values)
        if len(cut) != j + 1:
            msg = (
                f"cut_coeffs[{j}] must have {j + 1} values (one for each stage at or below the cut) but has {len(cut)}"
            )
            raise ValueError(msg)
        for c in cut:
            if _is_bool(c) or not 0.0 <= c < math.inf:
                msg = f"cut coefficients must be non-negative and finite but one is {c}"
                raise ValueError(msg)
        ln_cut_terms.append([(i, math.log(c)) for i, c in enumerate(cut) if c > 0.0])
    return ln_cut_terms


def _get_ion_fractions_ln_terms(ln_cut_terms: Sequence[Sequence[tuple[int, float]]], ln_n_e: float) -> list[float]:
    # the fractions of get_ion_fractions_cuts() from the terms of _get_ln_cut_terms() and ln(n_e). The
    # argument is the logarithm, because get_saha_ion_fractions() can find an n_e below the range of
    # double precision.
    # ln(n_i / n_1) for each stage, with -inf for a stage that no cut term reaches
    ln_relative = [0.0]
    for cut_terms in ln_cut_terms:
        terms = [ln_relative[i] + (ln_c - ln_n_e) for i, ln_c in cut_terms if ln_relative[i] > -math.inf]
        if not terms:
            ln_relative.append(-math.inf)
        elif len(terms) == 1:
            # the ratio chain of get_ion_fractions(), with no sum to take
            ln_relative.append(terms[0])
        else:
            ln_term_max = max(terms)
            ln_relative.append(ln_term_max + math.log(sum(math.exp(term - ln_term_max) for term in terms)))

    ln_max = max(ln_relative)
    relative = [math.exp(ln_n - ln_max) if ln_n > -math.inf else 0.0 for ln_n in ln_relative]
    total = sum(relative)

    return [value / total for value in relative]


def solve_charge_neutral_n_e(
    n_e_fixed: float, charge_density: Callable[[float], float], charge_density_min: float, charge_density_max: float
) -> float:
    """Get the free electron density [cm^-3] that makes the plasma charge neutral.

    The result n_e satisfies n_e = n_e_fixed + charge_density(n_e). A bisection in ln(n_e) finds
    it. The function works for any population model whose charge density divided by n_e decreases
    with the free electron density. Then the residual n_e_fixed + charge_density(n_e) - n_e changes
    sign only once. A charge density that does not increase with n_e satisfies this condition, for
    example the ratio coefficients of solve_charge_neutral_n_e_ratios() or a collisional-radiative
    model. If the condition is not true, the residual can change sign more than once, and the
    bisection gives one of the solutions.

    n_e_fixed:
        the free electron density [cm^-3] from ions whose populations are fixed
    charge_density:
        a function of the free electron density n_e [cm^-3] that gives the electrons [cm^-3] from
        the ion charges of the modelled populations at that n_e. charge_density(n_e) / n_e must
        decrease with n_e, so that the solution is unique.
    charge_density_min:
        a lower bound of charge_density(n_e) at every n_e, for example the charge of the lowest ion
        stage of every element. Zero if no positive bound exists.
    charge_density_max:
        an upper bound of charge_density(n_e) at every n_e, for example the charge of the highest
        ion stage of every element
    """
    if _is_bool(n_e_fixed) or not 0.0 <= n_e_fixed < math.inf:
        msg = f"n_e_fixed must be non-negative and finite but is {n_e_fixed}"
        raise ValueError(msg)
    if (
        _is_bool(charge_density_min)
        or _is_bool(charge_density_max)
        or not 0.0 <= charge_density_min <= charge_density_max < math.inf
    ):
        msg = (
            "the bounds of the charge density must satisfy 0 <= charge_density_min <= charge_density_max and be"
            f" finite but are {charge_density_min} and {charge_density_max}"
        )
        raise ValueError(msg)
    # Python floats, because a numpy float16 argument overflows in the bracket below
    n_e_fixed, charge_density_min, charge_density_max = (
        float(n_e_fixed),
        float(charge_density_min),
        float(charge_density_max),
    )

    n_e_lower = n_e_fixed + charge_density_min
    n_e_upper = n_e_fixed + charge_density_max
    if n_e_upper <= 0.0:
        msg = (
            "no modelled population has an ionised stage and no fixed ion is ionised, so the free electron"
            " density is zero"
        )
        raise ValueError(msg)

    def checked_charge_density(n_e: float) -> float:
        # the bisection needs the bounds of the charge density. A value outside them, or nan, gave a
        # wrong root with no error. The tolerance allows the rounding of a sum of fractions.
        value = charge_density(n_e)
        if not charge_density_min * (1.0 - 1e-12) <= value <= charge_density_max * (1.0 + 1e-12):
            msg = (
                f"charge_density({n_e}) is {value}, which is not between charge_density_min"
                f" ({charge_density_min}) and charge_density_max ({charge_density_max})"
            )
            raise ValueError(msg)
        # the check runs before float(), which takes a string as a number. The result is a Python float,
        # because NumPy calculates and compares a float32 value and a Python float in float32.
        return float(value)

    def residual(n_e: float) -> float:
        return n_e_fixed + checked_charge_density(n_e) - n_e

    # the residual divided by n_e falls with n_e, so the residual changes sign once. It is at most
    # zero at the upper bracket.
    if n_e_lower > 0.0:
        # the lower bracket is exact: the charge density is at least charge_density_min, so the residual
        # there is at least zero. Zero means that the populations sit at the bound, and then the lower
        # bracket is the solution.
        if residual(n_e_lower) <= 0.0:
            return n_e_lower
    else:
        # no exact positive lower bound. The residual is at most zero at the upper bracket, within the
        # tolerance of the check. A residual of at least zero there means that the upper bracket is the
        # solution. No lower bracket is necessary then.
        if residual(n_e_upper) >= 0.0:
            return n_e_upper
        # As n_e falls, each population moves to the highest stage that it can reach. Thus the charge
        # density tends to a positive constant, and the residual turns positive at a small enough n_e. The
        # exception is a charge density that is zero everywhere.
        n_e_lower = n_e_upper
        while True:
            # here n_e_lower is the last trial, or the upper bracket before the first trial
            n_e_trial = n_e_lower * _N_E_LOWER_BRACKET_FRACTION
            # A product that underflows to zero becomes the smallest normal double, if n_e_lower is above
            # that double. Thus a trial can bracket each solution down to that double. A subnormal
            # product stays a trial, because it can bracket a subnormal solution. The bisection in ln(n_e)
            # gives such a solution with less precision.
            if n_e_trial == 0.0 and n_e_lower > sys.float_info.min:
                n_e_trial = sys.float_info.min
            n_e_lower = n_e_trial
            # the check runs before the charge density, which needs a positive n_e
            if n_e_lower == 0.0:
                msg = "the charge-neutral free electron density is below the range of a double precision number"
                raise ValueError(msg)
            charge_density_lower = checked_charge_density(n_e_lower)
            # equality means that the trial is the solution
            if charge_density_lower == n_e_lower:
                return n_e_lower
            if charge_density_lower > n_e_lower:
                break
            if charge_density_lower <= 0.0:
                msg = "the charge density is zero and no fixed ion is ionised, so the free electron density is zero"
                raise ValueError(msg)

    ln_lower = math.log(n_e_lower)
    ln_upper = math.log(n_e_upper)
    for _ in range(_N_BISECTION_STEPS):
        ln_mid = 0.5 * (ln_lower + ln_upper)
        if residual(math.exp(ln_mid)) > 0.0:
            ln_lower = ln_mid
        else:
            ln_upper = ln_mid
        # a relative width, because the logarithms reach +-700 in the wide bracket below, where
        # the spacing of a double is 1e-13 and an absolute test of 1e-15 never becomes true
        if ln_upper - ln_lower < 1e-15 * max(1.0, abs(ln_upper)):
            break

    return math.exp(0.5 * (ln_lower + ln_upper))


def solve_charge_neutral_n_e_ratios(n_e_fixed: float, elements: Sequence[tuple[float, int, Sequence[float]]]) -> float:
    """Get the charge-neutral free electron density [cm^-3] for elements with ratio coefficients.

    This calls solve_charge_neutral_n_e_cuts() with the ratio coefficient of each pair of adjacent
    stages as the only term of its cut. The ion fractions are then those of get_ion_fractions(). The
    mean charge of every element decreases with n_e, so the solution is unique.

    n_e_fixed:
        the free electron density [cm^-3] from ions whose populations are fixed
    elements:
        one tuple (n_elem, lowest_stage, ratio_coeffs) per element: the element number density
        [cm^-3], the lowest ion stage of its chain, and the ratio coefficients
        n_{i+1} n_e / n_i [cm^-3] of each pair of adjacent stages. The chain has one stage more
        than ratio coefficients.
    """
    # the ratio coefficients are checked here, so that a bad value gives a message about ratio
    # coefficients and not about the cut coefficients of the call below
    chains = [(n_elem, lowest_stage, list(ratio_coeffs)) for n_elem, lowest_stage, ratio_coeffs in elements]
    for _, _, ratio_coeffs in chains:
        _check_ratio_coeffs(ratio_coeffs)
    return solve_charge_neutral_n_e_cuts(
        n_e_fixed,
        [
            (n_elem, lowest_stage, [[0.0] * j + [c] for j, c in enumerate(ratio_coeffs)])
            for n_elem, lowest_stage, ratio_coeffs in chains
        ],
    )


def solve_charge_neutral_n_e_cuts(
    n_e_fixed: float, elements: Sequence[tuple[float, int, Sequence[Sequence[float]]]]
) -> float:
    """Get the charge-neutral free electron density [cm^-3] for elements with cut coefficients.

    This calls solve_charge_neutral_n_e() with the ion fractions of each element from
    get_ion_fractions_cuts() at n_e. With a multiple ionisation, the mean charge of an element
    can increase with n_e. The solution is unique if the mean charge divided by n_e decreases with
    n_e. A test of random rate coefficients finds this condition true for chains of up to 6 stages,
    with every jump size. A jump of more than about 13 stages, together with very different
    recombination rate coefficients, can give more than one solution. Then the bisection gives one
    of them.

    n_e_fixed:
        the free electron density [cm^-3] from ions whose populations are fixed
    elements:
        one tuple (n_elem, lowest_stage, cut_coeffs) per element: the element number density
        [cm^-3], the lowest ion stage of its chain, and the cut coefficients C_{j,i} [cm^-3] of
        get_ion_fractions_cuts(). The chain has one stage more than cuts.
    """
    charge_density_min = 0.0
    charge_density_max = 0.0
    # (n_elem, lowest_stage, the cut terms of _get_ln_cut_terms()) of each element
    chains = []
    for n_elem, lowest_stage, cut_coeffs in elements:
        if _is_bool(n_elem) or not 0.0 < n_elem < math.inf:
            msg = f"n_elem must be greater than zero and finite but is {n_elem}"
            raise ValueError(msg)
        if not _is_integer(lowest_stage) or lowest_stage < 1:
            msg = f"the lowest ion stage must be an integer of at least 1 but is {lowest_stage!r}"
            raise ValueError(msg)
        # Use Python scalars before arithmetic. A NumPy float16 can overflow in the charge bounds.
        density = float(n_elem)
        lowest_charge = int(lowest_stage) - 1
        # every stage is at least as charged as the lowest one and at most as the highest one
        charge_density_min += lowest_charge * density
        charge_density_max += (lowest_charge + len(cut_coeffs)) * density
        chains.append((density, lowest_charge + 1, _get_ln_cut_terms(cut_coeffs)))

    def charge_density(n_e: float) -> float:
        # the free electron density that the ion charges of the elements give at n_e
        total = 0.0
        for n_elem, lowest_stage, ln_cut_terms in chains:
            fractions = _get_ion_fractions_ln_terms(ln_cut_terms, math.log(n_e))
            total += n_elem * sum((lowest_stage - 1 + index) * frac for index, frac in enumerate(fractions))
        return total

    return solve_charge_neutral_n_e(n_e_fixed, charge_density, charge_density_min, charge_density_max)


def _solve_charge_neutral_ln_n_e(ln_n_elem: float, lowest_charge: int, ln_ratio_coeffs: Sequence[float]) -> float:
    # the logarithm of the charge-neutral free electron density [cm^-3] of one element, with no other source of
    # free electrons. ln_n_elem is the logarithm of the number density of the element [cm^-3]. lowest_charge
    # is the charge of the lowest stage. ln_ratio_coeffs holds the logarithm of each ratio coefficient of
    # get_ion_fractions(). A logarithm of -inf after the first one is a coefficient of zero.
    #
    # solve_charge_neutral_n_e() has the same equation with doubles for n_e and for the charge density. Here
    # each quantity is a logarithm, so a coefficient, a fraction, or n_e outside the range of double precision
    # causes no error. The result is at least _LN_N_E_SAHA_MIN.

    # A first coefficient of zero gives no free electron from a neutral lowest stage, so the equation has no
    # solution. A nan residual makes each comparison of the bisection False, which gives a wrong result and
    # no error. get_saha_ion_fractions() gives no such argument.
    if (
        not math.isfinite(ln_n_elem)
        or not ln_ratio_coeffs
        or not math.isfinite(ln_ratio_coeffs[0])
        or any(math.isnan(ln_c) or ln_c == math.inf for ln_c in ln_ratio_coeffs)
    ):
        msg = (
            "ln_n_elem and the first logarithm of ln_ratio_coeffs must be finite, and each other logarithm must"
            f" be finite or -inf, but they are {ln_n_elem} and {list(ln_ratio_coeffs)}"
        )
        raise ValueError(msg)

    def residual(ln_n_e: float) -> float:
        # ln(n_elem) + ln(mean charge) - ln(n_e), which decreases with ln(n_e) and is zero at the solution

        # ln(n_i / n_lowest) for each stage, as in _get_ion_fractions_ln_terms()
        ln_relative: list[float] = [0.0]
        for ln_c in ln_ratio_coeffs:
            ln_relative.append(ln_relative[-1] + (ln_c - ln_n_e))
        ln_max = max(ln_relative)
        ln_total = ln_max + math.log(sum(math.exp(value - ln_max) for value in ln_relative))
        # the sum over the stages with a charge has its own largest term. In a gas that is almost neutral,
        # each of these terms is below the range of double precision relative to the neutral stage.
        ln_charged = [
            (lowest_charge + index, value) for index, value in enumerate(ln_relative) if lowest_charge + index > 0
        ]
        ln_charged_max = max(value for _, value in ln_charged)
        ln_charge = ln_charged_max + math.log(
            sum(charge * math.exp(value - ln_charged_max) for charge, value in ln_charged)
        )
        return ln_n_elem + ln_charge - ln_total - ln_n_e

    # the mean charge is at most the charge of the highest stage, so the residual is at most zero here
    ln_upper = ln_n_elem + math.log(lowest_charge + len(ln_ratio_coeffs))
    # At an ln(n_e) that is at most each finite ln c_i, no stage has a larger population than the highest
    # stage that the coefficients reach. The mean charge is then at least 1/2. With ln(n_e) also at most
    # ln(n_elem / 2), the residual is at least zero. Thus this lower bracket needs no search.
    ln_lower = max(
        _LN_N_E_SAHA_MIN, min(ln_n_elem - math.log(2.0), *(ln_c for ln_c in ln_ratio_coeffs if ln_c > -math.inf))
    )
    if residual(ln_lower) <= 0.0:
        # the solution is the lower bracket, or it is below _LN_N_E_SAHA_MIN
        return ln_lower

    for _ in range(_N_BISECTION_STEPS):
        ln_mid = 0.5 * (ln_lower + ln_upper)
        if residual(ln_mid) > 0.0:
            ln_lower = ln_mid
        else:
            ln_upper = ln_mid
        # a relative width, as in solve_charge_neutral_n_e()
        if ln_upper - ln_lower < 1e-15 * max(1.0, abs(ln_upper)):
            break

    return 0.5 * (ln_lower + ln_upper)


def _get_ln_density(density: float, name: str) -> float:
    # the logarithm of a number density, n_e or n_elem, after its checks. name is the name of the argument
    # in the error. The chained comparison also rejects nan.
    if _is_bool(density) or not 0.0 < density < math.inf:
        msg = f"{name} must be greater than zero and finite but is {density}"
        raise ValueError(msg)
    # math.log() takes an int above the range of double precision, for example 10**400, so such a density is
    # valid. A value of another type can be 0.0 or inf as a float, for example Fraction(1, 10**400). Then
    # math.log() raises an error that names no argument, or it gives inf, which gives a wrong fraction.
    try:
        ln_density = math.log(density)
    except (ValueError, OverflowError):
        ln_density = math.inf
    if not math.isfinite(ln_density):
        msg = f"{name} must be greater than zero and finite as a double precision number but is {density}"
        raise ValueError(msg)
    return ln_density


def _get_lte_boltzmann_weights(
    levels: pl.DataFrame, temperature: float, Z: int, ion_stage: int
) -> npt.NDArray[np.float64]:
    # the Boltzmann weights g exp(-E / (k_B T)) of the levels of one ion, in the order of the rows of
    # levels. Their sum is the LTE partition function. Each weight must be finite and at least zero,
    # and the sum must be greater than zero. Else the population fraction of a level is nan or
    # negative. Level energies on an absolute scale, a nan energy, or a negative g give such weights.
    #
    # Polars multiplies by 1 / T, which is inf below about 5.6e-309 K. The exponent of a level with an energy
    # of zero is then 0 * inf = nan. The weight of such a level is g at each temperature, so it does not use
    # the exponent.
    weights = (
        levels.select(
            pl.when(pl.col("energy_ev") == 0.0)
            .then(pl.col("g"))
            .otherwise(pl.col("g") * (-pl.col("energy_ev") / K_B / temperature).exp())
        )
        .to_series()
        .to_numpy()
        .astype(np.float64)
    )
    partfunc = float(weights.sum())
    if not (np.isfinite(weights).all() and (weights >= 0.0).all() and 0.0 < partfunc < math.inf):
        msg = (
            f"the levels of Z={Z} ion_stage {ion_stage} give no valid LTE populations at {temperature} K."
            f" The partition function is {partfunc}, and each level weight g exp(-E / (k_B T)) must be finite"
            " and at least zero. Check the energies and the statistical weights g of the levels."
        )
        raise ValueError(msg)
    return weights


def get_saha_ion_fractions(
    Z: int,
    ion_stages: Sequence[int],
    temperature: float,
    *,
    n_e: float | None = None,
    n_elem: float | None = None,
    partfuncs: Mapping[int, float] | None = None,
    adata_polars: pl.DataFrame | None = None,
) -> dict[int, float]:
    """Get the LTE ion fractions of one element from the Saha equation, keyed by ion stage.

    This is a comparison case for the populations that SpencerFanoSolver finds: the Saha equation
    describes a gas whose ionisation is thermal, so it says what the same gas would do without the
    non-thermal ionisation. For each pair of adjacent stages,
    n_{i+1} n_e / n_i = 2 (U_{i+1} / U_i) (2 pi m_e k_B T / h^2)^(3/2) exp(-chi_i / (k_B T)), with
    the ionisation potentials chi_i from the NIST table.

    Give either n_e, which fixes the free electron density (the comparison at the density of a
    solution), or n_elem, which finds the charge-neutral density of this element alone (the LTE
    state of the gas).

    The calculation uses the logarithm of each ratio coefficient and of the free electron density.
    Thus a fraction in the range of double precision is correct where the coefficient or the
    charge-neutral free electron density is outside that range. A fraction below the range is 0.0.

    Z:
        the atomic number
    ion_stages:
        at least two contiguous ion stages between 1 and Z + 1
    temperature:
        the temperature in K
    n_e:
        the free electron density in cm^-3
    n_elem:
        the number density of the element in cm^-3, summed over the stages. The free electron
        density then comes from charge neutrality, with no other element in the gas.
    partfuncs:
        partition functions keyed by ion stage. A stage without an entry gets the LTE partition
        function at the temperature from the level data, or 1 for the bare nucleus. A ValueError
        names a stage that has neither.
    adata_polars:
        a levels table to use instead of the internal database, in the format that
        artistools.atomic.get_levels() returns. This function reads only the levels, so a table
        without transitions works here but not in SpencerFanoSolver.set_atomic_data()
    """
    if (n_e is None) == (n_elem is None):
        msg = "give either n_e (the fractions at that free electron density) or n_elem (charge neutrality), not both"
        raise ValueError(msg)
    # the check of n_elem is here, because the function returns before the root find for a coefficient of
    # zero. A bad density must not give plausible fractions.
    ln_n_elem = None if n_elem is None else _get_ln_density(n_elem, "n_elem")
    if not _is_integer(Z) or Z < 1:
        msg = f"Z must be an integer of at least 1 but is {Z!r}"
        raise ValueError(msg)
    Z = int(Z)
    # the chained comparison also rejects nan. _get_ln_saha_factor() checks it too, but the LTE
    # partition function of a bad temperature is nan, whose message names the wrong fault.
    if _is_bool(temperature) or not 0.0 < temperature < math.inf:
        msg = f"temperature must be greater than zero and finite but is {temperature}"
        raise ValueError(msg)
    # every stage is checked as an ion identity, so a non-integer stage raises and is not truncated
    stages = tuple(_check_ion(Z, ion_stage)[1] for ion_stage in ion_stages)
    if len(stages) < 2 or list(stages) != list(range(stages[0], stages[-1] + 1)):
        msg = f"the ion stages of Z={Z} must be at least two contiguous stages but are {list(stages)}"
        raise ValueError(msg)
    if partfuncs is not None:
        # a partition function for a stage outside the chain is most likely a mistake in the keys
        stages_outside_chain = sorted(ion_stage for ion_stage in partfuncs if ion_stage not in stages)
        if stages_outside_chain:
            msg = f"partfuncs has ion stages {stages_outside_chain} that are not in the chain {list(stages)} of Z={Z}"
            raise ValueError(msg)

    partfunc_of_stage: dict[int, float] = {}
    for ion_stage in stages:
        if partfuncs is not None and ion_stage in partfuncs:
            partfunc_given = partfuncs[ion_stage]
            # the check runs before float(), which takes True as 1.0 and the string "9" as 9.0
            if _is_bool(partfunc_given) or not isinstance(partfunc_given, numbers.Real):
                msg = (
                    f"the partition function of Z={Z} ion_stage {ion_stage} in partfuncs must be a number but is"
                    f" {partfunc_given!r}"
                )
                raise ValueError(msg)
            try:
                partfunc = float(partfunc_given)
            except OverflowError:
                # an int or a Fraction above the range of a float. The check below raises the error for inf.
                partfunc = math.inf
        elif ion_stage == Z + 1:
            # a bare nucleus has one state
            partfunc = 1.0
        else:
            if adata_polars is None:
                # the internal database, read once and only for a stage that needs it. The import is
                # here, because artistools takes most of the import time of the package.
                import artistools as at  # noqa: PLC0415

                adata_polars = at.atomic.get_levels(pynonthermal.DATADIR / "artis_files", quiet=True)
            ion = adata_polars.filter(pl.col("Z") == Z).filter(pl.col("ion_stage") == ion_stage)
            if ion.is_empty():
                ions_with_levels = sorted(adata_polars.select("Z", "ion_stage").unique().iter_rows())
                msg = (
                    f"No level data for Z={Z} ion_stage {ion_stage} to calculate a partition function."
                    f" The level table has the ions {ions_with_levels} as (Z, ion_stage) pairs."
                    " Give it in partfuncs or supply a level table in adata_polars."
                )
                raise ValueError(msg)
            partfunc = float(_get_lte_boltzmann_weights(ion["levels"].item(), temperature, Z, ion_stage).sum())
        if not 0.0 < partfunc < math.inf:
            msg = f"the partition function of Z={Z} ion_stage {ion_stage} must be greater than zero but is {partfunc}"
            raise ValueError(msg)
        partfunc_of_stage[ion_stage] = partfunc

    ionpots_ev = _get_nist_ionisation_energies_ev_cached()
    # the logarithm of each Saha ratio coefficient. The coefficient itself can be outside the range of double
    # precision where a fraction is in the range. For example, the coefficient of hydrogen at 150 K is about
    # 5.75e-439, and the ionised fraction at n_elem = 1e10 cm^-3 is 7.58e-225.
    ln_saha_factors = []
    for ion_stage in stages[:-1]:
        ionpot_ev = ionpots_ev.get((Z, ion_stage))
        if ionpot_ev is None:
            msg = f"No NIST ionisation energy for Z={Z} ion_stage {ion_stage}"
            raise ValueError(msg)
        ln_saha_factors.append(
            _get_ln_saha_factor(temperature, ionpot_ev, partfunc_of_stage[ion_stage], partfunc_of_stage[ion_stage + 1])
        )

    if n_e is None:
        assert ln_n_elem is not None
        if ln_saha_factors[0] == -math.inf:
            # the Saha ratio coefficient of the lowest stage is exactly zero, so each atom is in the lowest
            # stage. If that stage is neutral, the free electron density is zero, and the equation of the
            # root find has no solution.
            return {ion_stage: 1.0 if index == 0 else 0.0 for index, ion_stage in enumerate(stages)}
        ln_n_e = _solve_charge_neutral_ln_n_e(ln_n_elem, stages[0] - 1, ln_saha_factors)
    else:
        # this function does not call get_ion_fractions(), which has the same check of n_e
        ln_n_e = _get_ln_density(n_e, "n_e")

    # a ratio coefficient is the only term of its cut, and a coefficient of zero gives no term
    ln_cut_terms = [[(j, ln_c)] if ln_c > -math.inf else [] for j, ln_c in enumerate(ln_saha_factors)]
    return dict(zip(stages, _get_ion_fractions_ln_terms(ln_cut_terms, ln_n_e), strict=True))
