"""The Spencer-Fano solver.

The comments and the docstrings of this module cite these publications by their labels:

- KF92: Kozma & Fransson 1992, ApJ, 390, 602-621, doi:10.1086/171311
- SF54: Spencer & Fano 1954, Phys. Rev., 93, 1172-1181, doi:10.1103/PhysRev.93.1172
- LHD12: Li, Hillier & Dessart 2012, MNRAS, 426, 1671-1686, doi:10.1111/j.1365-2966.2012.21198.x
- M72: Mewe 1972, A&A, 20, 215-221, ADS 1972A&A....20..215M (the journal gave no DOI)
- VR62: van Regemorter 1962, ApJ, 136, 906-915, doi:10.1086/147445
- S20: Shingles et al. 2020, MNRAS, 492, 2029-2043, doi:10.1093/mnras/stz3412
- KM93: Kaastra & Mewe 1993, A&AS, 97, 443-482, ADS 1993A&AS...97..443K (the journal gave no DOI)
"""

from __future__ import annotations

import dataclasses
import functools
import math
import types
import typing as t
import warnings
from collections.abc import Callable
from collections.abc import Collection
from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl

import pynonthermal
from pynonthermal.axelrod import get_shell_configs
from pynonthermal.axelrod import get_workfn_ev
from pynonthermal.axelrod import LOTZ_A_CM2_EV2
from pynonthermal.base import _check_bool
from pynonthermal.base import _check_ion
from pynonthermal.base import _get_lossvec
from pynonthermal.base import _get_n_e_limit
from pynonthermal.base import _is_bool
from pynonthermal.base import _is_integer
from pynonthermal.base import _warn
from pynonthermal.base import CrossSectionFunc
from pynonthermal.base import electronlossfunction
from pynonthermal.base import get_betasq
from pynonthermal.base import get_xs_on_grid
from pynonthermal.base import get_Zbar
from pynonthermal.collion import _get_nist_ionisation_energies_ev_cached
from pynonthermal.collion import _resolve_auger_electron_energy_ev
from pynonthermal.collion import IonisationChannel
from pynonthermal.constants import CLIGHT
from pynonthermal.excitation import ExcitationTransition
from pynonthermal.ionbalance import _get_lte_boltzmann_weights
from pynonthermal.ionbalance import get_ion_fractions_cuts
from pynonthermal.ionbalance import solve_charge_neutral_n_e_cuts

if t.TYPE_CHECKING:
    import matplotlib.axes as mplax
else:

    class _LazyMatplotlibAxes:
        # the name mplax of the annotations of the plot methods, for the tools that evaluate the
        # annotations at runtime, for example typing.get_type_hints(). An attribute imports
        # matplotlib.axes, so the import of the package does not import matplotlib.
        def __getattr__(self, name: str) -> t.Any:
            import matplotlib.axes  # noqa: PLC0415

            return getattr(matplotlib.axes, name)

    mplax = _LazyMatplotlibAxes()

# The weight of the new value when the ionisation balance mixes the ionisation rate coefficients in log
# space. For one pair of stages, the fixed-point map ln(c_new) = F(ln(c)) of the ratio coefficient
# c = Gamma / alpha has a slope between -1/2 (the balanced element gives the electrons and heating
# takes most of the energy, so Gamma is proportional to 1 / n_e and n_e to sqrt(c)) and 0 (fixed ions
# give the electrons, or ionisation takes most of the energy). A weight of 2/3 gives a contraction
# ratio of at most 1/3 over that range. The unmixed iteration alternates with a ratio of up to 1/2.
# The slope can also be near +1: a free electron density far below the ion charges makes the ions take
# most of the energy. The mixing alone then converges slowly, so Anderson acceleration (below) speeds it.
BALANCE_MIXING_WEIGHT: float = 2.0 / 3.0

# The maximum number of iterations of the ionisation balance in solve(). With the acceleration below,
# a case that needs more than a few tens of iterations has a problem that more iterations would not
# fix, so solve() raises a RuntimeError instead. If the reduced steps bring the free electron density to the
# limit of the loss function, solve() raises a ValueError (see BALANCE_N_E_LIMIT_RTOL).
BALANCE_MAXITER: int = 100

# Anderson acceleration of the fixed-point map in ln(rate coefficient): Walker, H. F., & Ni, P. (2011),
# SIAM Journal on Numerical Analysis, 49, 1715-1735, doi:10.1137/10078356X. The depth is the number of
# earlier iterations in the least-squares fit. The step limit [natural log units] stops a poor fit from a
# jump of many decades. Without the acceleration, an override_n_e() far below the ion charges needed more
# than 100 iterations.
BALANCE_ANDERSON_DEPTH: int = 4
BALANCE_ANDERSON_MAX_LN_STEP: float = 5.0

# The provisional populations of a balanced element before the first solve: each stage holds this
# fraction of the stage below it. A neutral element starts with about one free electron per hundred nuclei.
# The first solve multiplies the ionised populations by this ratio until the free electron density is
# below the limit of the loss function.
BALANCE_SEED_STAGE_RATIO: float = 1e-2

# A trial step of the ionisation balance that ends within this relative distance of the limit of the loss
# function becomes a reduced step. Each reduced step halves the distance to the limit, so about 40 steps reach
# this distance. Then solve() raises a ValueError. The bisection of charge neutrality gives the density to
# about 4e-14. With a smaller value, a rounding error can put the density at the limit.
BALANCE_N_E_LIMIT_RTOL: float = 1e-12

# The balance adds the change of each population to the matrix. Each addition leaves a rounding residue of
# about the machine precision times the larger of the old and the new population. For each stage, the balance
# adds these populations to the population of the last fill. If a new population is less than this fraction of
# that sum, the balance fills the matrix again from the records. The relative error of the matrix terms of the
# stage then stays below about 1e-10.
BALANCE_REBUILD_POPULATION_RATIO: float = 1e-6

# The memory [bytes] that the unit matrices of the balanced stages can use (see
# SpencerFanoSolver._get_stage_matrix()). A unit matrix makes an iteration of the balance two to three
# times faster for that stage. At the default npts of 4096 a unit matrix takes 134 MB, so the default
# gives four stages a unit matrix (537 MB). The other stages fill each channel again at each iteration. Zero
# gives no unit matrices.
BALANCE_STAGE_MATRIX_MAX_BYTES: int = 512 * 2**20

# The chain has no stage above its top stage. An ionisation that goes above the top stage still removes
# energy from the electrons. Warn when these ionisations are more than this fraction of all the ionisations
# of the element. The fraction shows a possible error from the top of the chain. It does not estimate the
# population above the chain. That population also depends on the recombination rate coefficients above
# the chain.
BALANCE_TOP_STAGE_LEAK_WARN_FRACTION: float = 0.01

# The plausible range of a recombination rate coefficient [cm^3 s^-1] of an atomic ion. The published
# radiative and dielectronic fits give about 1e-13 to 1e-11 for the ions of the first rows at nebular
# temperatures, and they stay inside the range below over the temperatures and the charges of a
# supernova or a nebula. A value outside it is nearly always a unit error (a coefficient in m^3 s^-1
# is 1e-6 of the same coefficient in cm^3 s^-1) or a rate in place of a rate coefficient, so
# add_element() warns. It is a warning and not an error, because the balance itself accepts any
# positive value.
RECOMB_RATECOEFF_MIN_WARN: float = 1e-16
RECOMB_RATECOEFF_MAX_WARN: float = 1e-8

# ion_stage is one more than the charge. A caller who uses the charge gives a stage of 0 for a
# neutral atom, so the messages that reject a stage below 1 give this hint.
ION_STAGE_HINT: str = pynonthermal.base.ION_STAGE_HINT

# The columns of the transitions that artistools.atomic.get_levels() derives from the levels only when
# a caller asks for them. The excitation cross sections need them.
DERIVED_TRANSITIONS_COLUMNS: tuple[str, ...] = ("epsilon_trans_ev", "lower_g", "upper_g")


# The attributes that solve() changes and that a solve() that raises restores (see
# SpencerFanoSolver._get_solve_state()). The populations of the balanced elements are restored too.
_SOLVE_STATE_ATTRIBUTES: tuple[str, ...] = (
    "_solved",
    "_solution_discarded_by",
    "_n_e",
    "_n_e_override",
    "_n_e_override_before_solve",
    "yvec",
    "deposition_ev_per_s_per_cm3",
    "balance_iterations",
    "_analysed",
    "_frac_heating",
    "_frac_ionisation_tot",
    "_frac_excitation_tot",
    "_frac_ionisation_ion",
    "_frac_excitation_ion",
    "_eff_ionpot",
    "_nt_ionisation_ratecoeff",
)


class LotzApproximationWarning(UserWarning):
    """An ion uses the Lotz formula, whose constant is uncertain (see lotz_a_cm2_ev2)."""


# artistools and matplotlib are imported in the functions that use them. They take about two thirds
# of the import time of the package (0.65 s of 0.93 s), and a solve without verbose output, level data,
# or plots needs neither.


def _ionstring(Z: int, ion_stage: int) -> str:
    # the spectroscopic name of an ion for the verbose output. artistools has roman numerals up
    # to XX and element symbols up to Z=118 only, so a name outside them gets a plain form.
    import artistools as at  # noqa: PLC0415

    try:
        return at.get_ionstring(Z, ion_stage)
    except IndexError:
        pass
    try:
        return f"{at.get_elsymbol(Z)} {ion_stage}"
    except IndexError:
        return f"Z={Z} ion_stage {ion_stage}"


def _check_element_rule(
    Z: int, ion_densities: Mapping[int, float] | None, recomb_ratecoeffs: Mapping[int, float] | None
) -> tuple[int, ...]:
    # the ion stages that a population rule of add_element() covers, with every check that the
    # stages themselves need. add_element() calls it before it reads the atomic data or registers
    # the element, so a malformed rule gives its own message and not one from a later step.
    if not _is_integer(Z) or Z < 1:
        msg = f"Z must be an integer of at least 1 but is {Z!r}"
        raise ValueError(msg)

    if ion_densities is not None:
        for ion_stage, n_ion in ion_densities.items():
            _check_ion(Z, ion_stage)
            # the chained comparison also rejects nan
            if _is_bool(n_ion) or not 0.0 <= n_ion < math.inf:
                msg = f"the density of Z={Z} ion_stage {ion_stage} must be non-negative and finite but is {n_ion}"
                raise ValueError(msg)
        # Python floats, so that a sum of half-precision densities does not overflow
        if not 0.0 < sum(float(n_ion) for n_ion in ion_densities.values()) < math.inf:
            msg = f"the ion densities of Z={Z} must sum to a number greater than zero and finite"
            raise ValueError(msg)
        # Python integers, so that a numpy integer key does not reach ionpopdict
        return tuple(sorted(int(ion_stage) for ion_stage in ion_densities))

    assert recomb_ratecoeffs is not None
    # a sequence would be iterated as keys, which gives a misleading message about the ion stages
    if not isinstance(recomb_ratecoeffs, Mapping):
        msg = (
            "recomb_ratecoeffs must be a mapping from the recombining ion stage to the rate coefficient"
            f" in cm^3 s^-1, for example {{2: 3e-13, 3: 3e-12}}, but is {type(recomb_ratecoeffs).__name__}"
        )
        raise TypeError(msg)
    if not recomb_ratecoeffs:
        msg = f"Z={Z} needs at least one recombination rate coefficient"
        raise ValueError(msg)
    for ion_stage, alpha in recomb_ratecoeffs.items():
        if not _is_integer(ion_stage):
            msg = f"the keys of recomb_ratecoeffs must be ion stages (integers) but one is {ion_stage!r}"
            raise TypeError(msg)
        # the chained comparison also rejects nan. A zero would divide the balance by zero.
        if _is_bool(alpha) or not 0.0 < alpha < math.inf:
            msg = (
                f"the recombination rate coefficient of Z={Z} ion_stage {ion_stage} must be greater than zero"
                f" and finite but is {alpha}"
            )
            raise ValueError(msg)

    upper_stages = sorted(recomb_ratecoeffs)
    if upper_stages[0] < 2:
        # ion_stage 1 recombines from ion_stage 0, which does not exist
        msg = (
            f"the lowest key of the recomb_ratecoeffs of Z={Z} is {upper_stages[0]}, but every key must be at"
            " least 2. Each key is the ion stage that recombines, which is the upper stage of the pair. For"
            " example {2: 3e-13} is the recombination of ion_stage 2 to ion_stage 1."
        )
        raise ValueError(msg)
    ion_stages = tuple(range(upper_stages[0] - 1, upper_stages[-1] + 1))
    if upper_stages != list(ion_stages[1:]):
        msg = f"the recombination rate coefficient keys of Z={Z} must be contiguous ion stages but are {upper_stages}"
        raise ValueError(msg)
    if ion_stages[-1] > Z + 1:
        msg = f"the ion stages of Z={Z} must lie between 1 and {Z + 1} but are {list(ion_stages)}"
        raise ValueError(msg)
    return ion_stages


def _check_hashable(key: object, name: str) -> None:
    # a key of a channel or a transition is a dict key. An unhashable key gave the message of Python,
    # which does not name the argument.
    try:
        hash(key)
    except TypeError:
        msg = f"{name} must be hashable, for example an integer, a string, or a tuple, but is {key!r}"
        raise TypeError(msg) from None


def _get_default_key(keys: Collection[t.Any]) -> int:
    # the key of a transition or a channel that the caller does not name: the number of keys that
    # the ion has, or the next integer that is free. A key that an earlier call named made the
    # number of keys collide with it, and the call raised "already added".
    key = len(keys)
    while key in keys:
        key += 1
    return key


class _Omitted:
    """The marker of a parameter that a call did not give, where None has a meaning of its own."""


_OMITTED = _Omitted()


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class _ExcitationTemplate:
    # one bound-bound excitation of an ion with a population from the ionisation balance. The lower
    # level population is popfrac times the ion population, so the matrix band scales with the ion.
    popfrac: float
    xs_vec: npt.NDArray[np.float64]
    epsilon_trans_ev: float

    def at_population(self, n_ion: float) -> ExcitationTransition:
        # the transition that the solver holds when the ion has the population n_ion [cm^-3]
        return ExcitationTransition(
            levelnumberdensity=n_ion * self.popfrac, xs_vec=self.xs_vec, epsilon_trans_ev=self.epsilon_trans_ev
        )


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class _ChannelFill:
    # the parts of the matrix fill of one ionisation channel that do not depend on the population
    # (see SpencerFanoSolver._build_channel_fill)
    unit_prefactors: npt.NDArray[np.float64]
    # per column j: atan((epsilon_upper - I) / J)
    int_eps_uppers: npt.NDArray[np.float64]
    # per offset d = j - i: the mean of the integral of the atan function over [d * deltaen, (d + 1) * deltaen]
    atan_mean_offsets: npt.NDArray[np.float64]
    # per row i: the mean of that integral over [engrid[i] + I, engrid[i] + I + deltaen]
    atan_mean_rows: npt.NDArray[np.float64]
    # the first column with a cross section. The first integral of row i starts at max(i, this).
    xsstartindex: int
    # per row: the end of the columns of the first integral whose interval of epsilon is all below the
    # upper limit, and the first such column of the second integral
    cuts1_full: list[int]
    jstarts2_full: list[int]
    # the terms of the columns between these two limits, where the upper limit of epsilon is inside the
    # interval: the row and the column of each term, and its value for a unit population
    partial_rows: npt.NDArray[np.intp]
    partial_columns: npt.NDArray[np.intp]
    partial_unit_terms: npt.NDArray[np.float64]


@dataclasses.dataclass(slots=True, eq=False)
class _BalancedElement:
    # one element whose ion populations come from the ionisation balance in solve()
    Z: int
    n_elem: float
    ion_stages: tuple[int, ...]
    # recombination rate coefficients [cm^3 s^-1] keyed by the recombining (upper) ion stage
    recomb_ratecoeffs: dict[int, float]
    # key is the ion stage, value is {transitionkey: template}
    excitation_templates: dict[int, dict[t.Any, _ExcitationTemplate]] = dataclasses.field(default_factory=dict)
    # key is the ion stage, value is {band width k: (vec, fracvec)} for a unit ion population, the
    # pre-summed matrix bands of the excitation templates (see SpencerFanoSolver._add_excitation_band)
    excitation_unit_bands: dict[int, dict[int, tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]] = (
        dataclasses.field(default_factory=dict)
    )
    # the non-thermal ionisation rate coefficient per unit deposition rate density [cm^3 eV^-1] of each
    # stage below the top, keyed by the ion stage and then by n_ejected, from the last solve. The next
    # solve starts from these values.
    ratecoeffs_per_deposition: dict[int, dict[int, float]] | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class _RecordMarks:
    # the sizes of the records of a solver before an add call (see SpencerFanoSolver._get_record_marks()). An add
    # call only appends keys and items to the records, and a dict keeps the order of insertion. So the keys after
    # a size are the keys of the call. The number of keys of a dict is the len() of its dict of sizes.
    n_ionpopdict: int
    n_channels: dict[tuple[int, int], int]
    n_transitions: dict[tuple[int, int], int]
    n_channel_fills: int
    stage_matrices: dict[tuple[int, int], npt.NDArray[np.float64]]
    # per balanced element: the number of templates of each stage, a copy of the unit bands of each stage, and
    # the rate coefficients of the last solve
    elements: dict[
        int,
        tuple[
            dict[int, int],
            dict[int, dict[int, tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]],
            dict[int, dict[int, float]] | None,
        ],
    ]


def _truncate_dict(mapping: dict[t.Any, t.Any], size: int) -> None:
    # remove the keys after the first size keys, which are the keys that an add call appended
    for key in list(mapping)[size:]:
        del mapping[key]


# Nodes for the sub-grids that resolve the parts of the KF92 equation 11 integrals that the
# solver's own energy grid cannot. Both integrands vary on the scale of J = 0.6 * ionpot_ev, so the node
# count is set from the domain width in units of J. The count has a floor for the narrow domains of an
# energy below emin_ev. It has a cap for the wide domains that an energy above emin_ev can give.
NPTS_SUBGRID_MIN: int = 65
NPTS_SUBGRID_MAX: int = 1025
NPTS_SUBGRID_PER_J: int = 32

# the ratio of E' - I between two nodes near the lower limit of equation 11's secondary-electron integral
# (the one from 2E + I), where I is the ionisation potential (see SpencerFanoSolver._calculate_N_e()). The
# value is the eighth root of 2. For an integrand that is proportional to 1 / (E' - I), the trapezoid rule
# on these nodes is 0.13 % too large.
SUBGRID_NODE_RATIO: float = math.exp(math.log(2.0) / 8.0)

# how many whole bins of the grid above the lower limit of equation 11's secondary-electron integral (the
# one from 2E + I) get the sub-grid treatment. The integrand is steepest at that limit and smooth a
# few J above it.
# The value must be at least 2. The part of the integral on the grid reads xs_grid as the cross section at
# engrid_mid. The first column of a direct ionisation also holds the term of its active part (see
# IonisationChannel.xs_grid). With 2 or more, the part on the grid starts above that column.
NCELLS_SECOND_INTEGRAL_SUBGRID: int = 2

# calculate_N_e() uses a lowest energy in the ionisation integrals of each channel (see
# SpencerFanoSolver._calculate_N_e()). It is the larger of the first fraction of emin_ev and the second
# fraction of the ionisation potential I of the channel. The second fraction keeps the digits of the energy
# in the sum 2E + I. If the cross section has a step at I, N(E) has no limit at zero energy, and the first
# fraction gives the energy of the value N(0). For a cross section that increases from zero at I, the first
# fraction moves N(0) slightly away from the limit. With nodes of equal spacing, the first fraction also
# decreased a quadrature error for a step or a square root at I (see SUBGRID_NODE_RATIO).
N_E_ZERO_ENERGY_EMIN_FRACTION: float = 1e-6
N_E_ZERO_ENERGY_IONPOT_FRACTION: float = 1e-11


def solve_upper_triangular(
    a: npt.NDArray[np.float64],
    b: npt.NDArray[np.float64],
    diag_add: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """Solve (a + diag(diag_add)) x = b for upper-triangular a by back-substitution.

    diag_add lets a purely diagonal term (like the free-electron loss function) be applied
    without copying a into a second npts x npts matrix just to modify its diagonal.
    """
    diag = _check_triangular_inputs(a, b, diag_add)
    n = b.shape[0]
    x = np.zeros(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        # move the known terms of row i's equation to the right-hand side and divide by the
        # diagonal: a[i, i+1:] @ x[i+1:] is a dot product (@ is numpy matrix multiplication,
        # which for two 1-D vectors is their inner product) of the row's off-diagonal
        # coefficients with the already-solved higher-index part of x
        x[i] = (b[i] - a[i, i + 1 :] @ x[i + 1 :]) / diag[i]
    return x


def _check_triangular_inputs(
    a: npt.NDArray[np.float64] | None,
    b: npt.NDArray[np.float64],
    diag_add: npt.NDArray[np.float64] | None,
) -> npt.NDArray[np.float64]:
    # make the checks of solve_upper_triangular() and return the diagonal of a + diag(diag_add). A value of
    # None for a is a matrix of zeros. The function then reads no matrix, so the heating-only solve needs
    # only linear memory.
    # scipy.linalg.solve_triangular rejected these by default (check_finite and the LAPACK
    # singularity flag); without the checks, bad inputs would propagate nan/inf into the
    # solution silently instead of raising
    if (a is not None and not np.isfinite(a).all()) or not np.isfinite(b).all():
        msg = "matrix and right-hand side must be finite (no nan or inf entries)"
        raise ValueError(msg)
    if diag_add is not None and not np.isfinite(diag_add).all():
        msg = "diagonal addition must be finite (no nan or inf entries)"
        raise ValueError(msg)
    diag = np.zeros_like(b) if a is None else np.diagonal(a)
    if diag_add is not None:
        diag = diag + diag_add
    if np.any(diag == 0.0):
        msg = "matrix is singular: zero on the diagonal"
        raise np.linalg.LinAlgError(msg)
    return diag


def _add_scaled_upper_triangle(
    target: npt.NDArray[np.float64], scale: float, source: npt.NDArray[np.float64], block_rows: int = 256
) -> None:
    # target += scale * source for an upper-triangular source, in blocks of rows. A block of rows starts
    # at its diagonal, and the temporary array is one block and not the whole matrix.
    npts = source.shape[0]
    for start in range(0, npts, block_rows):
        stop = min(start + block_rows, npts)
        target[start:stop, start:] += scale * source[start:stop, start:]


class SpencerFanoSolver:
    """Solve the Spencer-Fano equation for non-thermal heating, ionisation, and excitation.

    The Spencer-Fano equation describes the energy distribution y(E) of non-thermal electrons in
    a plasma. The electrons come from a high-energy source, such as the products of radioactive
    decay. They lose energy to the heat of the free thermal electrons and to the ionisation and
    the excitation of ions. SF54 first wrote this form of the Boltzmann equation for the slowdown
    of electrons. This solver follows the supernova application of KF92, as ARTIS uses it (S20).
    The solver puts the integral form of the degradation equation (KF92 equation 7, and also
    LHD12 equation 2) on a uniform energy grid. The result is an upper-triangular matrix equation
    for y in each grid interval. Row i is the equation at the energy engrid[i]. Column j holds the
    electrons from engrid[j] to engrid[j] + deltaen. The loss function and each cross section of
    column j are at the middle of that interval, engrid_mid[j], and yvec[j] is y at that energy.

    Each part of KF92 equation 7 maps onto the code as follows:

    - the thermal-electron loss term y(E) L(E): electronlossfunction() in pynonthermal.base
      (KF92 equations 1 and 2), applied along the matrix diagonal in solve()
    - the excitation term, for each transition the level population times the integral of
      y(E') sigma(E') dE' over E' in [E, E + epsilon_trans]: add_excitation() and
      add_ion_excitation(), with cross sections from pynonthermal.excitation
      (LHD12 equation 11 from a collision strength, or the VR62
      approximation with the M72 g-bar factor)
    - the ionisation term, integrals of y(E') sigma_ic(E') P(E', epsilon - I) with the channel's
      total ionisation cross section sigma_ic (pynonthermal.collion) and the secondary-electron
      energy distribution P of KF92 equation 4: add_ionisation() and add_ionisation_channel(),
      via _add_ionisation_channel_to_matrix()
    - the right-hand side, the integral of the source function from E to E_max: rhsvec,
      built in __init__ for a source spread over the top of the energy grid

    After solve(), the KF92 deposition fractions and rate coefficients are available:
    the heating fraction (KF92 equation 8) from get_frac_heating(), the excitation channels
    (KF92 equation 9) from get_frac_excitation_tot() and get_excitation_ratecoeff(), and the
    ionisation fractions (KF92 equation 10) through the effective ionisation potential
    (KF92 equation 12, summed over shells in analyse_ntspectrum()) with rate coefficients
    from get_ionisation_ratecoeff() (KF92 equation 13). calculate_N_e() evaluates N(E) of
    KF92 equation 11, the rate at which electrons appear below the solved grid.

    Every cross section is adjustable. add_excitation() and add_ionisation_channel() each take one
    custom cross section. The cross section is a function of the energy, or an array of cross
    sections at every energy of engrid_mid, the middle of each grid interval. A channel of
    add_ionisation_channel() has three more options. It can remove more than one electron
    (n_ejected). It can start from a metastable level (level_energy_ev). It can be an excitation
    autoionisation (autoionisation=True), which emits its electrons as Auger electrons at one energy.

    The built-in channels have no Auger electrons by default. With use_km1993_auger=True, they use
    the Auger data of KM93 in the method of ARTIS (S20): see __init__().

    If heating_only_approximation is True, the solver removes the excitation and ionisation
    loss terms from the matrix and keeps only the heating loss. The solver still stores the
    excitation transitions and the ionisation cross sections, and it calculates the channel
    fractions and rate coefficients from the heating-only solution. The channel fractions
    then do not sum to one.

    The ion populations of an element can also come from an ionisation balance instead of
    from the caller. add_element() takes recombination rate coefficients, and solve() then iterates
    the non-thermal ionisation rates against recombination until the populations converge. solve()
    finds the charge-neutral free electron density, or uses the density of override_n_e(), and the
    converged populations are in ionpopdict after solve().
    """

    _solved: bool
    _analysed: bool
    _frac_heating: float | None
    _frac_ionisation_tot: float
    _frac_excitation_tot: float
    _frac_ionisation_ion: dict[tuple[int, int], float]
    _frac_excitation_ion: dict[tuple[int, int], float]
    _eff_ionpot: dict[tuple[int, int], float]
    _nt_ionisation_ratecoeff: dict[tuple[int, int], float]
    _ionisation_channels: dict[tuple[int, int], list[IonisationChannel]]
    _channel_fills: dict[IonisationChannel, _ChannelFill]
    _stage_matrices: dict[tuple[int, int], npt.NDArray[np.float64]]
    _lotz_a_cm2_ev2: float
    deposition_ev_per_s_per_cm3: float
    # the populations of the solver. The public ionpopdict is a read-only view of this dict.
    _ionpopdict: dict[tuple[int, int], float]
    excitationlists: dict[tuple[int, int], dict[t.Any, ExcitationTransition]]
    verbose: bool
    _heating_only_approximation: bool
    _n_e: float | None
    _n_e_override: float | None
    # the override that solve() restores after the deprecated argument of one call, or _OMITTED
    _n_e_override_before_solve: float | _Omitted | None
    _solution_discarded_by: str | None
    engrid: npt.NDArray[np.float64]
    engrid_mid: npt.NDArray[np.float64]
    deltaen: float
    dfcollion: pl.DataFrame
    rhsvec: npt.NDArray[np.float64]
    E_init_ev: float
    sfmatrix: npt.NDArray[np.float64]
    # True when sfmatrix does not hold the records of the solver (see _rebuild_sfmatrix())
    _sfmatrix_stale: bool
    # for each balanced stage with terms in sfmatrix, a sum of populations (see _set_balanced_populations()). The
    # sum starts at the population of the last fill from the records, and each change adds the larger of its two
    # populations.
    _sfmatrix_population_sums: dict[tuple[int, int], float]
    # the number of fills of sfmatrix that have started, so that a failed add call knows if it wrote to the matrix
    _sfmatrix_writes: int
    adata_polars: pl.DataFrame | None
    yvec: npt.NDArray[np.float64]
    _balanced_elements: dict[int, _BalancedElement]
    balance_iterations: int
    temperature: float | None

    def __init__(
        self,
        emin_ev: float = 0.1,
        emax_ev: float = 16000.0,
        npts: int = 4096,
        verbose: bool = False,
        use_ar1985: bool = False,
        heating_only_approximation: bool = False,
        lotz_a_cm2_ev2: float = LOTZ_A_CM2_EV2,
        use_km1993_auger: bool = False,
        max_auger_electrons: int = 2,
    ) -> None:
        """Make a solver with a uniform linear energy grid and the given options.

        The default grid runs from 0.1 eV to 16 keV in 4096 points: emin_ev and npts are the ARTIS
        values. The built-in channels of Fe I to Fe XIV hold only their n=3 and n=4 shells, so add an
        inner shell of iron with add_ionisation_channel() if it matters. Lower emax_ev to 3 keV to
        match KF92.

        emin_ev also sets the highest free electron density that the solver accepts, because the
        Coulomb logarithm of the loss function must stay positive at the bottom of the grid. The
        limit is about 7e16 cm^-3 at emin_ev=0.1 and about 7e19 cm^-3 at emin_ev=1. Raise emin_ev
        for a denser plasma.

        If heating_only_approximation is True, the solver removes the excitation and
        ionisation loss terms from the matrix and keeps only the heating loss.

        lotz_a_cm2_ev2 is the constant A [cm^2 eV^2] of the Lotz formula
        sigma = A q ln(E / P) / (E P). The built-in cross section of every shell without a fit
        uses this formula. These shells are those of every element above Ni, of each element below
        Ni that has no fit, and of Co IV and the higher stages of Co. The default is the
        Axelrod value of 1.33e-14, and pynonthermal.axelrod.LOTZ_A_CM2_EV2_LOTZ1967 is the Lotz
        value of 4.5e-14. See the comment in pynonthermal.axelrod for the references. The solver
        warns with a LotzApproximationWarning when it adds a Lotz channel. The estimate of the
        work function in the verbose output also uses the constant, for every shell.

        If use_km1993_auger is True, the built-in channels use the Auger data of KM93, in the method
        of ARTIS (S20). The default is False, and the built-in channels then have no Auger electrons.
        With the data, an ionisation of an inner subshell does these things:

        - It adds one electron to the source term, with the mean total energy of the Auger electrons
          of the subshell. Thus the ion keeps the potential of the subshell less that energy, and
          the ionisation fraction counts only the energy that the ion keeps.
        - It removes 1 + a electrons with the probability of a Auger electrons. The subshell has
          one channel for each a, so get_ionisation_ratecoeff(n_ejected=1 + a) gives its rate
          coefficient, and the ionisation balance of add_element() sends the ions to that stage.

        max_auger_electrons is the largest a, and the probabilities of the higher numbers go to it.
        The default of 2 is the NT_MAX_AUGER_ELECTRONS of ARTIS. In an ionisation balance, an
        ionisation that goes above the top stage of the chain puts its ion in the top stage. The
        channel keeps its n_ejected. The option has no effect on a channel of add_ionisation_channel().

        Every method takes Z and ion_stage as integers, with ion_stage from 1 to Z + 1.
        """
        # a float gave a bare TypeError from numpy below, and a string one from the comparison
        if not _is_integer(npts):
            msg = f"npts must be an integer but is {npts!r}"
            raise TypeError(msg)
        if npts < 2:
            msg = f"npts must be at least 2 to define an energy grid spacing but is {npts}"
            raise ValueError(msg)
        # the chained comparisons also reject nan and inf, which would give a grid of nan
        if _is_bool(emin_ev) or not 0.0 < emin_ev < math.inf:
            # the loss function and the cross section formulae all diverge at zero energy
            msg = f"emin_ev must be greater than zero and finite but is {emin_ev}"
            raise ValueError(msg)
        if _is_bool(emax_ev) or not emin_ev < emax_ev < math.inf:
            msg = f"emax_ev ({emax_ev}) must be greater than emin_ev ({emin_ev}) and finite"
            raise ValueError(msg)
        if _is_bool(lotz_a_cm2_ev2) or not 0.0 < lotz_a_cm2_ev2 < math.inf:
            msg = f"lotz_a_cm2_ev2 must be greater than zero and finite but is {lotz_a_cm2_ev2}"
            raise ValueError(msg)
        # read-only after this point, because the built-in channels hold the value
        self._lotz_a_cm2_ev2 = float(lotz_a_cm2_ev2)
        self._use_km1993_auger = _check_bool(use_km1993_auger, "use_km1993_auger")
        if not _is_integer(max_auger_electrons) or max_auger_electrons < 0:
            msg = f"max_auger_electrons must be an integer of at least 0 but is {max_auger_electrons!r}"
            raise ValueError(msg)
        self._max_auger_electrons = int(max_auger_electrons)

        self._solved = False
        self._n_e = None
        self._n_e_override = None
        self._n_e_override_before_solve = _OMITTED
        self._solution_discarded_by = None
        self.reset_solution_analysis()

        # key is (Z, ion_stage), value is the list of that ion's ionisation channels
        self._ionisation_channels = {}
        # the population-independent part of the matrix fill of each channel, keyed by identity
        self._channel_fills = {}
        # the unit matrix of each balanced stage, keyed by (Z, ion_stage) (see _get_stage_matrix())
        self._stage_matrices = {}

        self._ionpopdict = {}  # key is (Z, ion_stage) value is number density

        # key is (Z, ion_stage) value is {transitionkey: ExcitationTransition}
        self.excitationlists = {}

        # key is Z, value is the element whose ion populations solve() finds
        self._balanced_elements = {}
        self.balance_iterations = 0

        # the one temperature [K] of the solver for the LTE level populations of the excitations,
        # set by set_temperature(). None until then.
        self.temperature = None

        self.verbose = _check_bool(verbose, "verbose")
        # read-only after this point, because the storage of sfmatrix depends on the value (see below)
        self._heating_only_approximation = _check_bool(heating_only_approximation, "heating_only_approximation")
        # Python floats, because np.linspace calculates in the type of its limits. Float16 limits gave a grid with
        # repeated points, and the matrix needs a uniform grid.
        self.engrid = np.linspace(float(emin_ev), float(emax_ev), num=npts, endpoint=True, dtype=float)
        # handed to the cross section functions of the caller, so a write must raise at the
        # mutation site. An in-place write would otherwise leave the grid and deltaen inconsistent.
        self.engrid.flags.writeable = False
        # Python floats, so that the results that use the grid spacing are Python floats
        self.deltaen = float(self.engrid[1] - self.engrid[0])
        # The energy at the middle of each grid interval. Column j of the matrix holds the electrons of the
        # interval from engrid[j] to engrid[j] + deltaen. The solver takes the loss function and each cross
        # section of column j at engrid_mid[j], and yvec[j] is the solution at that energy. The rows, the
        # source, and the energy of each matrix term use engrid. With the inputs at engrid[j], the left end
        # of the interval, the grid error of the results was 2 to 8 times larger on the default grid.
        self.engrid_mid = self.engrid + 0.5 * self.deltaen
        self.engrid_mid.flags.writeable = False

        self.dfcollion = pynonthermal.collion.read_colliondata(
            collionfilename=("collion-AR1985.txt" if _check_bool(use_ar1985, "use_ar1985") else "collion.txt")
        )

        sourcevec = np.zeros(self.engrid.shape)
        # spread the source over the top 1/30th of the energy range
        # (0.1 keV for a 3 keV Emax) to match KF92
        source_spread_pts = math.ceil(npts / 30.0)

        # The npts points of the grid are the limits of npts - 1 intervals, and emax_ev is the upper limit
        # of the last one. The interval of the last column starts at emax_ev, so it has no source. Its row has
        # a right-hand side of zero, so yvec is zero there, and each term of that column is zero. Thus the
        # source, the cross sections, and the integrals of the analysis all end at emax_ev. With a source in
        # the last column, a cross section that is zero up to emax_ev had an ionisation fraction of 0.25.
        sourcevec[npts - 1 - source_spread_pts : npts - 1] = 1.0 / (self.deltaen * source_spread_pts)

        source_emin = self.engrid[np.flatnonzero(sourcevec)[0]]
        source_emax = self.engrid[np.flatnonzero(sourcevec)[-1]] + self.deltaen

        # integral of the source from each energy to the top of the grid: the right-hand side
        # of the integral form of the degradation equation (KF92 equation 7)
        self.rhsvec = np.cumsum((sourcevec * self.deltaen)[::-1])[::-1]

        # E_init_ev is the deposition rate density that we assume when solving the SF equation.
        # The solution will be scaled to the true deposition rate later.
        # rhsvec[i] includes the source of bin i itself. The matrix therefore carries each source
        # electron of bin j through the rows 0 to j. In the heating sum of calculate_frac_heating(),
        # these rows give the energy engrid[j] + deltaen. With engrid[j] alone, every energy fraction
        # was too large by deltaen / E_init_ev: 2.5e-4 on the default grid, and 5e-3 at npts=200.
        self.E_init_ev = float(np.dot(self.engrid + self.deltaen, sourcevec) * self.deltaen)

        self.adata_polars = None
        # True when adata_polars holds the internal database, which the solver can read again
        self._adata_polars_is_internal = False
        # the options of set_atomic_data() for the excitations from the level data
        self._use_collstrengths = True
        self._maxnlevelslower: int | None = 5
        self._maxnlevelsupper: int | None = 250

        if self.verbose:
            print(
                f"\nSetting up Spencer-Fano equation (pynonthermal {pynonthermal.__version__}) with {npts}"
                f" energy points from {self.engrid[0]} to {self.engrid[-1]} eV..."
            )
            print(
                f"  source is a box function from {source_emin:.2f} to"
                f" {source_emax:.2f} eV with E_init {self.E_init_ev:7.2f} [eV/s/cm3]"
            )

        # In the heating-only approximation each matrix term is zero, and the equation is diagonal (see
        # _solve_matrix()). The matrix is then a read-only view of one zero with the full shape, so the solver
        # needs only linear memory. At 4096 points a matrix of zeros is 128 mebibytes.
        # All entries of the view share the one zero. The zero is in an immutable buffer, so numpy refuses to
        # make the view writeable. A write would otherwise change each entry.
        self.sfmatrix = (
            np.broadcast_to(np.frombuffer(bytes(8)), (npts, npts))
            if self.heating_only_approximation
            else np.zeros((npts, npts))
        )
        self._sfmatrix_stale = False
        self._sfmatrix_population_sums = {}
        self._sfmatrix_writes = 0

    @property
    def ionpopdict(self) -> types.MappingProxyType[tuple[int, int], float]:
        """The number density [cm^-3] of each ion, keyed by (Z, ion_stage), as a read-only view.

        The matrix holds the terms of each population. Thus a write to the populations alone gave results
        that were not consistent. The reported density changed, but the matrix kept the old population.

        An item assignment, a del, or the operator |= on the view raises a TypeError. A dict method that
        writes, for example update(), raises an AttributeError. The copy module and the pickle module also
        raise a TypeError for the view. To get a dict that you can change or pickle, call the copy() method
        of the view. To change a population, make a new solver. You can also use the ionisation balance of
        add_element().
        """
        # a new view at each call. copy.deepcopy() cannot copy a MappingProxyType, so the view in an attribute
        # would stop copy.deepcopy() of the solver.
        return types.MappingProxyType(self._ionpopdict)

    @property
    def lotz_a_cm2_ev2(self) -> float:
        """The constant A [cm^2 eV^2] of the Lotz formula of the built-in channels without a fit."""
        return self._lotz_a_cm2_ev2

    @property
    def heating_only_approximation(self) -> bool:
        """True if the solver leaves the excitation and ionisation loss terms out of the matrix."""
        return self._heating_only_approximation

    def __enter__(self) -> t.Self:
        """Enter the context manager."""
        return self

    def __exit__(self, *args: object) -> None:
        """Exit the context manager."""

    @t.override
    def __repr__(self) -> str:
        """Give the energy grid, the ions, and the state of the solution.

        Jupyter and debuggers call this method, so it does not calculate, warn, or raise.
        """
        try:
            if self._solution_discarded_by is not None:
                state = "solution discarded"
            elif self._solved:
                state = "solved"
            else:
                state = "not solved"
            return (
                f"SpencerFanoSolver(emin_ev={self.engrid[0]:g}, emax_ev={self.engrid[-1]:g},"
                f" npts={len(self.engrid)}, ions={self._get_all_ions()}, {state})"
            )
        except AttributeError:
            # a solver that __init__() did not complete
            return object.__repr__(self)

    def get_energyindex_lteq(self, en_ev: float) -> int:
        """Get the index of the last point of engrid that is less than or equal to en_ev [eV].

        An energy below the grid gives 0, and an energy above the grid gives the last index.
        """
        return pynonthermal.get_energyindex_lteq(en_ev, engrid=self.engrid)

    def get_energyindex_gteq(self, en_ev: float) -> int:
        """Get the index of the first point of engrid that is greater than or equal to en_ev [eV].

        An energy below the grid gives 0, and an energy above the grid gives the last index.
        """
        return pynonthermal.get_energyindex_gteq(en_ev, engrid=self.engrid)

    def electronlossfunction(self, en_ev: float) -> float:
        """Get the energy loss rate L(E) [eV cm^-1] of an electron at en_ev [eV] to the free electrons.

        It uses the free electron density of get_n_e(). See pynonthermal.electronlossfunction().
        """
        return electronlossfunction(en_ev, self.get_n_e())

    def _require_solved(self) -> None:
        # a stale solution counts as no solution here, but the plasma is still built, so
        # _require_not_solved() keeps the add methods shut
        if self._solution_discarded_by is not None:
            msg = f"{self._solution_discarded_by} discarded the last solution, so call solve() again."
            raise RuntimeError(msg)
        if not self._solved:
            msg = "The Spencer-Fano equation must be solved first. Call solve()."
            raise RuntimeError(msg)

    def _require_not_solved(self, action: str) -> None:
        if self._solved:
            msg = (
                f"Can't {action} after solving the Spencer-Fano equation."
                " Make a new SpencerFanoSolver for a different plasma."
            )
            raise RuntimeError(msg)

    def _get_all_ions(self) -> list[tuple[int, int]]:
        # every ion with an ionisation or an excitation channel: ions with a registered population
        # first (in population registration order), then ions that only have manually-added
        # excitation channels (in the order their first excitation was added)
        return list(dict.fromkeys([*self.ionpopdict, *self.excitationlists]))

    @staticmethod
    def _add_transaction[**P, R](
        method: Callable[t.Concatenate[SpencerFanoSolver, P], R],
    ) -> Callable[t.Concatenate[SpencerFanoSolver, P], R]:
        # an add method of the solver as one transaction. The method writes its records and then adds to sfmatrix
        # in place. An error or an interrupt part-way through, for example a KeyboardInterrupt or a MemoryError,
        # can leave a part of the call in the solver. So the records return to their sizes before the call. If the
        # call wrote to the matrix, the next solve() or add call fills the matrix again from the records. A
        # rejected call writes nothing, so it does not cause a new fill.
        # The marks are sizes, so an add call inside another add call has a transaction of its own. Its failure
        # removes only its records, and the failure of the outer call removes the records of both calls.
        # The decorator is in the class, because the wrapper uses the protected members of the class.
        @functools.wraps(method)
        def wrapper(self: SpencerFanoSolver, *args: P.args, **kwargs: P.kwargs) -> R:
            if self._sfmatrix_stale and not self._solved:
                # a solved solver rejects every add call, and solve() fills the matrix again
                self._rebuild_sfmatrix()
            marks = self._get_record_marks()
            writes_before = self._sfmatrix_writes
            try:
                return method(self, *args, **kwargs)
            except BaseException:
                self._restore_record_marks(marks)
                if self._sfmatrix_writes != writes_before:
                    self._sfmatrix_stale = True
                raise

        return wrapper

    def _get_record_marks(self) -> _RecordMarks:
        # the sizes of the records before an add call (see _add_transaction()). A copy of the records for each
        # call made the storage of n transitions take a time proportional to n^2, so only the sizes are kept. The
        # unit bands and the unit matrices are small, so they are copied.
        return _RecordMarks(
            n_ionpopdict=len(self.ionpopdict),
            n_channels={ion: len(channels) for ion, channels in self._ionisation_channels.items()},
            n_transitions={ion: len(transitions) for ion, transitions in self.excitationlists.items()},
            n_channel_fills=len(self._channel_fills),
            stage_matrices=dict(self._stage_matrices),
            elements={
                Z: (
                    {ion_stage: len(templates) for ion_stage, templates in element.excitation_templates.items()},
                    {ion_stage: dict(bands) for ion_stage, bands in element.excitation_unit_bands.items()},
                    element.ratecoeffs_per_deposition,
                )
                for Z, element in self._balanced_elements.items()
            },
        )

    def _restore_record_marks(self, marks: _RecordMarks) -> None:
        # return the records to the sizes of _get_record_marks(). Each marks object has only one restore, so the
        # restore uses the copies of the marks and makes no new copy.
        _truncate_dict(self._ionpopdict, marks.n_ionpopdict)
        _truncate_dict(self._ionisation_channels, len(marks.n_channels))
        for ion, n_channels in marks.n_channels.items():
            del self._ionisation_channels[ion][n_channels:]
        _truncate_dict(self.excitationlists, len(marks.n_transitions))
        for ion, n_transitions in marks.n_transitions.items():
            _truncate_dict(self.excitationlists[ion], n_transitions)
        _truncate_dict(self._channel_fills, marks.n_channel_fills)
        self._stage_matrices = marks.stage_matrices
        for Z, (n_templates, unit_bands, ratecoeffs) in marks.elements.items():
            element = self._balanced_elements[Z]
            _truncate_dict(element.excitation_templates, len(n_templates))
            for ion_stage, n_stage_templates in n_templates.items():
                _truncate_dict(element.excitation_templates[ion_stage], n_stage_templates)
            element.excitation_unit_bands = unit_bands
            element.ratecoeffs_per_deposition = ratecoeffs
        _truncate_dict(self._balanced_elements, len(marks.elements))
        # _n_e is a cache of the density from the ion charges, so get_n_e() calculates it again
        self._n_e = None

    def _rebuild_sfmatrix(self) -> None:
        # fill sfmatrix again from the records: the populations of ionpopdict, the ionisation channels, and the
        # transitions. A fill that stopped part-way leaves the matrix and the records out of step. A later update
        # adds only the change of each population, so it cannot correct that.
        npts = len(self.engrid)
        # in the heating-only approximation no fill writes to the matrix, so it is again a view of one zero (see
        # __init__). The assignment also replaces a matrix that the caller assigned. The loop of the balanced
        # elements below still sets their records.
        self.sfmatrix = (
            np.broadcast_to(np.frombuffer(bytes(8)), (npts, npts))
            if self.heating_only_approximation
            else np.zeros((npts, npts))
        )
        bands: dict[int, tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]] = {}
        for (Z, _), transitions in self.excitationlists.items():
            if Z in self._balanced_elements:
                # the unit bands of the element below hold these transitions
                continue
            for transition in transitions.values():
                vec, k, frac = self._excitation_band_vectors(
                    transition.levelnumberdensity, transition.xs_vec, transition.epsilon_trans_ev
                )
                self._sum_excitation_bands(bands, vec, k, frac)
        for element in self._balanced_elements.values():
            populations = {ion_stage: self.ionpopdict[(element.Z, ion_stage)] for ion_stage in element.ion_stages}
            self._set_balanced_records(element, populations)
            for ion_stage, n_ion in populations.items():
                self._sum_unit_bands(bands, element.excitation_unit_bands.get(ion_stage, {}), n_ion)
        for k, (bandvec, bandfracvec) in sorted(bands.items()):
            self._add_excitation_band(bandvec, bandfracvec, k)
        for (Z, ion_stage), channels in self._ionisation_channels.items():
            for channel in channels:
                self._add_ionisation_channel_to_matrix(
                    self.ionpopdict[(Z, ion_stage)], channel, cache=Z in self._balanced_elements
                )
        self._sfmatrix_stale = False
        # the matrix holds each population with no residue of an earlier population
        self._sfmatrix_population_sums = {}

    def set_temperature(self, temperature: float) -> None:
        """Set the temperature in K for the LTE populations of the excitation levels.

        The solver has one temperature. Call this method before add_ion_excitation() or
        add_element() with excitation=True. A second call with a different value raises a
        ValueError, also before any excitation is added. The level populations in the matrix use
        the first value, and one fixed value keeps every later excitation consistent with them.
        """
        self._require_not_solved("set the temperature")
        # the chained comparison also rejects nan
        if _is_bool(temperature) or not 0.0 < temperature < math.inf:
            msg = f"temperature must be greater than zero and finite but is {temperature}"
            raise ValueError(msg)
        if self.temperature is not None and not math.isclose(self.temperature, temperature, rel_tol=1e-9):
            msg = (
                f"the solver has one temperature, and it is set to {self.temperature} K, so it cannot change"
                f" to {temperature} K"
            )
            raise ValueError(msg)
        self.temperature = float(temperature)

    def _get_temperature(self, reason: str) -> float:
        if self.temperature is None:
            msg = f"{reason} needs the temperature of the solver, which is not set. Call set_temperature() first."
            raise ValueError(msg)
        return self.temperature

    def set_atomic_data(
        self,
        adata_polars: pl.DataFrame | None = None,
        use_collstrengths: bool | _Omitted = _OMITTED,
        maxnlevelslower: int | _Omitted | None = _OMITTED,
        maxnlevelsupper: int | _Omitted | None = _OMITTED,
    ) -> None:
        """Set the level data and the options for the excitations that add_ion_excitation() builds.

        The settings apply to every later call of add_ion_excitation() and of add_element() with
        excitation=True. Every option that a call does not give keeps the value that the solver
        has, so one option can change without the others. Without this call, the solver uses the
        internal database with the values below.

        adata_polars:
            a levels/transitions table to use instead of the internal database (the CMFGEN-derived
            ARTIS atomic data), in the format returned by artistools.atomic.get_levels() with
            get_transitions=True and derived_transitions_columns=["epsilon_trans_ev", "lower_g",
            "upper_g"]: one row per ion with Z, ion_stage, and nested "levels" and
            "transitions" frames. None keeps the table that the solver has. The solver treats a
            transition to a level above the ionisation limit as an excitation. For an excitation
            autoionisation, remove the transition from the table. Then use add_ionisation_channel()
            with autoionisation=True.
        use_collstrengths:
            compute cross sections from tabulated collision strengths where available (LHD12
            equation 11). Permitted transitions without one (or all permitted transitions,
            when False) instead use the oscillator strength via the VR62 approximation.
            The solver excludes forbidden transitions when it cannot use their collision strengths.
            It also excludes transitions whose cross section is zero at every energy grid point.
            Excluded transitions have no key in excitationlists.
        maxnlevelslower, maxnlevelsupper:
            include only transitions whose lower level index is below maxnlevelslower and whose
            upper level index is below maxnlevelsupper; None disables that cutoff. The values
            of 5 and 250 that a new solver has match ARTIS.
        """
        self._require_not_solved("set the atomic data")
        # every option is checked before the first assignment, so a rejected call leaves the settings
        # unchanged. A nan cutoff disabled the cutoff, and a cutoff below one dropped every transition.
        for name, cutoff in (("maxnlevelslower", maxnlevelslower), ("maxnlevelsupper", maxnlevelsupper)):
            if not isinstance(cutoff, _Omitted) and cutoff is not None and (not _is_integer(cutoff) or cutoff < 1):
                msg = f"{name} must be None or an integer of at least 1 but is {cutoff!r}"
                raise ValueError(msg)
        if not isinstance(use_collstrengths, _Omitted):
            use_collstrengths = _check_bool(use_collstrengths, "use_collstrengths")
        if adata_polars is not None and not isinstance(adata_polars, pl.DataFrame):
            # a LazyFrame or another type failed later inside add_ion_excitation(), after the setting
            # had replaced the table that the solver had
            msg = (
                "adata_polars must be a polars DataFrame in the format of artistools.atomic.get_levels(),"
                f" but is a {type(adata_polars).__name__}. Call collect() on a LazyFrame."
            )
            raise TypeError(msg)
        if adata_polars is not None:
            self.adata_polars = adata_polars
            self._adata_polars_is_internal = False
        if not isinstance(use_collstrengths, _Omitted):
            self._use_collstrengths = use_collstrengths
        if not isinstance(maxnlevelslower, _Omitted):
            self._maxnlevelslower = maxnlevelslower
        if not isinstance(maxnlevelsupper, _Omitted):
            self._maxnlevelsupper = maxnlevelsupper

    def _check_element_absent(self, Z: int, reason: str) -> None:
        # an element is added as a whole, so none of its ions can be present already
        ions_present = {*self.ionpopdict, *self._ionisation_channels, *self.excitationlists}
        if any(Z_present == Z for Z_present, _ in ions_present):
            msg = f"Z={Z} already has ions{reason}"
            raise ValueError(msg)

    def _check_not_balanced(self, Z: int) -> None:
        # the populations of a balanced element come from solve(), so a caller cannot give one
        if Z in self._balanced_elements:
            msg = (
                f"The ion populations of Z={Z} come from the ionisation balance, so a population cannot be"
                " given for its ions. Give n_ion=None (or levelpopfrac for add_excitation()) to add channels"
                " or excitations to a balanced ion."
            )
            raise ValueError(msg)

    def _get_registered_population(self, Z: int, ion_stage: int, parameter: str) -> float:
        # the population that the solver already holds for an ion, for a call that leaves the
        # population parameter as None. For an ion of a balanced element it is the provisional
        # value that solve() moves.
        _check_ion(Z, ion_stage, needs_electron=True)
        n_ion = self.ionpopdict.get((Z, ion_stage))
        if n_ion is None:
            msg = (
                f"{parameter} is required for Z={Z} ion_stage {ion_stage}, because the solver holds no population"
                " for it yet. It can be None only for an ion that add_element() or an earlier call registered."
            )
            raise ValueError(msg)
        return n_ion

    def _register_ion_population(self, Z: int, ion_stage: int, n_ion: float) -> None:
        # record an ion's number density after _check_ion_population() has accepted it
        self._check_ion_population(Z, ion_stage, n_ion)
        if (Z, ion_stage) in self.ionpopdict:
            # the check above accepts a second value that agrees to its tolerance. The matrix holds
            # the contributions of the first one, so the first one stays.
            return
        # a Python float, because a numpy float32 would make the loss function and the free
        # electron density float32 too
        self._ionpopdict[(Z, ion_stage)] = float(n_ion)
        # the free electron density derived from the ion populations is no longer current
        self._n_e = None

    def _check_ion_population(self, Z: int, ion_stage: int, n_ion: float) -> None:
        # every check of a population that a caller gives, with no change to the solver. An ion's
        # number density must agree between its ionisation and excitation calls.
        self._check_not_balanced(Z)
        # a bare nucleus can have a population, so the check of the electron is in the caller
        _check_ion(Z, ion_stage)
        # the chained comparison also rejects nan, for which every comparison is False, and inf,
        # which would make the free electron density infinite without ever raising. A bool passes the
        # comparison as 0 or 1, so it is rejected first.
        if _is_bool(n_ion) or not 0.0 <= n_ion < math.inf:
            msg = f"n_ion must be non-negative and finite but is {n_ion!r}"
            raise ValueError(msg)

        n_ion_existing = self.ionpopdict.get((Z, ion_stage))
        if n_ion_existing is not None and not math.isclose(n_ion_existing, n_ion, rel_tol=1e-6):
            msg = f"Can't add Z={Z} ion_stage {ion_stage} twice with different populations"
            raise ValueError(msg)

    def _check_ionpot_above_emin(self, Z: int, ion_stage: int, ionpots_ev: list[float]) -> None:
        # KF92 assume that every threshold lies above the low-energy cutoff E_0, so that
        # all energy reaching E_0 is thermalised by the free electrons. A channel below E_0 breaks that
        # assumption and can't be accounted for consistently: leaving it out of the matrix drops a real
        # energy sink, and including it credits ionisation below E_0 that the heating term already claims.
        ionpots_below_emin = sorted(ionpot_ev for ionpot_ev in ionpots_ev if ionpot_ev < self.engrid[0])
        if ionpots_below_emin:
            msg = (
                f"Z={Z} ion_stage {ion_stage} has {len(ionpots_below_emin)} ionisation channel(s) with an"
                f" ionisation potential below emin_ev={self.engrid[0]} eV (lowest {ionpots_below_emin[0]} eV)."
                f" The energy fractions would not sum to one, so set emin_ev <= {ionpots_below_emin[0]} eV."
            )
            raise ValueError(msg)

    def _check_ionisation_channel_keys(self, Z: int, ion_stage: int, keys: list[t.Any]) -> None:
        # every channel of an ion needs its own key. This runs before any channel is stored, so a
        # rejected call leaves the solver unchanged instead of half-adding the ion.
        seen = {channel.key for channel in self._ionisation_channels.get((Z, ion_stage), [])}
        for key in keys:
            _check_hashable(key, "channelkey")
            if key in seen:
                msg = f"Ionisation channel {key} already added for Z={Z} ion_stage={ion_stage}"
                raise ValueError(msg)
            seen.add(key)

    def _build_builtin_channels(self, Z: int, ion_stage: int, warn_lotz: bool = True) -> list[IonisationChannel]:
        # the checked built-in ionisation channels of one stage. Nothing here writes to the solver,
        # so a caller can build the channels of every stage before it stores the first one. An ion
        # without a row in the cross-section table raises, so an element skips its bare nucleus
        # before it calls this method.
        #
        # Each channel keeps the n_ejected of its Auger data, also for a balanced element. The balance
        # puts the ion of an ionisation above the top stage into the top stage (see
        # _balanced_cut_coeffs()). Do not put a limit on n_ejected here. A limit changes the rate
        # coefficient for each n_ejected.
        channels = pynonthermal.collion.get_ion_ionisation_channels(
            self.dfcollion,
            Z,
            ion_stage,
            self.engrid,
            lotz_a_cm2_ev2=self._lotz_a_cm2_ev2,
            use_km1993_auger=self._use_km1993_auger,
            max_auger_electrons=self._max_auger_electrons,
        )
        self._check_ionpot_above_emin(Z, ion_stage, [channel.ionpot_ev for channel in channels])
        self._check_ionisation_channel_keys(Z, ion_stage, [channel.key for channel in channels])
        if warn_lotz and any(channel.lotz for channel in channels):
            self._warn_lotz(Z, [ion_stage])
        return channels

    def _warn_lotz(self, Z: int, ion_stages: Sequence[int]) -> None:
        # the Lotz constant is uncertain by a factor of about 3 (see lotz_a_cm2_ev2), so the
        # user must know which ions it affects. add_element() warns once for the element.
        stages = f"ion_stage {ion_stages[0]}" if len(ion_stages) == 1 else f"ion_stages {list(ion_stages)}"
        _warn(
            f"Z={Z} {stages}: no fitted ionisation cross section is available, so the Lotz formula gives"
            f" the cross section of every shell, with lotz_a_cm2_ev2={self._lotz_a_cm2_ev2:.3g} cm^2 eV^2."
            " See SpencerFanoSolver.lotz_a_cm2_ev2 for the alternative value.",
            LotzApproximationWarning,
        )

    def _apply_ion_channels(self, Z: int, ion_stage: int, n_ion: float, channels: list[IonisationChannel]) -> None:
        # store the channels of one ion and add them to the matrix at the ion's population. The
        # balance fills the channels of its elements again, so their fills are kept.
        cache = Z in self._balanced_elements
        for channel in channels:
            self._store_ionisation_channel(Z, ion_stage, channel)
            self._add_ionisation_channel_to_matrix(n_ion, channel, cache=cache)

    def _store_ionisation_channel(self, Z: int, ion_stage: int, channel: IonisationChannel) -> None:
        # record one channel for an ion. _check_ionisation_channel_keys() runs first.
        self._ionisation_channels.setdefault((Z, ion_stage), []).append(channel)
        # the unit matrix of the stage does not hold the new channel
        self._stage_matrices.pop((Z, ion_stage), None)
        element = self._balanced_elements.get(Z)
        if element is not None:
            # A solve() that raised keeps the rate coefficients of its last solution, and it permits
            # more channels. Those rate coefficients do not include the new channel, so the next
            # solve() must calculate them again.
            element.ratecoeffs_per_deposition = None

    @_add_transaction
    def add_excitation(
        self,
        Z: int,
        ion_stage: int,
        levelnumberdensity: float | None,
        xs_vec: npt.NDArray[np.float64] | CrossSectionFunc,
        epsilon_trans_ev: float,
        transitionkey: t.Any | None = None,
        *,
        levelpopfrac: float | None = None,
    ) -> None:
        """Add a bound-bound non-thermal collisional excitation to the solver.

        The transition contributes its part of the excitation term of the degradation equation
        (KF92 equation 7) to the matrix: the level population times the
        integral of y(E') sigma(E') dE' over E' in [E, E + epsilon_trans] for each energy E.

        For an ion whose population the solver already holds (from add_element() or an earlier
        call), give the lower level population as a fraction of the ion population in levelpopfrac
        and leave levelnumberdensity as None. For an ion of a balanced element the level
        population then follows the ion population that solve() finds.

        levelnumberdensity:
            the level population density in cm^-3, or None for an ion with a registered population
        levelpopfrac:
            the lower level population as a fraction of the ion population, with
            levelnumberdensity=None
        xs_vec:
            the cross sections in cm^2, either as a function of an array of energies [eV] or as an
            array at every energy of the SpencerFanoSolver.engrid_mid array (the middle of each grid
            interval). The solver keeps a read-only copy, so a later write to your own array cannot
            change it. The solver sets the cross section to zero at each energy of engrid_mid below
            epsilon_trans_ev.
        epsilon_trans_ev:
            the transition energy in eV, greater than zero and no greater than emax_ev. A transition above
            engrid_mid[-2] and no greater than emax_ev has no effect and no error. Only the column above
            emax_ev then has a cross section, and that column has no electrons.
        transitionkey:
            any key to uniquely identify the transition so that the rate coefficient can be retrieved later
        """
        Z, ion_stage = _check_ion(Z, ion_stage, needs_electron=True)
        if levelnumberdensity is not None:
            if levelpopfrac is not None:
                msg = (
                    "give either levelnumberdensity (the level population) or levelpopfrac (a fraction of the"
                    " population that the solver holds for the ion), not both"
                )
                raise ValueError(msg)
            vec, k, frac = self._store_excitation(
                Z, ion_stage, levelnumberdensity, xs_vec, epsilon_trans_ev, transitionkey
            )
            self._add_excitation_band(vec, vec * frac, k)
            return

        self._require_not_solved("add excitation")
        n_ion = self._get_registered_population(Z, ion_stage, "levelnumberdensity")
        # the chained comparison also rejects nan
        if levelpopfrac is None or _is_bool(levelpopfrac) or not 0.0 <= levelpopfrac <= 1.0:
            msg = f"levelpopfrac must be between 0 and 1 for an ion with a registered population but is {levelpopfrac}"
            raise ValueError(msg)
        element = self._balanced_elements.get(Z)
        if element is None:
            # the population of a fixed ion is final, so the level population is too
            vec, k, frac = self._store_excitation(
                Z, ion_stage, n_ion * float(levelpopfrac), xs_vec, epsilon_trans_ev, transitionkey
            )
            self._add_excitation_band(vec, vec * frac, k)
            return
        if transitionkey is None:
            transitionkey = _get_default_key(self.excitationlists.get((Z, ion_stage), {}))
        self._check_epsilon_trans(epsilon_trans_ev)
        template = _ExcitationTemplate(
            popfrac=float(levelpopfrac),
            xs_vec=self._get_excitation_xs_on_grid(xs_vec, epsilon_trans_ev),
            epsilon_trans_ev=float(epsilon_trans_ev),
        )
        self._add_balanced_excitation_templates(element, ion_stage, [(transitionkey, template)])

    def _store_excitation(
        self,
        Z: int,
        ion_stage: int,
        levelnumberdensity: float,
        xs_vec: npt.NDArray[np.float64] | CrossSectionFunc,
        epsilon_trans_ev: float,
        transitionkey: t.Any | None,
    ) -> tuple[npt.NDArray[np.float64], int, float]:
        # validate and record one transition, and describe its matrix band: the values vec[j]
        # (zeroed below the threshold index, where no grid electron can drive the transition),
        # the band width k in whole bins, and the weight frac of the partial final bin
        self._require_not_solved("add excitation")
        self._check_not_balanced(Z)
        _check_ion(Z, ion_stage, needs_electron=True)
        self._check_epsilon_trans(epsilon_trans_ev)
        # a Python float, because a numpy float16 overflows in the products of the analysis. The matrix band
        # needs the same value as the analysis. A float16 band width gave an energy sum that was 3e-4 wrong.
        epsilon_trans_ev = float(epsilon_trans_ev)
        # the stored array is a read-only copy with no cross section below the threshold, so a
        # later write by the caller cannot change what the solver holds
        xs_grid = self._get_excitation_xs_on_grid(xs_vec, epsilon_trans_ev)

        # the chained comparison also rejects nan, for which every comparison is False, and inf
        if _is_bool(levelnumberdensity) or not 0.0 <= levelnumberdensity < math.inf:
            msg = f"levelnumberdensity must be non-negative and finite but is {levelnumberdensity}"
            raise ValueError(msg)
        # a Python float, as for an ion population. The analysis multiplies by this value.
        levelnumberdensity = float(levelnumberdensity)
        if transitionkey is None:
            transitionkey = _get_default_key(self.excitationlists.get((Z, ion_stage), {}))

        # the key check runs before the first write, so a duplicate or an unhashable key leaves the
        # solver unchanged
        self._check_excitation_keys(Z, ion_stage, [transitionkey])
        self.excitationlists.setdefault((Z, ion_stage), {})[transitionkey] = ExcitationTransition(
            levelnumberdensity=levelnumberdensity,
            xs_vec=xs_grid,
            epsilon_trans_ev=epsilon_trans_ev,
        )
        return self._excitation_band_vectors(levelnumberdensity, xs_grid, epsilon_trans_ev)

    def _get_excitation_xs_on_grid(
        self, xs_vec: npt.NDArray[np.float64] | CrossSectionFunc, epsilon_trans_ev: float
    ) -> npt.NDArray[np.float64]:
        # the checked, read-only cross section of one transition at the middle of each grid interval, with
        # zero where that energy is below the threshold. An electron below the threshold cannot drive the
        # transition. The built-in path applies the same cut in excitation.get_xs_excitation_vector(), and
        # an autoionisation channel in IonisationChannel.from_xs(). This array alone gives the first column
        # of the transition to the matrix band and to the analysis, so the two always agree.
        xs_grid = get_xs_on_grid(xs_vec, self.engrid_mid, "xs_vec")
        # the array is a fresh copy, so it can be made writable for the cut
        xs_grid.flags.writeable = True
        xs_grid[self.engrid_mid < epsilon_trans_ev] = 0.0
        xs_grid.flags.writeable = False
        return xs_grid

    def _check_epsilon_trans(self, epsilon_trans_ev: float) -> None:
        # a non-positive transition energy would put matrix entries below the diagonal, where the
        # triangular solve silently discards them. The chained comparison also rejects nan, which
        # reaches math.floor() in _excitation_band_vectors() after the transition is recorded.
        if _is_bool(epsilon_trans_ev) or not 0.0 < epsilon_trans_ev < math.inf:
            msg = f"epsilon_trans_ev must be greater than zero and finite but is {epsilon_trans_ev}"
            raise ValueError(msg)
        if epsilon_trans_ev > self.engrid[-1]:
            msg = (
                f"epsilon_trans_ev ({epsilon_trans_ev} eV) is above the top of the energy grid"
                f" ({self.engrid[-1]} eV), so no electron the solver represents can drive the transition"
            )
            raise ValueError(msg)

    def _excitation_band_vectors(
        self, levelnumberdensity: float, xs_vec: npt.NDArray[np.float64], epsilon_trans_ev: float
    ) -> tuple[npt.NDArray[np.float64], int, float]:
        # describe the matrix band of one transition: the values vec[j], the band width k in whole bins,
        # and the weight frac of the partial final bin. vec is linear in levelnumberdensity. xs_vec is zero
        # in each column whose middle energy is below the threshold (see _get_excitation_xs_on_grid()).
        vec = levelnumberdensity * self.deltaen * xs_vec  # cross section times level density times bin width
        k = int(epsilon_trans_ev / self.deltaen)
        frac = epsilon_trans_ev / self.deltaen - k
        return vec, k, frac

    @staticmethod
    def _sum_excitation_bands(
        bands: dict[int, tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]],
        vec: npt.NDArray[np.float64],
        k: int,
        frac: float,
    ) -> None:
        # writing a band sweeps a strip of the whole npts x npts matrix and dominates the cost of
        # adding many transitions one at a time. Transitions with the same band width k share
        # identical matrix geometry and their band values add linearly, so pre-sum the vectors of
        # each distinct k and write each k once.
        if k not in bands:
            bands[k] = (np.zeros(len(vec)), np.zeros(len(vec)))
        bandvec, bandfracvec = bands[k]
        bandvec += vec
        # vec is a fresh array from _excitation_band_vectors() that the caller discards, so the
        # scaling for the partial bin is taken in place instead of allocating a second array
        vec *= frac
        bandfracvec += vec

    @staticmethod
    def _sum_unit_bands(
        bands: dict[int, tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]],
        unit_bands: Mapping[int, tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]],
        scale: float,
    ) -> None:
        # add scale times the unit bands of one balanced stage to the sums of each band width k. The sums are new
        # arrays, so a change of a sum does not change the unit bands.
        for k, (unitvec, unitfracvec) in unit_bands.items():
            if k in bands:
                bands[k][0][:] += scale * unitvec
                bands[k][1][:] += scale * unitfracvec
            else:
                bands[k] = (scale * unitvec, scale * unitfracvec)

    def _add_excitation_band(
        self,
        vec: npt.NDArray[np.float64],
        fracvec: npt.NDArray[np.float64],
        k: int,
        matrix: npt.NDArray[np.float64] | None = None,
    ) -> None:
        # add one excitation band to the matrix. Row i's integral runs over
        # [E_i, E_i + epsilon_trans_ev]: k full-width bins taking vec[j] at columns
        # j in [i, i + k), plus a partial final bin taking fracvec[i + k], truncated where the
        # window leaves the top of the grid (every remaining bin then counts at full width).
        # The uniform grid makes the band geometry the same for every row, so the whole
        # contribution is one windowed addition plus one matrix diagonal, with a row loop only
        # for the clipped rows. The band values add linearly, so vec and fracvec may also hold
        # the pre-summed contributions of many transitions that share the same k.
        if self.heating_only_approximation:
            # keep the stored transitions but leave the excitation loss out of the matrix
            return
        npts = len(self.engrid)
        bandstop = max(npts - k, 0)  # rows from here on have their window clipped at the top of the grid
        # sfmatrix is C-contiguous (np.zeros), so element (i, i + d) sits at flat index
        # i * (npts + 1) + d; copy=False makes reshape raise rather than silently write to a copy
        # matrix is sfmatrix, or the unit matrix of one balanced stage (see _get_stage_matrix())
        if matrix is None:
            matrix = self.sfmatrix
            self._sfmatrix_writes += 1
        flat = matrix.reshape(-1, copy=False)
        if 0 < k < npts:
            # rows of this view are the band segments sfmatrix[i, i:i+k] for i in [0, bandstop)
            band = flat[: bandstop * (npts + 1)].reshape(bandstop, npts + 1)[:, :k]
            band += np.lib.stride_tricks.sliding_window_view(vec, k)[:bandstop]
        fracdiag = flat[k :: npts + 1][:bandstop]  # elements sfmatrix[i, i + k]
        fracdiag += fracvec[k : bandstop + k]
        for i in range(bandstop, npts):
            matrix[i, i:] += vec[i:]

    @_add_transaction
    def add_ion_excitation(self, Z: int, ion_stage: int, n_ion: float | None = None) -> None:
        """Add bound-bound excitations of one ion, with level populations from the solver's population model.

        The population model is LTE at the solver temperature, so call set_temperature() first. The
        transitions and cross sections come from the level data and the options of
        set_atomic_data(); the model gives the population of each lower level as a fraction of the
        ion population.

        Each added transition is keyed by (lower level index, upper level index), the key to pass to
        get_excitation_ratecoeff() after solving.

        If the solver already holds a population for the ion (from add_element() or an earlier
        call), n_ion can be None. For an ion of a balanced element the level populations then
        follow the ion population that solve() finds. add_element() with excitation=True calls this
        method for every stage of the element that has level data.

        Transitions whose energy lies outside the solver's energy grid are dropped: above emax_ev no
        electron the solver represents can drive them, and below emin_ev KF92 take every
        electron to have thermalised already, so their energy is accounted for as heating instead. Unlike
        the equivalent case in add_ionisation(), this cannot be raised as an error, because real ions have
        fine-structure transitions far below any usable emin_ev. Pass verbose=True to the solver to see how
        many transitions were dropped.

        The lower limit agrees with ARTIS, which drops each transition with an energy below its lower
        grid limit SF_EMIN (artis-mcrt/artis#459). A transition with an energy of exactly emin_ev stays.
        add_excitation() has a different rule: it accepts a transition below emin_ev.

        n_ion:
            the ion number density in cm^-3, or None for an ion with a registered population
        """
        self._require_not_solved("add excitation")
        Z, ion_stage = _check_ion(Z, ion_stage, needs_electron=True)
        temperature = self._get_temperature("the LTE population of each lower level")
        if n_ion is None:
            n_ion = self._get_registered_population(Z, ion_stage, "n_ion")
            element = self._balanced_elements.get(Z)
            if element is not None:
                templates = self._build_ltepop_excitation_templates(Z, ion_stage, temperature)
                self._add_balanced_excitation_templates(element, ion_stage, templates)
                return

        # every check of the population runs before the atomic data is read, so a bad or conflicting
        # n_ion fails without reading or caching a level table
        self._check_ion_population(Z, ion_stage, n_ion)

        templates = self._build_ltepop_excitation_templates(Z, ion_stage, temperature)
        self._apply_ion_excitation_templates(Z, ion_stage, n_ion, templates)

    def _apply_ion_excitation_templates(
        self, Z: int, ion_stage: int, n_ion: float, templates: list[tuple[t.Any, _ExcitationTemplate]]
    ) -> None:
        # store the transitions of one ion with a population that the balance does not move, and add
        # their bands to the matrix
        # this method checks every key before it records anything, so a duplicate key leaves the
        # solver unchanged. The templates come from the level data, so their energies are on the
        # grid and their population fractions are finite. No later check in the loop can raise.
        self._check_excitation_keys(Z, ion_stage, [transitionkey for transitionkey, _ in templates])
        # register the population so that this ion counts towards n_e and n_ion_tot even when
        # add_ionisation() was never called for it. The caller builds the templates first, so a
        # failed atomic-data lookup leaves the solver unchanged.
        self._register_ion_population(Z, ion_stage, n_ion)
        # the registered population, which can differ from n_ion within the tolerance of the check.
        # The matrix and the analysis then use the same value.
        n_ion = self.ionpopdict[(Z, ion_stage)]

        bands: dict[int, tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]] = {}
        # the checks of _store_excitation() ran once for the ion above, so each transition is stored
        # here directly. The checks for each of some thousand transitions took a few per cent of a solve.
        transitions = self.excitationlists.setdefault((Z, ion_stage), {}) if templates else {}
        for transitionkey, template in templates:
            transitions[transitionkey] = template.at_population(n_ion)
            vec, k, frac = self._excitation_band_vectors(
                n_ion * template.popfrac, template.xs_vec, template.epsilon_trans_ev
            )
            if n_ion > 0.0 and not self.heating_only_approximation:
                # the matrix takes no excitation band from an ion with no population, and none
                # at all in the heating-only approximation
                self._sum_excitation_bands(bands, vec, k, frac)
        for k, (bandvec, bandfracvec) in sorted(bands.items()):
            self._add_excitation_band(bandvec, bandfracvec, k)

    def add_ion_ltepopexcitation(
        self,
        Z: int,
        ion_stage: int,
        n_ion: float | None = None,
        temperature: float | None = None,
        adata_polars: pl.DataFrame | None = None,
        use_collstrengths: bool | _Omitted = _OMITTED,
        maxnlevelslower: int | _Omitted | None = _OMITTED,
        maxnlevelsupper: int | _Omitted | None = _OMITTED,
    ) -> None:
        """Call set_temperature(), set_atomic_data(), and add_ion_excitation().

        This name is deprecated and a later release removes it. Its old parameters go to the
        solver-level settings: temperature to set_temperature(), the others to set_atomic_data().
        As in the old signature, a call without a temperature uses 3000 K if the solver has no
        temperature yet. Only this deprecated method has that default.

        The old parameters applied to one call, and the solver-level settings stay. Two calls
        therefore differ from the old behaviour in two ways. A second temperature raises a
        ValueError, because the solver has one temperature. An option that a later call does not
        give keeps the value of the earlier call, instead of the old default.
        """
        warnings.warn(
            "add_ion_ltepopexcitation() is deprecated. Call set_temperature(), set_atomic_data(), and"
            " add_ion_excitation().",
            DeprecationWarning,
            stacklevel=2,
        )
        # a rejected call leaves the solver unchanged, as the other add methods do. Without the
        # restore, a failed call fixes the temperature at 3000 K, and the corrected call then raises.
        settings_before = (
            self.temperature,
            self.adata_polars,
            self._adata_polars_is_internal,
            self._use_collstrengths,
            self._maxnlevelslower,
            self._maxnlevelsupper,
        )
        if temperature is None and self.temperature is None:
            temperature = 3000.0
        try:
            if temperature is not None:
                self.set_temperature(temperature)
            # set_atomic_data() keeps every option that this call does not give. An explicit None for
            # a level cutoff disables it, as the old signature documented.
            self.set_atomic_data(
                adata_polars=adata_polars,
                use_collstrengths=use_collstrengths,
                maxnlevelslower=maxnlevelslower,
                maxnlevelsupper=maxnlevelsupper,
            )
            self.add_ion_excitation(Z, ion_stage, n_ion)
        except Exception:
            (
                self.temperature,
                self.adata_polars,
                self._adata_polars_is_internal,
                self._use_collstrengths,
                self._maxnlevelslower,
                self._maxnlevelsupper,
            ) = settings_before
            raise

    def _check_excitation_keys(self, Z: int, ion_stage: int, keys: list[t.Any]) -> None:
        # every transition of an ion needs its own key, as every channel does
        # (_check_ionisation_channel_keys). This runs before any transition is stored, so a rejected
        # call leaves the solver unchanged. An unhashable key raises a TypeError that names the
        # argument. The stored keys stay in their dict, because a copy of them for each call
        # made the storage of n transitions take a time proportional to n^2.
        stored = self.excitationlists.get((Z, ion_stage), {})
        seen = set()
        for key in keys:
            _check_hashable(key, "transitionkey")
            if key in stored or key in seen:
                msg = f"Transition {key} already added for Z={Z} ion_stage={ion_stage}"
                raise ValueError(msg)
            seen.add(key)

    def _build_element_excitation_templates(
        self, Z: int, ion_stages: Sequence[int]
    ) -> dict[int, list[tuple[t.Any, _ExcitationTemplate]]]:
        # the excitation templates of every stage of an element that has level data. This reads the
        # atomic data and checks the transition keys without writing to the solver, so add_element()
        # can build them before it registers the element.
        temperature = self._get_temperature("the LTE population of each lower level of the excitations")
        stages_with_levels = [
            ion_stage for ion_stage in ion_stages if ion_stage <= Z and self._get_ion_levels(Z, ion_stage) is not None
        ]
        if not stages_with_levels:
            ions_with_levels = sorted(self._get_adata_polars().select("Z", "ion_stage").unique().iter_rows())
            msg = (
                f"No excitation data for any ion stage {min(ion_stages)}-{max(ion_stages)} of Z={Z}."
                f" The level data has the ions {ions_with_levels} as (Z, ion_stage) pairs."
                " Supply a custom level/transition table with set_atomic_data()."
            )
            raise ValueError(msg)

        templates_of_stage = {
            ion_stage: self._build_ltepop_excitation_templates(Z, ion_stage, temperature)
            for ion_stage in stages_with_levels
        }
        for ion_stage, templates in templates_of_stage.items():
            self._check_excitation_keys(Z, ion_stage, [transitionkey for transitionkey, _ in templates])

        return templates_of_stage

    def _apply_element_excitation_templates(
        self, Z: int, templates_of_stage: Mapping[int, list[tuple[t.Any, _ExcitationTemplate]]]
    ) -> None:
        # add the templates that _build_element_excitation_templates() prepared, as
        # add_ion_excitation() with n_ion=None does for one ion
        element = self._balanced_elements.get(Z)
        for ion_stage, templates in templates_of_stage.items():
            if element is not None:
                self._add_balanced_excitation_templates(element, ion_stage, templates)
            else:
                self._apply_ion_excitation_templates(Z, ion_stage, self.ionpopdict[(Z, ion_stage)], templates)

    def _get_adata_polars(self) -> pl.DataFrame:
        # the levels/transitions table: the one from set_atomic_data(), else the internal database
        if self.adata_polars is None:
            # use ARTIS atomic data read by the artistools package to get the levels
            import artistools as at  # noqa: PLC0415

            # artistools prints the names of the files that it reads, unless it is quiet
            self.adata_polars = at.atomic.get_levels(
                Path(pynonthermal.DATADIR, "artis_files"),
                get_transitions=True,
                quiet=not self.verbose,
                derived_transitions_columns=list(DERIVED_TRANSITIONS_COLUMNS),
            )
            self._adata_polars_is_internal = True

        return self.adata_polars

    def _get_ion_levels(self, Z: int, ion_stage: int) -> pl.DataFrame | None:
        # the row of one ion in the levels/transitions table, or None if the table has no data for it
        ion = self._get_adata_polars().filter(pl.col("Z") == Z).filter(pl.col("ion_stage") == ion_stage)
        return None if ion.is_empty() else ion

    def _build_ltepop_excitation_templates(
        self, Z: int, ion_stage: int, temperature: float
    ) -> list[tuple[t.Any, _ExcitationTemplate]]:
        # the part of add_ion_excitation() that does not depend on the ion population: for each
        # transition on the energy grid, the key (lower, upper), the LTE population fraction of the
        # lower level, the cross section on the grid, and the transition energy
        use_collstrengths = self._use_collstrengths
        maxnlevelslower = self._maxnlevelslower
        maxnlevelsupper = self._maxnlevelsupper
        ion = self._get_ion_levels(Z, ion_stage)
        if ion is None:
            source = (
                "internal database" if self._adata_polars_is_internal else "level/transition table of set_atomic_data()"
            )
            ions_with_levels = sorted(self._get_adata_polars().select("Z", "ion_stage").unique().iter_rows())
            msg = (
                f"No excitation data for Z={Z} ion_stage {ion_stage} in the {source}."
                f" The {source} has the ions {ions_with_levels} as (Z, ion_stage) pairs."
                " Supply a level/transition table with this ion to set_atomic_data(), or add cross"
                " sections directly with add_excitation()."
            )
            raise ValueError(msg)

        dfpops_thision = ion["levels"].item()

        # the check of each weight runs before any write, so bad level data rejects the call and leaves
        # the solver unchanged. Without it, a negative or nan population fraction reached the matrix.
        boltzmann_weights = _get_lte_boltzmann_weights(dfpops_thision, temperature, Z, ion_stage)
        dfpops_thision = (
            dfpops_thision.rename({"levelindex": "level"}).with_columns(
                ion_popfrac=pl.Series(boltzmann_weights / boltzmann_weights.sum())
            )
        ).select(["level", "ion_popfrac"])

        # a table of the caller can hold an eager DataFrame or a LazyFrame. The internal table holds a
        # DataFrame, and a collect of it costs more than the filter of the frame in memory.
        transitions_table = ion["transitions"].item()
        dftransitions_allenergies = (
            transitions_table.collect() if isinstance(transitions_table, pl.LazyFrame) else transitions_table
        )
        missing_columns = sorted(
            {"A", "collstr", "forbidden", "lower", "upper", *DERIVED_TRANSITIONS_COLUMNS}.difference(
                dftransitions_allenergies.columns
            )
        )
        if missing_columns:
            msg = (
                f"the transitions of Z={Z} ion_stage {ion_stage} in the level/transition table have no columns"
                f" {missing_columns}. Read the table with artistools.atomic.get_levels(..., get_transitions=True,"
                f" derived_transitions_columns={list(DERIVED_TRANSITIONS_COLUMNS)})."
            )
            raise ValueError(msg)
        # a null passes the filter below as true or as false, and then a transition either reached the
        # cross section as None, which raised a bare TypeError, or was dropped with no message
        required_columns = sorted({"A", "collstr", "forbidden", "lower", "upper", *DERIVED_TRANSITIONS_COLUMNS})
        null_columns = [
            column for column in required_columns if dftransitions_allenergies.get_column(column).null_count() > 0
        ]
        if null_columns:
            msg = (
                f"the transitions of Z={Z} ion_stage {ion_stage} in the level/transition table have null values"
                f" in the columns {null_columns}. Give a value in each row. A transition without a collision"
                " strength has collstr -1, and a permitted transition has forbidden 0."
            )
            raise ValueError(msg)
        transition_filter = pl.col("forbidden") == 0
        if use_collstrengths:
            transition_filter |= pl.col("collstr") >= 0
        # default maxnlevelslower/maxnlevelsupper of 5/250 match the ARTIS defaults
        if maxnlevelslower is not None:
            transition_filter &= pl.col("lower") < maxnlevelslower
        if maxnlevelsupper is not None:
            transition_filter &= pl.col("upper") < maxnlevelsupper
        dftransitions_allenergies = dftransitions_allenergies.filter(transition_filter)

        # the solver drops the transitions outside the grid (see the docstring). The verbose output gives their
        # number, so that the user sees a grid that excludes most of the excitation channels of an ion
        dftransitions = dftransitions_allenergies.filter(
            pl.col("epsilon_trans_ev").is_between(self.engrid[0], self.engrid[-1])
        )

        if self.verbose and len(dftransitions) < len(dftransitions_allenergies):
            # the count uses an expression, as the filter does, so that it compares in Float64. A comparison of
            # the Series with a numpy float uses the dtype of the column. Then a Float32 column gave a wrong
            # count, and a Decimal column raised an error. Polars puts a nan energy above emax_ev.
            n_below_grid = dftransitions_allenergies.filter(pl.col("epsilon_trans_ev") < self.engrid[0]).height
            # the last count includes each transition with a cross section of zero. The loop below drops those
            # transitions, so the count can be above the number of stored transitions.
            print(
                f"  dropped {n_below_grid} transition(s) below emin_ev={self.engrid[0]} eV and"
                f" {len(dftransitions_allenergies) - len(dftransitions) - n_below_grid} above"
                f" emax_ev={self.engrid[-1]} eV for Z={Z} ion_stage {ion_stage}"
                f" ({len(dftransitions)} from emin_ev to emax_ev)"
            )

        if dftransitions.is_empty():
            return []

        dftransitions = dftransitions.join(
            dfpops_thision.select(pl.col("level").alias("lower"), pl.col("ion_popfrac").alias("lower_popfrac")),
            on="lower",
            how="left",
            # the row order fixes the order of the transitions, and so the order in which their
            # bands and their excitation fractions are summed
            maintain_order="left",
        )
        # the left join gives a null population to a transition whose lower level is not in the levels
        # table. Then float(None) raised a bare TypeError.
        missing_lower = dftransitions.filter(pl.col("lower_popfrac").is_null())["lower"].unique().sort().to_list()
        if missing_lower:
            msg = (
                f"the transitions of Z={Z} ion_stage {ion_stage} have the lower levels {missing_lower[:10]},"
                " which are not in the levels table. Each lower level must have a row in the levels table."
            )
            raise ValueError(msg)

        templates = []
        for transition in dftransitions.iter_rows(named=True):
            transitionkey = (transition["lower"], transition["upper"])
            try:
                xs_excitation_vec = pynonthermal.excitation.get_xs_excitation_vector(
                    self.engrid_mid, transition, use_collstrengths=use_collstrengths
                )
            except (OverflowError, ZeroDivisionError) as exc:
                # the cross section has the factor 1 / lower_g. For a permitted transition without a collision
                # strength, the oscillator strength also has the factor 1 / epsilon_trans_ev^2. A lower_g of zero or
                # a very small energy gave a bare ZeroDivisionError or OverflowError, which did not name the transition.
                msg = (
                    f"The cross section of transition {transitionkey} of Z={Z} ion_stage {ion_stage} has no finite"
                    f" value for epsilon_trans_ev={transition['epsilon_trans_ev']} eV and"
                    f" lower_g={transition['lower_g']}. The cause is a lower_g of zero or a very small energy."
                )
                raise ValueError(msg) from exc
            # get_xs_on_grid() checks the cross section (finite, non-negative, on the grid) and returns a
            # read-only copy, so custom atomic data fails here on both the fixed and the balanced path,
            # and the array that ExcitationTransition later holds cannot change
            xs_vec = get_xs_on_grid(
                xs_excitation_vec,
                self.engrid_mid,
                f"The cross section of transition {transitionkey} of Z={Z} ion_stage {ion_stage}",
            )
            if not xs_vec.any():
                continue
            templates.append(
                (
                    transitionkey,
                    _ExcitationTemplate(
                        popfrac=float(transition["lower_popfrac"]),
                        xs_vec=xs_vec,
                        epsilon_trans_ev=float(transition["epsilon_trans_ev"]),
                    ),
                )
            )

        if self.verbose:
            # the message comes after the loop, because the loop drops each transition with a cross
            # section of zero. Before the loop, the message also counted those transitions.
            print(
                f"  including Z={Z} ion_stage"
                f" {ion_stage} ({_ionstring(Z, ion_stage)}) excitation with T"
                f" {temperature} K (ntransitions {len(templates)},"
                f" maxnlevelslower {maxnlevelslower}, maxnlevelsupper"
                f" {maxnlevelsupper})"
            )
            # a level above the ionisation limit can autoionise, but the solver counts each transition
            # to it as an excitation. The level energies and the potential of the table come from one
            # data set, so the comparison uses that potential. A table without it, or with a null
            # value, uses the NIST value. The verbose output must not make a valid table fail.
            levels = ion["levels"].item()
            ionpot_ev = ion["ion_pot"].item() if "ion_pot" in ion.columns else None
            if ionpot_ev is None:
                ionpot_ev = _get_nist_ionisation_energies_ev_cached().get((Z, ion_stage))
            if ionpot_ev is not None:
                levels_above = set(levels.filter(pl.col("energy_ev") > ionpot_ev)["levelindex"].to_list())
                n_above = sum(upper in levels_above for (_, upper), _ in templates)
                if n_above:
                    print(
                        f"  {n_above} of the {len(templates)} excitations of Z={Z} ion_stage {ion_stage}"
                        f" ({_ionstring(Z, ion_stage)}) go to levels above the ionisation potential"
                        f" ({ionpot_ev:.2f} eV). The solver counts them as excitation and not as autoionisation."
                    )

        return templates

    def _add_balanced_excitation_templates(
        self, element: _BalancedElement, ion_stage: int, templates: list[tuple[t.Any, _ExcitationTemplate]]
    ) -> None:
        # record the excitation templates of one balanced ion, and add their bands to the matrix at
        # the ion's current (provisional) population. _set_balanced_populations() rescales them later.
        Z = element.Z
        # every check runs before anything is recorded, so a rejected call leaves the solver
        # unchanged. The templates of an ion and its excitationlists entry hold the same keys.
        self._check_excitation_keys(Z, ion_stage, [transitionkey for transitionkey, _ in templates])
        for _, template in templates:
            self._check_epsilon_trans(template.epsilon_trans_ev)
        if not templates:
            # no transition of the level data lies on the grid. The fixed path then records no entry,
            # and an empty entry gave a different message from get_excitation_ratecoeff().
            return
        stored = element.excitation_templates.setdefault(ion_stage, {})

        n_ion = self.ionpopdict[(Z, ion_stage)]
        unit_bands = element.excitation_unit_bands.setdefault(ion_stage, {})
        new_bands: dict[int, tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]] = {}
        transitions = self.excitationlists.setdefault((Z, ion_stage), {})
        for transitionkey, template in templates:
            stored[transitionkey] = template
            transitions[transitionkey] = template.at_population(n_ion)
            vec, k, frac = self._excitation_band_vectors(template.popfrac, template.xs_vec, template.epsilon_trans_ev)
            self._sum_excitation_bands(new_bands, vec, k, frac)

        for k, (bandvec, bandfracvec) in sorted(new_bands.items()):
            # new arrays and not a change in place, so that a failed add call can return to the arrays before it
            # (see _get_record_marks())
            if k in unit_bands:
                unit_bands[k] = (unit_bands[k][0] + bandvec, unit_bands[k][1] + bandfracvec)
            else:
                unit_bands[k] = (bandvec, bandfracvec)
            self._add_excitation_band(n_ion * bandvec, n_ion * bandfracvec, k)

    def _add_ionisation_channel_to_matrix(
        self,
        n_ion: float,
        channel: IonisationChannel,
        cache: bool = False,
        matrix: npt.NDArray[np.float64] | None = None,
    ) -> None:
        # add one channel's contribution to the ionisation term of the degradation equation
        # (KF92 equation 7): integrals of y(E') sigma_ic(E') P(E', epsilon - I),
        # using their equation 5 factorisation of the differential cross section into the channel's
        # total cross section sigma_ic (IonisationChannel.xs_grid) times the secondary-electron energy
        # distribution P of KF92 equation 4, whose integrals over epsilon are taken analytically
        # via the arctan antiderivative below. That analytic step fixes the shape of P, so a channel
        # sets only its width J and not the shape. An autoionisation channel has no such
        # distribution: its primary loses exactly ionpot_ev, so it uses the band of an excitation.
        self._require_not_solved("add ionisation")
        if self.heating_only_approximation or n_ion == 0.0 or not channel.xs_grid.any():
            # leave the ionisation loss out of the matrix. add_ionisation keeps the ion
            # registration and the channel data that the analysis reads. A zero population adds
            # nothing, and a balanced element builds the fill when its population changes.
            # A channel with no cross section on the grid, for example a shell with a potential above
            # emax_ev, also adds nothing. Each term of its fill is zero, but the fill took as much time as
            # the fill of an active shell. The channel record stays, so a rate query gives zero.
            return
        if matrix is None:
            self._sfmatrix_writes += 1
        if channel.autoionisation:
            # the band of an excitation with the transition energy ionpot_ev. The band vectors cost
            # less to make than to write, so the channel has no cached fill. The cross section is
            # zero below ionpot_ev (IonisationChannel.from_xs sets it), and add_ionisation_channel()
            # rejects a threshold above the grid, as _check_epsilon_trans() does for an excitation.
            vec, k, frac = self._excitation_band_vectors(n_ion, channel.xs_grid, channel.ionpot_ev)
            self._add_excitation_band(vec, vec * frac, k, matrix=matrix)
            # the first column with a cross section, from the array, as for the band. The middle of that
            # column is at or above ionpot_ev, so the column is not below a row of an Auger electron.
            self._subtract_auger_electrons(n_ion, channel, int(np.argmax(channel.xs_grid > 0.0)), matrix=matrix)
            return
        fill = self._channel_fills.get(channel)
        if fill is None:
            fill = self._build_channel_fill(channel)
            if cache:
                # the balance fills the channel again at every iteration. A fixed ion fills it
                # once, so its fill is not kept.
                self._channel_fills[channel] = fill

        # the matrix entries of a channel are linear in the population, so the balance calls this
        # method with the change of the population, and the rest of the fill stays the same
        prefactors = n_ion * fill.unit_prefactors
        int_eps_uppers = fill.int_eps_uppers
        atan_mean_offsets = fill.atan_mean_offsets
        atan_mean_rows = fill.atan_mean_rows.tolist()
        xsstartindex = fill.xsstartindex
        sfmatrix = self.sfmatrix if matrix is None else matrix
        npts = len(self.engrid)
        # one buffer for the products of every row, in place of two temporaries per row
        buffer = np.empty(npts)
        # Each term is the mean over one grid interval of the probability that the ionisation moves an
        # electron across the energy, as for the band of an excitation and for the rows of an Auger
        # electron. The sum of the rows times deltaen is then the exact mean energy that the primary
        # loses and that the secondary gets. A value of the probability at the row energy alone gave an
        # energy error that changed with the position of ionpot_ev between two grid points.
        for i, (cut1_full, jstart2_full) in enumerate(zip(fill.cuts1_full, fill.jstarts2_full, strict=True)):
            # first integral of the KF92 equation 7 ionisation term: primaries at endash carried
            # across en by the energy loss epsilon of an ionisation event.
            # at each endash (columns j >= jstart), the integral in epsilon ranges from
            # epsilon_lower = max(endash - en, ionpot_ev)
            # epsilon_upper = min((endash + ionpot_ev) / 2, endash)
            # and the term is the mean over the lower limits endash - en to endash - en + deltaen
            jstart = max(xsstartindex, i)
            if cut1_full > jstart:
                product = buffer[: cut1_full - jstart]
                np.subtract(
                    int_eps_uppers[jstart:cut1_full], atan_mean_offsets[jstart - i : cut1_full - i], out=product
                )
                product *= prefactors[jstart:cut1_full]
                sfmatrix[i, jstart:cut1_full] += product

            if jstart2_full < npts:
                # second integral of the KF92 equation 7 ionisation term, subtracted: an
                # ionisation by a primary above 2 * en + ionpot_ev leaves the secondary with
                # more energy than en, adding to the electrons that cross en like an extra
                # source above it.
                # endash ranges from 2 * en + ionpot_ev to SF_EMAX
                # at each endash, the integral in epsilon ranges from
                # epsilon_lower = en + ionpot_ev
                # epsilon_upper = min((endash + ionpot_ev) / 2, endash)
                # and the term is the mean over the lower limits en + ionpot_ev to en + ionpot_ev + deltaen
                product = buffer[: npts - jstart2_full]
                np.subtract(int_eps_uppers[jstart2_full:], atan_mean_rows[i], out=product)
                product *= prefactors[jstart2_full:]
                sfmatrix[i, jstart2_full:] -= product

        # the columns of each row between the two ranges, where the upper limit of epsilon is inside the
        # interval. Each row and column pair occurs one time, so one indexed write adds all of them.
        sfmatrix[fill.partial_rows, fill.partial_columns] += n_ion * fill.partial_unit_terms

        self._subtract_auger_electrons(n_ion, channel, xsstartindex, matrix=sfmatrix)

    def _subtract_auger_electrons(
        self,
        n_ion: float,
        channel: IonisationChannel,
        xsstartindex: int,
        matrix: npt.NDArray[np.float64] | None = None,
    ) -> None:
        # the Auger electrons of a channel: the extra electrons of a multiple ionisation, or all
        # electrons of an autoionisation. The fill subtracts them like the second integral. They
        # appear at one energy below the ionisation potential. Thus they are an extra source at
        # every grid energy below their energy. This is the source term of the Auger electrons in
        # equation 8 of S20. A channel with mean_auger_electron has one electron in the source term,
        # with the mean total energy of the Auger electrons of its subshell, as in ARTIS.
        # Each row is below the energy of an Auger electron, and that energy is below ionpot_ev, so
        # each row starts at xsstartindex.
        auger_rowstop, auger_lastrow_weight = self._get_auger_electron_rows(channel)
        if auger_rowstop <= 0:
            return
        if matrix is None:
            matrix = self.sfmatrix
        extra = (n_ion * self.deltaen * channel.n_auger_electrons) * channel.xs_grid[xsstartindex:]
        matrix[: auger_rowstop - 1, xsstartindex:] -= extra
        matrix[auger_rowstop - 1, xsstartindex:] -= auger_lastrow_weight * extra

    def _build_channel_fill(self, channel: IonisationChannel) -> _ChannelFill:
        # the part of the matrix fill of one channel that does not depend on the population. It
        # holds the analytic integrals over the secondary-electron distribution, and the column
        # range of each integral in each row. An autoionisation channel has no fill (see
        # _add_ionisation_channel_to_matrix).
        deltaen = self.deltaen
        ionpot_ev = channel.ionpot_ev
        J = channel.J_ev
        npts = len(self.engrid)

        # the first column with a cross section. get_energyindex_gteq() is exact, so
        # engrid[xsstartindex] >= ionpot_ev, which the column ranges below need. A built-in shell
        # above the top of the grid has a zero cross section, so its fill writes nothing.
        xsstartindex = 0 if ionpot_ev <= self.engrid[0] else self.get_energyindex_gteq(en_ev=ionpot_ev)

        # J * atan[(epsilon - ionpot_ev) / J] is the indefinite integral of
        # 1/(1 + (epsilon - ionpot_ev)^2/ J^2) d_epsilon
        # in KF92 equation 4

        # the cross section is zero wherever atan(...) is zero (energy at or below the ionisation
        # potential), so those prefactors are set to zero rather than dividing by zero
        atan_epsilon = np.arctan((self.engrid - ionpot_ev) / 2.0 / J)
        with np.errstate(divide="ignore", invalid="ignore"):
            unit_prefactors = np.divide(
                channel.xs_grid * deltaen, atan_epsilon, out=np.zeros(npts), where=atan_epsilon != 0.0
            )

        # Luke Shingles: the use of min and max on the epsilon limits keeps energies
        # from becoming unphysical. This insight came from reading the
        # CMFGEN Fortran source code (LHD12)
        # I had neglected this, so the limits of integration were incorrect. The fix didn't massively affect
        # ionisation rates or spectra, but it was a source of error that led to energy fractions not adding up to 100%.

        epsilon_uppers = np.minimum((self.engrid + ionpot_ev) / 2, self.engrid)
        # The arctan of the upper limit comes from the difference of the energies, as atan_epsilon does. For a
        # potential one rounding step below a grid point, (engrid + ionpot_ev) / 2 rounded to that grid point.
        # The limit was then two times too large, and the energy fractions did not sum to one.
        int_eps_uppers = np.arctan(np.minimum(0.5 * (self.engrid - ionpot_ev), self.engrid - ionpot_ev) / J)

        def atan_integral(epsilon: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            # the integral from ionpot_ev to epsilon of atan[(x - ionpot_ev) / J] dx. It is zero for an
            # epsilon below ionpot_ev, because no secondary has an energy below zero.
            u = np.maximum(epsilon - ionpot_ev, 0.0) / J
            integral: npt.NDArray[np.float64] = J * (u * np.arctan(u) - 0.5 * np.log1p(u * u))
            return integral

        atan_integral_uppers = atan_integral(epsilon_uppers)

        # for the resulting arrays, use index j - i corresponding to energy endash - en, so each
        # entry depends only on the column j and the offset j - i
        offsets = np.arange(npts + 1, dtype=np.float64) * deltaen
        atan_integral_offsets = atan_integral(offsets)
        atan_mean_offsets = np.diff(atan_integral_offsets) / deltaen

        # the first integral of a row is not zero while endash - en < epsilon_upper. The offset
        # rises with j at the full grid spacing against half that for epsilon_uppers, so the range
        # has at most one switch per row. A larger en only moves that switch to the right, so a
        # pointer that only moves forward finds it. The interval of a column is all below the upper
        # limit while endash - en + deltaen <= epsilon_upper, and a second pointer finds that switch.
        # For the second integral the lower limit is constant along the row, so each switch is a
        # searchsorted into the non-decreasing epsilon_uppers.
        epsilon_lowers2 = self.engrid + ionpot_ev
        atan_integral_rows = atan_integral(epsilon_lowers2)
        atan_mean_rows = (atan_integral(epsilon_lowers2 + deltaen) - atan_integral_rows) / deltaen
        jstart2_indices = np.searchsorted(epsilon_uppers, epsilon_lowers2, side="right")
        jstart2_full_indices = np.searchsorted(epsilon_uppers, epsilon_lowers2 + deltaen)

        # Python lists, because the loop reads one scalar per row, and a numpy scalar index costs
        # more than the comparison itself
        lowers1 = offsets.tolist()
        uppers = epsilon_uppers.tolist()
        cuts1_full = []
        cuts1 = []
        cut1_full = 0
        cut1 = 0  # end of the first integral's non-empty column range, clamped to jstart per row
        for i in range(npts):
            cut1_full = max(cut1_full, i, xsstartindex)
            while cut1_full < npts and lowers1[cut1_full - i + 1] <= uppers[cut1_full]:
                cut1_full += 1
            cut1 = max(cut1, cut1_full)
            while cut1 < npts and lowers1[cut1 - i] < uppers[cut1]:
                cut1 += 1
            cuts1_full.append(cut1_full)
            cuts1.append(cut1)

        # The columns where the upper limit of epsilon is inside the interval of the lower limit. Above the
        # upper limit, the atan function keeps its value at the limit. Each row has a small number of these
        # columns, so all rows go into one set of index arrays.
        def partial_terms(
            starts: npt.NDArray[np.intp],
            stops: npt.NDArray[np.intp],
            is_first_integral: bool,
        ) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], npt.NDArray[np.float64]]:
            counts = np.maximum(stops - starts, 0)
            rows = np.repeat(np.arange(npts), counts)
            columns = np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts) + starts[rows]
            if is_first_integral:
                interval_ends = (columns - rows + 1) * deltaen
                atan_integral_lowers = atan_integral_offsets[columns - rows]
            else:
                interval_ends = epsilon_lowers2[rows] + deltaen
                atan_integral_lowers = atan_integral_rows[rows]
            atan_means = (
                atan_integral_uppers[columns]
                + int_eps_uppers[columns] * (interval_ends - epsilon_uppers[columns])
                - atan_integral_lowers
            ) / deltaen
            terms = unit_prefactors[columns] * (int_eps_uppers[columns] - atan_means)
            return rows, columns, terms if is_first_integral else -terms

        row_starts = np.maximum(np.arange(npts), xsstartindex)
        rows1, columns1, terms1 = partial_terms(
            np.maximum(np.array(cuts1_full, dtype=np.intp), row_starts), np.array(cuts1, dtype=np.intp), True
        )
        # the second integral of a row starts where the first integral ends, or at the first column of the row
        rows2, columns2, terms2 = partial_terms(
            np.maximum(jstart2_indices, row_starts), np.minimum(jstart2_full_indices, npts), False
        )
        partial_rows = np.concatenate((rows1, rows2))
        partial_columns = np.concatenate((columns1, columns2))
        partial_unit_terms = np.concatenate((terms1, terms2))

        # the fill is shared by every later call for the channel, so a write must raise
        arrays = (unit_prefactors, int_eps_uppers, atan_mean_offsets, atan_mean_rows, partial_unit_terms)
        for arr in (*arrays, partial_rows, partial_columns):
            arr.flags.writeable = False

        return _ChannelFill(
            unit_prefactors=unit_prefactors,
            int_eps_uppers=int_eps_uppers,
            atan_mean_offsets=atan_mean_offsets,
            atan_mean_rows=atan_mean_rows,
            xsstartindex=xsstartindex,
            cuts1_full=cuts1_full,
            jstarts2_full=np.maximum(jstart2_full_indices, row_starts).tolist(),
            partial_rows=partial_rows,
            partial_columns=partial_columns,
            partial_unit_terms=partial_unit_terms,
        )

    def _get_auger_electron_rows(self, channel: IonisationChannel) -> tuple[int, float]:
        # the rows of the source term of the Auger electrons of a channel, as (rowstop, weight).
        # Each of them has the energy auger_electron_energy_ev / n_auger_electrons. The rows
        # [0, rowstop) lie below that energy. With the full source in each of these rows, the matrix
        # gives each Auger electron the energy engrid[rowstop], which is the grid energy at or above
        # its energy. So the last row gets the weight (energy - engrid[rowstop - 1]) / deltaen. Then
        # the matrix gives the Auger electron its true energy.
        # For rowstop 1, the weighted row gives weight * engrid[1], and calculate_frac_heating() adds
        # (1 - weight) * engrid[0] as heating. For rowstop 0, the Auger electron is at or below
        # emin_ev, and calculate_frac_heating() counts all of its energy as heating. The matrix fill
        # and calculate_frac_heating() both call this method, so they always agree.
        if channel.auger_electron_energy_ev <= 0.0:
            return 0, 0.0
        en_auger_ev = channel.auger_electron_energy_ev / channel.n_auger_electrons
        rowstop = int(np.searchsorted(self.engrid, en_auger_ev, side="left"))
        if rowstop == 0:
            return 0, 0.0
        # the grid spacing has rounding errors, so the weight is clipped to one
        return rowstop, min(1.0, (en_auger_ev - float(self.engrid[rowstop - 1])) / self.deltaen)

    @_add_transaction
    def add_ionisation(self, Z: int, ion_stage: int, n_ion: float | None) -> None:
        """Add collisional ionisation of one ion, contributing every shell with cross-section data.

        The shells enter the ionisation term of the degradation equation (KF92
        equation 7). Each ion may be added only once through this method. An n_ion of exactly zero
        registers the population of the ion and adds no channel, as for a stage of add_element(). A
        later call with n_ion=None adds the channels of the empty stage. A ValueError is raised if any shell's
        ionisation potential lies below the energy grid's emin_ev (the message gives the emin_ev
        to use instead). To add a channel that the built-in table does not hold, or to replace the
        built-in shells of an ion, use add_ionisation_channel() instead.

        n_ion:
            the ion number density in cm^-3, or None for an ion whose population the solver holds
            already (from add_element() or an earlier call). For an ion of a balanced element, the
            population then comes from the balance.
        """
        self._require_not_solved("add ionisation")
        # a bad Z or ion_stage fails here, before the atomic data is read, where the message would
        # only say that the ion has no cross-section data
        Z, ion_stage = _check_ion(Z, ion_stage, needs_electron=True)
        registered = n_ion is None
        if registered:
            # for a balanced ion the population is provisional, and solve() moves it
            n_ion = self._get_registered_population(Z, ion_stage, "n_ion")
        else:
            self._check_ion_population(Z, ion_stage, n_ion)
            if n_ion == 0.0:
                # the stage reads no table, so a stage without cross-section data can have no ions. The
                # population is registered, as add_element() and add_ion_excitation() do for a zero.
                self._register_ion_population(Z, ion_stage, 0.0)
                return
            # a Python float, because the matrix fill multiplies by it
            n_ion = float(n_ion)

        channels = self._build_builtin_channels(Z, ion_stage)

        if self.verbose:
            print(
                f"  including Z={Z} ion_stage"
                f" {ion_stage} ({_ionstring(Z, ion_stage)}) ionisation with n_ion"
                f" {n_ion:.1e} [/cm3]"
            )

        if not registered:
            self._register_ion_population(Z, ion_stage, n_ion)
            # the registered population, which can differ from n_ion within the tolerance of the check
            n_ion = self.ionpopdict[(Z, ion_stage)]

        self._apply_ion_channels(Z, ion_stage, n_ion, channels)

    @_add_transaction
    def add_ionisation_channel(
        self,
        Z: int,
        ion_stage: int,
        n_ion: float | None,
        ionpot_ev: float,
        xs_vec: npt.NDArray[np.float64] | CrossSectionFunc,
        channelkey: t.Any | None = None,
        *,
        n_ejected: int = 1,
        level_energy_ev: float = 0.0,
        auger_electron_energy_ev: float | None = None,
        autoionisation: bool | np.bool_ = False,
        extra_electron_energy_ev: float | None = None,
    ) -> None:
        """Add one collisional ionisation channel of an ion, with a custom cross section.

        The channel enters the ionisation term of the degradation equation (KF92
        equation 7) in the same way as a shell of the built-in table. Call this method as many
        times as the ion has channels. To keep the built-in shells as well, also call
        add_ionisation() for the ion; to replace them, do not call add_ionisation() for it (for a
        balanced element, add it with builtin_channels=False).

        The solver keeps the Lorentzian secondary-electron distribution of KF92
        equation 4, whose width comes from pynonthermal.collion.get_J(Z, ion_stage, ionpot_ev).
        The matrix fill integrates that distribution analytically, so the shape is not adjustable.
        An autoionisation channel (autoionisation=True) does not use that distribution.

        n_ion:
            the ion number density in cm^-3, or None for an ion whose population the solver holds
            already (from add_element() or an earlier call). A value must agree with the value
            that any other call for this ion gives. A value of exactly zero registers the
            population and adds the channel with no matrix entries, so get_ionisation_ratecoeff()
            gives the rate coefficient of the empty stage.
        ionpot_ev:
            the ionisation potential of the channel in eV, or the excitation energy of the
            autoionising level of an autoionisation channel. It must be between emin_ev and emax_ev.
            A direct ionisation must have it below engrid[-2], the start of the last interval below
            emax_ev (see below). The cross section must be zero at and below it. An autoionisation
            channel keeps its value at that energy.
        xs_vec:
            the cross sections in cm^2, either as a function of an array of energies [eV] or as an
            array at every energy of the SpencerFanoSolver.engrid_mid array (the middle of each grid
            interval). The solver keeps a read-only copy of an array, so a later write to your own
            array cannot change it. calculate_N_e() needs the cross section between these energies
            just above the ionisation potential: it calls a function there, and interpolates an array.
            An autoionisation channel uses only the values of the array, as add_excitation() does.

            A direct ionisation starts at the first grid point above ionpot_ev. The column of that grid
            point also gets the cross section of the active part, from ionpot_ev to that grid point. The
            solver calls a function at 16 energies in the active part, and it interpolates an array
            there. A value that is not finite, or that is below zero, gives an error at this call. A
            feature of the cross section that is narrower than the distance between two of the 16
            energies needs a finer grid. At other energies, a feature that is narrower than one grid
            interval also needs a finer grid.
        channelkey:
            any hashable key to identify the channel in the ion. The default is the number of
            channels that the ion already has, or the next integer that no channel uses.
        n_ejected:
            the number of electrons that one ionisation removes, so the channel takes the ion to
            ion_stage + n_ejected. The default is 1. The ionisation balance of add_element() sends
            the ions of the channel to that stage. For a balanced element below its top stage, that
            stage must be in the chain. Do not include the events of a multiple-ionisation channel in
            a single-ionisation cross section of the same ion. If you include them, the solver counts
            those events two times.
        level_energy_ev:
            the energy [eV] of the initial level above the ground state of the ion. The default is
            zero, the ground state. It must be less than the NIST ionisation potential of the ion.
            For a multiple ionisation or an autoionisation, the ion must then keep the sum of the
            NIST potentials less this energy. The default auger_electron_energy_ev increases by
            this energy. A single direct ionisation has no such check, so the level energy has no
            effect on it. n_ion stays the population of the whole ion, as for every channel. The
            channel rate uses that population. Scale the cross section by the population fraction
            of the level.
        auger_electron_energy_ev:
            the total kinetic energy [eV] of the Auger electrons of one ionisation. These are the
            n_ejected - 1 extra electrons of a direct ionisation, or all n_ejected electrons of an
            autoionisation. The default (None) comes from energy conservation: ionpot_ev plus
            level_energy_ev minus the sum of the ground-state ionisation potentials from ion_stage
            to ion_stage + n_ejected - 1 (NIST). This default needs no Auger data, but it ignores
            fluorescence and excited final states. Give a value to replace the default, for example
            the calculated energy of the Auger electrons. If the NIST data holds the potentials, the
            ion keeps at least their sum, less level_energy_ev and less
            pynonthermal.collion.MULTIPLE_IONPOT_REL_TOL. A threshold or a value that leaves the
            ion less than that gives a UserWarning, and the channel uses it. So thresholds from
            other atomic data can differ from NIST. For an ion that the NIST data does not hold,
            you must give a value.
        autoionisation:
            True for an excitation-autoionisation channel. Set ionpot_ev to the excitation energy
            of the autoionising level. The primary electron loses exactly ionpot_ev, as in
            add_excitation(). No electron has the Lorentzian distribution. All n_ejected electrons
            appear at the energy auger_electron_energy_ev / n_ejected. The default
            auger_electron_energy_ev is then the energy of the autoionising level above the
            ionisation limit. The channel counts as an ionisation of n_ejected electrons for the
            rate coefficients and the ionisation balance. The level can also emit a photon. So give
            the excitation cross section times the probability of autoionisation. Give the remainder
            to add_excitation(), with epsilon_trans_ev equal to ionpot_ev. Give an exclusive cross
            section. Do not include these events in one of these:

            - a direct-ionisation channel;
            - another add_excitation() transition;
            - the level-table excitations of the same ion.
        extra_electron_energy_ev:
            the former name of auger_electron_energy_ev. It is deprecated.

        For an inner-shell ionisation followed by Auger decay, set ionpot_ev to the potential of the
        shell. For a direct multiple ionisation, set ionpot_ev to the sum of the potentials. There is
        no Auger decay, and the extra electrons appear with zero energy.

        In a direct ionisation, the primary electron and the first ejected electron share the energy
        above ionpot_ev, as in a single ionisation. Each Auger electron appears at the energy
        auger_electron_energy_ev / n_auger_electrons, or goes to heating at or below emin_ev. The
        ionisation fraction counts ionpot_ev - auger_electron_energy_ev per ionisation. The Auger
        electrons return the rest to the electrons of the plasma.

        A direct ionisation must have ionpot_ev below engrid[-2], the start of the last interval below emax_ev.
        The column of the grid interval that contains the potential has no cross section, and no electron is
        above emax_ev. Thus a potential in the last interval below emax_ev gives a ValueError. A built-in shell
        of add_ionisation() in that interval has no ionisation and no error, as a built-in shell above emax_ev.
        An autoionisation channel with ionpot_ev above engrid_mid[-2] also has no ionisation and no error,
        because only the column above emax_ev has a cross section.

        If the neutral stage of each balanced element has only such shells, its rate is zero. With no other
        free electrons, solve() then gives the same ValueError as for shells above emax_ev.

        The option use_km1993_auger of the solver has no effect on a channel of this method. With
        that option, a built-in subshell with Auger data already holds its Auger decay. Do not add a
        channel here for the Auger decay of the same subshell. If you do, the solver counts those
        events two times. An autoionisation channel is a different event (an excitation of an inner
        electron, not its removal), so it has no overlap with the option.
        """
        self._require_not_solved("add ionisation")
        auger_electron_energy_ev = _resolve_auger_electron_energy_ev(auger_electron_energy_ev, extra_electron_energy_ev)
        Z, ion_stage = _check_ion(Z, ion_stage, needs_electron=True)
        registered = n_ion is None
        if registered:
            # for a balanced ion the population is provisional, and solve() moves it
            n_ion = self._get_registered_population(Z, ion_stage, "n_ion")
        else:
            self._check_ion_population(Z, ion_stage, n_ion)
            # a Python float, because the matrix fill multiplies by it
            n_ion = float(n_ion)

        if ionpot_ev > self.engrid[-1]:
            # the matrix fill would write nothing and the channel would be inert. The equivalent
            # excitation check is in _check_epsilon_trans().
            msg = (
                f"ionpot_ev ({ionpot_ev} eV) is above the top of the energy grid"
                f" ({self.engrid[-1]} eV), so no electron the solver represents can ionise this channel"
            )
            raise ValueError(msg)

        # IonisationChannel.from_xs() rejects an autoionisation that is not a bool, and an ionpot_ev that is not
        # greater than zero and finite. The check below skips these values, so that from_xs() names the fault.
        # The check runs before the build of the channel, so a rejected call gives no Auger warning.
        #
        # The check compares float(ionpot_ev), which is the value that the channel keeps. Else a value that
        # float() rounds to the start of the last interval below emax_ev passed the check, and the channel was
        # inert.
        if (
            _is_bool(autoionisation)
            and not autoionisation
            and not _is_bool(ionpot_ev)
            and 0.0 < ionpot_ev < math.inf
            and self.engrid[-2] <= float(ionpot_ev) <= self.engrid[-1]
        ):
            # A direct ionisation has no cross section in the column of the interval that contains ionpot_ev, or
            # that starts at it (see IonisationChannel.from_xs()). For a potential in the last interval below
            # emax_ev, only the column above emax_ev can have a cross section. That column has no electrons (see
            # sourcevec in __init__()), so the channel would be inert, as a channel above the top of the grid.
            # The start of the interval is emax_ev - deltaen. More points move it up to a maximum of emax_ev. On a
            # grid of 2 points it is emin_ev, so a larger emax_ev does not move it.
            msg = (
                f"ionpot_ev ({float(ionpot_ev)} eV) of a direct ionisation is in the last interval below emax_ev"
                f" ({self.engrid[-2]} to {self.engrid[-1]} eV). That interval has no cross section, and no electron"
                " is above the top of the energy grid, so no electron can ionise this channel. Use an energy grid"
                " with ionpot_ev below emax_ev - (emax_ev - emin_ev) / (npts - 1), the start of that interval."
                " More points help only if ionpot_ev is below emax_ev. A larger emax_ev helps only for 3 or more"
                " points."
            )
            raise ValueError(msg)

        if channelkey is None:
            channelkey = _get_default_key(
                {channel.key for channel in self._ionisation_channels.get((Z, ion_stage), [])}
            )

        # the checks of the solver run before the call builds the channel. The build gives the Auger
        # warning after its own last check, so a call that a check rejects gives only its error.
        # IonisationChannel.from_xs() rejects an ionpot_ev that is not greater than zero and finite,
        # with a message that names the fault.
        if 0.0 < ionpot_ev < math.inf:
            self._check_ionpot_above_emin(Z, ion_stage, [ionpot_ev])
        self._check_ionisation_channel_keys(Z, ion_stage, [channelkey])
        element = self._balanced_elements.get(Z)
        # IonisationChannel.from_xs() rejects an n_ejected that is not an integer
        if element is not None and _is_integer(n_ejected):
            top = element.ion_stages[-1]
            # each ionisation of the top stage leaves the chain (see _warn_top_stage_leak()). A built-in
            # channel of a lower stage can also go above the top stage, and its ion goes to the top stage.
            # A custom channel of a lower stage must end in a stage of the chain.
            if ion_stage < top < ion_stage + n_ejected:
                msg = (
                    f"the channel takes Z={Z} ion_stage {ion_stage} to ion_stage {ion_stage + n_ejected},"
                    f" but the top stage of the ionisation balance is {top}. Add recombination rate coefficients"
                    f" up to ion_stage {ion_stage + n_ejected} in add_element()."
                )
                raise ValueError(msg)

        # every check runs before anything is recorded, so a rejected call leaves the solver
        # unchanged.
        # The channel keeps a function as it is, so that from_xs() and calculate_N_e() can call it between
        # the grid points. An autoionisation channel uses only the grid values.
        channel = (
            IonisationChannel.from_xs(
                # the channel takes the cross section at the middle of each interval of this grid
                arr_enev=self.engrid,
                Z=Z,
                ion_stage=ion_stage,
                ionpot_ev=ionpot_ev,
                xs=xs_vec,
                key=channelkey,
                n_ejected=n_ejected,
                level_energy_ev=level_energy_ev,
                auger_electron_energy_ev=auger_electron_energy_ev,
                autoionisation=autoionisation,
            )
            if not isinstance(xs_vec, np.ndarray) and callable(xs_vec)
            else IonisationChannel.from_xs_grid(
                arr_enev=self.engrid,
                Z=Z,
                ion_stage=ion_stage,
                ionpot_ev=ionpot_ev,
                xs_vec=xs_vec,
                key=channelkey,
                n_ejected=n_ejected,
                level_energy_ev=level_energy_ev,
                auger_electron_energy_ev=auger_electron_energy_ev,
                autoionisation=autoionisation,
            )
        )

        if self.verbose:
            kind = "autoionisation" if channel.autoionisation else "ionisation"
            print(
                f"  including Z={Z} ion_stage {ion_stage} ({_ionstring(Z, ion_stage)})"
                f" {kind} channel {channelkey} (ionpot {ionpot_ev:.2f} eV, n_ejected {channel.n_ejected},"
                f" level energy {level_energy_ev:.2f} eV,"
                f" Auger electron energy {channel.auger_electron_energy_ev:.2f} eV) with n_ion {n_ion:.1e} [/cm3]"
            )

        if not registered:
            self._register_ion_population(Z, ion_stage, n_ion)
            # the registered population, which can differ from n_ion within the tolerance of the check
            n_ion = self.ionpopdict[(Z, ion_stage)]

        self._store_ionisation_channel(Z, ion_stage, channel)
        self._add_ionisation_channel_to_matrix(n_ion, channel, cache=Z in self._balanced_elements)

    @_add_transaction
    def add_element(
        self,
        Z: int,
        n_elem: float | None = None,
        *,
        ion_densities: Mapping[int, float] | None = None,
        ion_fractions: Mapping[int, float] | None = None,
        recomb_ratecoeffs: Mapping[int, float] | None = None,
        excitation: bool = False,
        builtin_channels: bool = True,
    ) -> None:
        """Add the ions of one element, with the rule that gives their populations.

        This is the entry point for an element. Give exactly one of the three rules:

        ion_densities:
            the number density in cm^-3 of each ion stage, keyed by ion stage. n_elem is their sum,
            so do not give it as well.
        ion_fractions:
            the fraction of the element in each ion stage, keyed by ion stage. They must lie
            between 0 and 1 and sum to one, and n_elem is required.
        recomb_ratecoeffs:
            the recombination rate coefficients in cm^3 s^-1, keyed by the ion stage that
            recombines. For each pair of adjacent stages the balance is
            n_i Gamma_i = n_{i+1} n_e alpha_{i+1}, with Gamma_i the non-thermal ionisation rate
            coefficient [s^-1] of stage i from the Spencer-Fano solution. A channel with
            n_ejected > 1 (see add_ionisation_channel()) jumps over stages, and then the balance
            holds for the flux across each cut between adjacent stages (see
            pynonthermal.ionbalance). The chain of stages runs from one below the lowest key to the
            highest key, and solve() iterates it.

            The chain has no stage above its top stage. Each ionisation of the top stage goes above
            the top stage. A built-in channel of a lower stage can also go above the top stage. Such
            an ionisation is an energy loss in the matrix. After it, the ion is in the top stage. A
            channel of add_ionisation_channel() for a lower stage must end in a stage of the chain.

            Extend the chain until few ionisations go above the top stage. If more than 1 % of the
            ionisations of the element go above the top stage, solve() gives a warning. The new top
            stage also ionises, so a longer chain can give the warning again. A coefficient outside
            the plausible range of an atomic ion also gives a warning. The balance does not include
            thermal collisional ionisation, photoionisation, or charge exchange. Thus these
            populations depend on the deposition rate density.

        Every stage gets the built-in ionisation channels, unless builtin_channels is False: then
        add the channels of each stage yourself with add_ionisation() or add_ionisation_channel()
        and n_ion=None. A stage of ion_densities or ion_fractions whose density is exactly zero
        also gets no channels, so get_ionisation_ratecoeff() gives zero for it. Add its channels
        with add_ionisation(Z, ion_stage, None) to get the rate coefficient of the empty stage.

        With excitation=True, every stage with level data also gets its bound-bound excitations, as
        with add_ion_excitation() per stage with the settings of set_atomic_data().
        Call set_temperature() first for the excitations.

        After this call, ionpopdict holds the populations of the stages. With recomb_ratecoeffs
        they are provisional (a seed concentrated in the lowest stage) until solve() runs.

        The Saha equation is not a rule here, because these populations are not in local
        thermodynamic equilibrium: non-thermal ionisation is not thermal, and no temperature
        describes it. pynonthermal.ionbalance.get_saha_ion_fractions() gives the LTE populations
        of the same gas for a comparison.

        n_elem:
            the number density of the element in cm^-3, summed over its ion stages. Every rule
            needs it except ion_densities, which gives the densities themselves.
        """
        excitation = _check_bool(excitation, "excitation")
        builtin_channels = _check_bool(builtin_channels, "builtin_channels")
        rules = {
            "ion_densities": ion_densities,
            "ion_fractions": ion_fractions,
            "recomb_ratecoeffs": recomb_ratecoeffs,
        }
        given = [name for name, rule in rules.items() if rule is not None]
        if len(given) != 1:
            msg = (
                "give exactly one of ion_densities (the densities you set), ion_fractions (their fractions of"
                f" n_elem), or recomb_ratecoeffs (the ionisation balance), but {given or 'none'} was given"
            )
            raise ValueError(msg)
        for name, rule in rules.items():
            # a sequence would give an AttributeError for .items() and not a message about the rule
            if rule is not None and not isinstance(rule, Mapping):
                msg = f"{name} must be a mapping keyed by ion stage, for example {{2: 0.3, 3: 0.7}}, but is {rule!r}"
                raise TypeError(msg)
        if ion_densities is not None:
            if n_elem is not None:
                msg = "n_elem is the sum of ion_densities, so give one or the other and not both"
                raise ValueError(msg)
        elif n_elem is None:
            msg = f"n_elem is required with {given[0]}, because the rule gives the ion stages a share of it"
            raise ValueError(msg)
        elif _is_bool(n_elem) or not 0.0 < n_elem < math.inf:
            msg = f"n_elem must be greater than zero and finite but is {n_elem}"
            raise ValueError(msg)

        if ion_fractions is not None:
            # the fractions of an element must be a share of it, so that ion_fractions and
            # ion_densities cannot describe the same populations with different totals
            if not ion_fractions:
                msg = f"Z={Z} needs at least one ion fraction"
                raise ValueError(msg)
            for ion_stage, fraction in ion_fractions.items():
                # the chained comparison also rejects nan
                if _is_bool(fraction) or not 0.0 <= fraction <= 1.0:
                    msg = f"the ion fraction of Z={Z} ion_stage {ion_stage} must be between 0 and 1 but is {fraction}"
                    raise ValueError(msg)
            # Python floats, so that the sum of half-precision fractions keeps double precision
            sum_ion_fractions = sum(float(fraction) for fraction in ion_fractions.values())
            if not math.isclose(sum_ion_fractions, 1.0, rel_tol=1e-6):
                msg = f"the ion fractions of Z={Z} must sum to one but sum to {sum_ion_fractions}"
                raise ValueError(msg)
            assert n_elem is not None
            ion_densities = {
                ion_stage: float(n_elem) * float(fraction) for ion_stage, fraction in ion_fractions.items()
            }
        elif ion_densities is not None and not ion_densities:
            msg = f"Z={Z} needs at least one ion density"
            raise ValueError(msg)

        # the rule is checked, then the excitation templates are built, and only then is the
        # element registered. So a rejected call leaves the solver unchanged and the caller can
        # repeat it, and a malformed rule gives its own message before anything reads atomic data.
        self._require_not_solved("add element")
        self._check_element_absent(Z, ", so add_element() cannot add it")
        ion_stages = _check_element_rule(Z, ion_densities, recomb_ratecoeffs)
        # Python integers and floats from here on, so that a numpy type does not reach ionpopdict
        Z = int(Z)
        if ion_densities is not None:
            ion_densities = {int(ion_stage): float(n_ion) for ion_stage, n_ion in ion_densities.items()}

        templates_of_stage = self._build_element_excitation_templates(Z, ion_stages) if excitation else None

        if recomb_ratecoeffs is not None:
            assert n_elem is not None
            # _check_element_rule() has checked every value of recomb_ratecoeffs
            self._add_balanced_element(
                _BalancedElement(
                    Z=Z,
                    n_elem=float(n_elem),
                    ion_stages=ion_stages,
                    recomb_ratecoeffs={int(ion_stage): float(alpha) for ion_stage, alpha in recomb_ratecoeffs.items()},
                ),
                builtin_channels,
            )
        else:
            assert ion_densities is not None
            self._add_element_fixed(Z, ion_densities, builtin_channels)

        if templates_of_stage is not None:
            self._apply_element_excitation_templates(Z, templates_of_stage)

    def _add_element_fixed(self, Z: int, ion_densities: Mapping[int, float], builtin_channels: bool) -> None:
        # register each stage of an element with the density that the caller gave or that its
        # fraction of n_elem gives. The bare nucleus has no ionisation channel, so it only gets a
        # population, as does every stage without the built-in channels (the caller then adds
        # channels with add_ionisation_channel() and n_ion=None).
        # build and check the channels of every stage before the first one is stored, so a stage
        # whose shells the built-in table does not hold, or whose potential lies below emin_ev,
        # leaves the solver unchanged
        # a bare nucleus has no electrons to remove, and a stage with no ions or without the
        # built-in channels gets a population only
        channels_of_stage = {
            ion_stage: (
                []
                if ion_stage == Z + 1 or not builtin_channels or n_ion == 0.0
                else self._build_builtin_channels(Z, ion_stage, warn_lotz=False)
            )
            for ion_stage, n_ion in sorted(ion_densities.items())
        }
        self._warn_lotz_stages(Z, channels_of_stage)

        for ion_stage, channels in channels_of_stage.items():
            n_ion = ion_densities[ion_stage]
            if self.verbose and channels:
                print(
                    f"  including Z={Z} ion_stage"
                    f" {ion_stage} ({_ionstring(Z, ion_stage)}) ionisation with n_ion"
                    f" {n_ion:.1e} [/cm3]"
                )
            # the population counts towards n_e and n_ion_tot even without a channel, and a
            # registered population lets the per-ion methods take n_ion=None for the stage
            self._register_ion_population(Z, ion_stage, n_ion)
            self._apply_ion_channels(Z, ion_stage, n_ion, channels)

    def _add_balanced_element(self, element: _BalancedElement, builtin_channels: bool) -> None:
        # record a checked element, give its stages a provisional population that is concentrated
        # in the lowest stage, and add its built-in ionisation channels to the matrix at that
        # population. Without the built-in channels, the caller adds the channels of each stage
        # with add_ionisation() or add_ionisation_channel() and n_ion=None.
        Z = element.Z
        # a bare nucleus has no electrons to remove, and no row in the cross-section table
        channels_of_stage = {
            ion_stage: (
                []
                if ion_stage == Z + 1 or not builtin_channels
                else self._build_builtin_channels(Z, ion_stage, warn_lotz=False)
            )
            for ion_stage in element.ion_stages
        }
        self._warn_lotz_stages(Z, channels_of_stage)

        # the channels of every stage exist now, so no later step rejects the call. Thus a rejected
        # call warns about nothing.
        for ion_stage, alpha in sorted(element.recomb_ratecoeffs.items()):
            if not RECOMB_RATECOEFF_MIN_WARN <= alpha <= RECOMB_RATECOEFF_MAX_WARN:
                _warn(
                    f"the recombination rate coefficient of Z={Z} ion_stage {ion_stage} is {alpha:.3e} cm^3 s^-1,"
                    f" outside the range {RECOMB_RATECOEFF_MIN_WARN:.0e} to {RECOMB_RATECOEFF_MAX_WARN:.0e} cm^3 s^-1"
                    " of an atomic ion. Check the units: a coefficient in m^3 s^-1 is 1e-6 of the same coefficient"
                    " in cm^3 s^-1."
                )

        if self.verbose:
            print(
                f"  including Z={Z} ion_stages {element.ion_stages[0]}-{element.ion_stages[-1]} with n_elem"
                f" {element.n_elem:.1e} [/cm3] from the ionisation/recombination balance"
            )

        self._balanced_elements[Z] = element
        # the seed populations fall by BALANCE_SEED_STAGE_RATIO from each stage to the next
        weights = [BALANCE_SEED_STAGE_RATIO**index for index in range(len(element.ion_stages))]
        weight_total = sum(weights)
        for (ion_stage, channels), weight in zip(channels_of_stage.items(), weights, strict=True):
            n_ion_guess = element.n_elem * weight / weight_total
            self._ionpopdict[(Z, ion_stage)] = n_ion_guess
            self._apply_ion_channels(Z, ion_stage, n_ion_guess, channels)
        self._n_e = None

    def _warn_lotz_stages(self, Z: int, channels_of_stage: Mapping[int, list[IonisationChannel]]) -> None:
        # one warning for every stage of an element that uses the Lotz formula
        lotz_stages = [
            ion_stage for ion_stage, channels in channels_of_stage.items() if any(channel.lotz for channel in channels)
        ]
        if lotz_stages:
            self._warn_lotz(Z, lotz_stages)

    def _get_stage_matrix(self, Z: int, ion_stage: int) -> npt.NDArray[np.float64] | None:
        # the matrix entries of every ionisation channel of one balanced stage for a unit population,
        # or None if BALANCE_STAGE_MATRIX_MAX_BYTES leaves no room for it. The fill is linear in the
        # population, so the balance adds the change of the population times this matrix. That is one
        # pass over the matrix in place of one row loop for each channel.
        stage_matrix = self._stage_matrices.get((Z, ion_stage))
        if stage_matrix is not None:
            return stage_matrix
        # a channel with no cross section on the grid adds nothing, so a stage with only such channels has no
        # unit matrix. A unit matrix of zeros took a full share of BALANCE_STAGE_MATRIX_MAX_BYTES.
        channels = [channel for channel in self._ionisation_channels.get((Z, ion_stage), []) if channel.xs_grid.any()]
        npts = len(self.engrid)
        bytes_used = sum(matrix.nbytes for matrix in self._stage_matrices.values())
        if (
            self.heating_only_approximation
            or not channels
            or bytes_used + npts * npts * 8 > BALANCE_STAGE_MATRIX_MAX_BYTES
        ):
            return None
        stage_matrix = np.zeros((npts, npts))
        for channel in channels:
            self._add_ionisation_channel_to_matrix(1.0, channel, matrix=stage_matrix)
        stage_matrix.flags.writeable = False
        self._stage_matrices[(Z, ion_stage)] = stage_matrix
        return stage_matrix

    def _set_balanced_populations(self, element: _BalancedElement, populations: Mapping[int, float]) -> None:
        # move the ions of one balanced element to new populations. Both matrix fills are linear
        # in the population, so adding the change of each population keeps the matrix equal to the
        # fixed contributions plus the current ionpopdict contributions of the balanced ions, with
        # no copy of the matrix. Each addition leaves a rounding residue of about the machine precision
        # times the population. A large decrease of a population thus needs a new fill of the matrix
        # from the records (see BALANCE_REBUILD_POPULATION_RATIO).
        if self._sfmatrix_stale:
            # the matrix does not hold the records, because a fill stopped part-way or a population lost its
            # precision (see _rebuild_sfmatrix()). Only the records change, and the next fill of the whole matrix
            # adds the new populations.
            self._set_balanced_records(element, populations)
            return
        Z = element.Z
        # The rounding residue of a stage is about the machine precision times its sum in _sfmatrix_population_sums.
        # A new population that is much smaller than that sum has no precision in the matrix. After a decrease of
        # O II from 5.7e7 to 6.9e-13 cm^-3, the residue was larger than the terms of the new population. The energy
        # sum was then below 0.9.
        precision_lost = False
        for ion_stage in element.ion_stages:
            if self.heating_only_approximation or not (
                any(channel.xs_grid.any() for channel in self._ionisation_channels.get((Z, ion_stage), []))
                or element.excitation_unit_bands.get(ion_stage, {})
            ):
                # The stage has no terms in the matrix, so its population has no residue there. A channel with
                # no cross section on the grid adds nothing (see _add_ionisation_channel_to_matrix()).
                continue
            n_old = self.ionpopdict[(Z, ion_stage)]
            n_new = populations[ion_stage]
            # the last fill gave the terms of n_old, and each change adds the larger of the two populations
            population_sum = self._sfmatrix_population_sums.get((Z, ion_stage), n_old)
            if n_new != n_old:
                population_sum += max(n_old, n_new)
            self._sfmatrix_population_sums[Z, ion_stage] = population_sum
            if n_new < BALANCE_REBUILD_POPULATION_RATIO * population_sum:
                precision_lost = True
        if precision_lost:
            # The next _solve_matrix() fills the matrix from the records, so one fill holds the changes of every
            # element. The flag comes before the records, so an interrupt of the record update also leads to that
            # fill.
            self._sfmatrix_stale = True
            self._set_balanced_records(element, populations)
            return
        deltas = {
            ion_stage: populations[ion_stage] - self.ionpopdict[(Z, ion_stage)] for ion_stage in element.ion_stages
        }
        # the stages of an element share their band widths, and a band write sweeps a strip of the
        # whole matrix, so the changes of every stage are summed per band width and written once
        bands: dict[int, tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]] = {}
        try:
            for ion_stage, delta in deltas.items():
                if delta == 0.0:
                    continue
                stage_matrix = self._get_stage_matrix(Z, ion_stage)
                if stage_matrix is not None:
                    _add_scaled_upper_triangle(self.sfmatrix, delta, stage_matrix)
                else:
                    for channel in self._ionisation_channels.get((Z, ion_stage), []):
                        self._add_ionisation_channel_to_matrix(delta, channel, cache=True)
                self._sum_unit_bands(bands, element.excitation_unit_bands.get(ion_stage, {}), delta)

            for k, (bandvec, bandfracvec) in sorted(bands.items()):
                self._add_excitation_band(bandvec, bandfracvec, k)
            # the populations change after the matrix, so the records stay as they were if a fill fails
            self._set_balanced_records(element, populations)
        except BaseException:
            # an error or an interrupt part-way through leaves a part of the change in the matrix. The next
            # update adds only the change of each population, so the next solve() fills the matrix again.
            self._sfmatrix_stale = True
            raise

    def _set_balanced_records(self, element: _BalancedElement, populations: Mapping[int, float]) -> None:
        # set the populations of a balanced element and the level populations of its excitations, with no change
        # to the matrix
        Z = element.Z
        for ion_stage in element.ion_stages:
            n_new = populations[ion_stage]
            self._ionpopdict[(Z, ion_stage)] = n_new
            templates = element.excitation_templates.get(ion_stage, {})
            if templates:
                self.excitationlists[(Z, ion_stage)] = {
                    transitionkey: template.at_population(n_new) for transitionkey, template in templates.items()
                }
        self._n_e = None

    def calculate_free_electron_density(self) -> float:
        """Get the free electron density in cm^-3 from the ion charges, ignoring override_n_e()."""
        n_e = 0.0
        for Z, ion_stage in self.ionpopdict:
            charge = ion_stage - 1
            assert charge >= 0
            n_e += charge * self.ionpopdict[(Z, ion_stage)]
        return n_e

    def override_n_e(self, n_e: float | None) -> None:
        """Use n_e [cm^-3] as the free electron density in place of the one the ion charges give.

        The free electron density enters the thermal-electron loss function (KF92
        equations 1 and 2) and the balance of an element with recomb_ratecoeffs.
        Without this call, it is the sum of the ion charges of ionpopdict, so it counts only the
        electrons of the ions that the solver holds. Give the density of your model here when other
        species that are not in the solver also give electrons.

        With a balanced element, this replaces charge neutrality: solve() then finds the
        populations at this density, and they do not have to be neutral with it. The balance of
        every pair of adjacent stages, n_i Gamma_i = n_{i+1} n_e alpha_{i+1} (or the flux across
        each cut with multiple ionisation), still holds.

        The value stays until another call changes it, and None restores the density from the ion
        charges. A call after solve() that changes the density discards the solution. The solution
        used the previous density, so call solve() again. A call with the density that the solver
        already uses keeps the solution. With a balanced element, a change between a given density
        and charge neutrality also discards the solution, because the rule of the balance changes.

        n_e:
            the free electron density in cm^-3, or None to take it from the ion charges again
        """
        # the chained comparison also rejects nan
        if n_e is not None and (_is_bool(n_e) or not 0.0 < n_e < math.inf):
            msg = f"override_n_e must be greater than zero and finite but is {n_e}"
            raise ValueError(msg)
        n_e_new = None if n_e is None else float(n_e)
        # the density of this call stays, so a pending restore of the deprecated solve() argument
        # must not replace it, also when the call gives the density that the solver already has
        self._n_e_override_before_solve = _OMITTED
        # a call that gives the density it already has changes nothing, so it keeps the solution
        if n_e_new == self._n_e_override:
            return
        # the density of the last solution. An override with the density from the ion charges keeps it.
        n_e_before = self.get_n_e() if self._solved else None
        override_before = self._n_e_override
        self._n_e_override = n_e_new
        self._n_e = None
        if not self._solved:
            return
        if self._balanced_elements and (n_e_new is None) != (override_before is None):
            # the balance finds the populations at a given density or at charge neutrality, so the last
            # solution is not a solution of the new rule, also at the same density
            rule = "charge neutrality" if n_e_new is None else "a given density"
            self._solution_discarded_by = (
                f"override_n_e(), which changed the free electron density of the ionisation balance to {rule},"
            )
        elif self.get_n_e() != n_e_before:
            # the last solution used the previous density, so it is no longer a solution of this plasma
            self._solution_discarded_by = "override_n_e(), which changed the free electron density,"

    def get_n_e(self) -> float:
        """Get the free (thermal) electron density in cm^-3.

        It is the sum of the ion charges of ionpopdict, or the density that override_n_e() gives.
        """
        if self._n_e_override is not None:
            return self._n_e_override

        if self._n_e is None:
            self._n_e = self.calculate_free_electron_density()

        return self._n_e

    @property
    def depositionratedensity_ev(self) -> float:
        """The former name of deposition_ev_per_s_per_cm3, deprecated and removed in a later release."""
        warnings.warn(
            "SpencerFanoSolver.depositionratedensity_ev is deprecated. Its name is now deposition_ev_per_s_per_cm3.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.deposition_ev_per_s_per_cm3

    def get_ion_fractions(self, Z: int) -> dict[int, float]:
        """Get the fraction of element Z in each ion stage that the solver holds, keyed by ion stage.

        The fractions are the populations in ionpopdict divided by their sum. For an element with
        recomb_ratecoeffs they are provisional until solve() runs. After a call of override_n_e() that
        discards the solution, they are the fractions of the last solution.
        """
        # the ion check of a neutral stage checks Z, so a string or a float gives its own message
        Z = _check_ion(Z, 1)[0]
        populations = {ion_stage: n_ion for (Z_ion, ion_stage), n_ion in self.ionpopdict.items() if Z_ion == Z}
        if not populations:
            msg = f"the solver holds no population for any ion of Z={Z}"
            raise ValueError(msg)
        n_elem = sum(populations.values())
        return {ion_stage: n_ion / n_elem if n_elem > 0.0 else 0.0 for ion_stage, n_ion in sorted(populations.items())}

    def get_n_ion_tot(self) -> float:
        """Get the total number density of the nuclei of every ion that the solver holds, in cm^-3."""
        n_ion_tot = 0.0
        for Z, ion_stage in self.ionpopdict:
            n_ion_tot += self.ionpopdict[(Z, ion_stage)]
        return n_ion_tot

    def solve(
        self,
        deposition_ev_per_s_per_cm3: float | None = None,
        override_n_e: float | None = None,
        *,
        balance_tol: float = 1e-4,
        depositionratedensity_ev: float | None = None,
    ) -> None:
        """Solve the Spencer-Fano equation for the deposition rate density [eV s^-1 cm^-3].

        depositionratedensity_ev is the former name of deposition_ev_per_s_per_cm3. It still works,
        with a DeprecationWarning, and a later release removes it.

        override_n_e:
            deprecated: call the override_n_e() method before solve() instead. It still works, with
            a DeprecationWarning, and it applies to this solution only. The analysis of the solution
            uses it, and the next solve() returns to the earlier density. A call of override_n_e()
            in between sets the density for the later calls too. A later release removes it.
        balance_tol:
            the relative tolerance of the non-thermal ionisation rate coefficients of the stages of
            an element with recomb_ratecoeffs. The iteration stops when the rate coefficients from
            the solution agree with the rate coefficients that gave the populations to this
            tolerance. A RuntimeError reports a balance that did not converge within
            BALANCE_MAXITER iterations. A ValueError reports a balance whose free electron density
            reached the limit of the loss function at emin_ev. After solve(), balance_iterations
            holds the number of iterations that the balance took (zero without balanced elements).

        A solve() that raises keeps the last solution of the solver: its populations, its free
        electron density, its yvec, and its analysis. A solver without a solution keeps the
        populations of the last iteration, and the methods that add ions stay open.
        """
        if depositionratedensity_ev is not None:
            warnings.warn(
                "the depositionratedensity_ev argument of solve() is deprecated. Its name is now"
                " deposition_ev_per_s_per_cm3.",
                DeprecationWarning,
                stacklevel=2,
            )
            if deposition_ev_per_s_per_cm3 is not None:
                msg = "give the deposition rate density once, as deposition_ev_per_s_per_cm3"
                raise ValueError(msg)
            deposition_ev_per_s_per_cm3 = depositionratedensity_ev
        if deposition_ev_per_s_per_cm3 is None:
            msg = "solve() needs the deposition rate density in eV s^-1 cm^-3 as deposition_ev_per_s_per_cm3"
            raise ValueError(msg)

        # every fraction and rate coefficient is divided by the deposition rate density. A zero gave a bare
        # ZeroDivisionError from inside the analysis, and a negative one silently flipped the sign of yvec
        # and of every rate coefficient while leaving the energy fractions summing to one.
        # the chained comparison (not a "<= 0.0" test) also rejects nan, whose comparisons are
        # always False, and inf, which would scale yvec to inf without ever raising
        if _is_bool(deposition_ev_per_s_per_cm3) or not 0.0 < deposition_ev_per_s_per_cm3 < math.inf:
            msg = (
                f"deposition_ev_per_s_per_cm3 must be greater than zero and finite but is {deposition_ev_per_s_per_cm3}"
            )
            raise ValueError(msg)

        if _is_bool(balance_tol) or not 0.0 < balance_tol < 1.0:
            msg = f"balance_tol must be between zero and one but is {balance_tol}"
            raise ValueError(msg)

        if override_n_e is not None:
            warnings.warn(
                "the override_n_e argument of solve() is deprecated. Call the override_n_e() method before"
                " solve() instead.",
                DeprecationWarning,
                stacklevel=2,
            )

        # every check of the arguments runs above. A call that fails below returns to this state, so a
        # failed call keeps the last solution. Before, a failed balance or loss function discarded it,
        # and a failed call with the deprecated override_n_e kept that density for every later call.
        state_before = self._get_solve_state()
        try:
            if override_n_e is not None:
                # the method validates the value. A second call in a row must keep the density that
                # override_n_e() set, not the temporary density of the call before it.
                n_e_before = (
                    self._n_e_override
                    if isinstance(self._n_e_override_before_solve, _Omitted)
                    else self._n_e_override_before_solve
                )
                self.override_n_e(override_n_e)
                self._n_e_override_before_solve = n_e_before
            elif not isinstance(self._n_e_override_before_solve, _Omitted):
                # the deprecated argument applied to the last call only, so this call takes back the
                # density that override_n_e() had set, or the ion charges if it had set none
                self.override_n_e(self._n_e_override_before_solve)
                self._n_e_override_before_solve = _OMITTED

            self._solved = False
            self._solution_discarded_by = None
            self.reset_solution_analysis()
            if self._sfmatrix_stale:
                # an earlier fill stopped part-way, or it did not start (see _rebuild_sfmatrix())
                self._rebuild_sfmatrix()

            # a Python float, because a numpy float16 or float32 makes the rate coefficients per unit
            # deposition lose precision, or overflow
            self.deposition_ev_per_s_per_cm3 = float(deposition_ev_per_s_per_cm3)
            self._n_e = None

            if self._balanced_elements:
                self._solve_ion_balance(balance_tol)
            else:
                self.balance_iterations = 0
                self._solve_matrix()

            # the output is in the guard too. An interrupt of the output, for example a KeyboardInterrupt or a
            # BrokenPipeError, then keeps the last solution.
            if self.verbose:
                n_e = self.get_n_e()
                n_ion_tot = self.get_n_ion_tot()
                x_e = n_e / n_ion_tot if n_ion_tot > 0.0 else math.inf
                print(f" n_ion_tot: {n_ion_tot:.2e} [/cm3]        (total ion density)")
                print(f"       n_e: {n_e:.2e} [/cm3]        (free electron density)")
                print(f"       x_e: {x_e:.2e}               (electrons per nucleus)")
                print(f"deposition: {self.deposition_ev_per_s_per_cm3:7.2f}  [eV/s/cm3]")

            # the last statement of the guard, so that _solved is False when the restore runs
            self._solved = True
        except BaseException:
            # also a KeyboardInterrupt, for example from an interrupt of the kernel in Jupyter. Else the last
            # solution was lost, and the add methods were open for the solved plasma.
            self._restore_solve_state(state_before)
            raise

    def _get_solve_state(self) -> dict[str, t.Any]:
        # the state that solve() changes, so that a solve() that raises can return to it. The analysis
        # gets new dicts at each reset, so the references keep the old values.
        return {
            "attributes": {name: self.__dict__[name] for name in _SOLVE_STATE_ATTRIBUTES if name in self.__dict__},
            "populations": {
                element.Z: {ion_stage: self.ionpopdict[(element.Z, ion_stage)] for ion_stage in element.ion_stages}
                for element in self._balanced_elements.values()
            },
            "ratecoeffs": {
                element.Z: element.ratecoeffs_per_deposition for element in self._balanced_elements.values()
            },
        }

    def _restore_solve_state(self, state: dict[str, t.Any]) -> None:
        # the restore of a solve() that raised (see _get_solve_state())
        attributes = state["attributes"]
        if attributes["_solved"]:
            # return to the last solution. _solved is False here, so the matrix fill is open, and the
            # populations and the matrix return together.
            elements = list(self._balanced_elements.values())
            try:
                for element in elements:
                    self._set_balanced_populations(element, state["populations"][element.Z])
                    element.ratecoeffs_per_deposition = state["ratecoeffs"][element.Z]
                if self._sfmatrix_stale:
                    # The flag is set if a fill stopped part-way, or if a population lost its precision (see
                    # _set_balanced_populations()). Then the loop above changed only the records.
                    self._rebuild_sfmatrix()
            except BaseException:
                # A second error or interrupt stopped the matrix update. The records and the solution return
                # here, and the next solve() fills the matrix again.
                self._sfmatrix_stale = True
                for element in elements:
                    self._set_balanced_records(element, state["populations"][element.Z])
                    element.ratecoeffs_per_deposition = state["ratecoeffs"][element.Z]
                self.__dict__.update(attributes)
                raise
            self.__dict__.update(attributes)
        else:
            # no solution to return to. The populations of the last iteration stay for a diagnosis, and
            # only the free electron density of the caller returns.
            self._n_e_override = attributes["_n_e_override"]
            self._n_e_override_before_solve = attributes["_n_e_override_before_solve"]
            self._n_e = None

    def _solve_matrix(self) -> None:
        # solve the matrix equation at the current populations and free electron density, and set yvec
        if self._sfmatrix_stale:
            # a fill stopped part-way, or a population lost its precision (see _set_balanced_populations())
            self._rebuild_sfmatrix()
        n_e = self.get_n_e()
        if n_e <= 0.0:
            # without free electrons there is no thermal loss channel, so electrons below the lowest
            # ionisation/excitation threshold have nowhere to deposit their energy and those rows of
            # the Spencer-Fano matrix are all zero
            if not self.ionpopdict:
                reason = "the solver holds no ion"
            elif any(ion_stage > 1 for _, ion_stage in self.ionpopdict):
                reason = "every ionised stage that the solver holds has a population of zero"
            else:
                reason = "every ion that the solver holds is neutral"
            msg = (
                f"the free electron density is zero because {reason}. The Spencer-Fano"
                " equation is singular without a thermal electron loss channel, so add an ionised stage"
                " with add_ionisation() or call override_n_e()."
            )
            raise ValueError(msg)

        # the free-electron loss term is diagonal-only, so it is passed to the solver as a 1D
        # vector rather than copying the whole npts x npts matrix just to modify its diagonal
        # the lowest grid interval holds the electrons down to engrid[0], so the loss function must be valid at
        # that energy. The call raises a ValueError if it is not.
        electronlossfunction(float(self.engrid[0]), n_e)
        # the loss function of row i is at the middle of the grid interval above the row energy, as are the
        # cross sections of column i (see engrid_mid)
        lossvec = _get_lossvec(self.engrid_mid, n_e)

        # each matrix row is the integral form of the degradation equation (KF92 equation 7, and
        # LHD12 equation 2) at one grid energy. rhsvec holds the integrated source term. Every
        # process moves electrons to lower energies, so y(E) depends only on y at higher energies
        # (KF92). Thus only the matrix columns j >= i have entries, and the matrix is upper
        # triangular. KF92 solve it with a "standard matrix technique" that they do not name.
        # Back-substitution from the highest energy down uses the triangular form, and it is much
        # faster than a general LU solve.
        if self.heating_only_approximation:
            # the matrix is zero, so the loss function alone is the diagonal of the equation, and each row
            # gives its y with one division. The triangular solve gave the same y from a matrix of zeros.
            # The division broadcasts a right-hand side of a different shape, and the triangular solve raised
            # for one. The other checks are those of solve_upper_triangular(), so a bad value raises as it
            # does there.
            if np.shape(self.rhsvec) != lossvec.shape:
                msg = f"rhsvec has the shape {np.shape(self.rhsvec)}, but the energy grid has the shape {lossvec.shape}"
                raise ValueError(msg)
            yvec_reference = self.rhsvec / _check_triangular_inputs(None, self.rhsvec, lossvec)
        else:
            yvec_reference = solve_upper_triangular(self.sfmatrix, self.rhsvec, diag_add=lossvec)
        self.yvec = yvec_reference * self.deposition_ev_per_s_per_cm3 / self.E_init_ev
        # the caller reads the solution, and every fraction and rate coefficient integrates it, so an
        # in-place write would silently change them. A write must raise at the mutation site, as for engrid.
        self.yvec.flags.writeable = False

    def _solve_ion_balance(self, balance_tol: float) -> None:
        # find the populations of the balanced elements and the free electron density, and solve the
        # matrix equation at them. On return, yvec, ionpopdict, and the matrix agree with each other.
        elements = list(self._balanced_elements.values())

        # a stage without an ionisation channel has no ionisation rate, so the balance would leave every
        # ion in that stage or below. That is a missing add_ionisation() or add_ionisation_channel()
        # call, not a result.
        for element in elements:
            for ion_stage in element.ion_stages[:-1]:
                if not self._ionisation_channels.get((element.Z, ion_stage), []):
                    msg = (
                        f"Z={element.Z} ion_stage {ion_stage} of the ionisation balance has no ionisation channel."
                        " Add its channels with add_ionisation(Z, ion_stage, None) or"
                        " add_ionisation_channel(Z, ion_stage, None, ...)."
                    )
                    raise ValueError(msg)

        # The loss function is valid only below this free electron density (see _solve_matrix()).
        n_e_limit = _get_n_e_limit(float(self.engrid[0]))
        # A trial step at or above this density becomes a reduced step (see BALANCE_N_E_LIMIT_RTOL). The root of
        # charge neutrality and the charge sum of the populations are then on the same side of the limit.
        n_e_max = (1.0 - BALANCE_N_E_LIMIT_RTOL) * n_e_limit
        # a first solve has no ionisation rates yet, so one solution at the provisional populations
        # gives them. A later solve starts from the rates of the last solution: at fixed populations
        # the rates are proportional to the deposition rate density. The populations of a solution with
        # override_n_e() do not have to be charge neutral, so they can give a density at or above n_e_max.
        # A solve that stopped at the limit also leaves such populations. They leave no space for a reduced
        # step, so a later solve then starts again with the seed below.
        start_again = self._n_e_override is None and self.calculate_free_electron_density() >= n_e_max
        if start_again or any(element.ratecoeffs_per_deposition is None for element in elements):
            if self._n_e_override is None:
                # The provisional populations of a dense gas can put the free electron density above
                # the limit of the loss function. Only the ions above the lowest stage of a balanced
                # element can move, so the density has a part that stays and a part that the seed can
                # reduce. The fixed populations and an explicit free electron density do not change.
                n_e_seed = sum(
                    (ion_stage - element.ion_stages[0]) * self.ionpopdict[(element.Z, ion_stage)]
                    for element in elements
                    for ion_stage in element.ion_stages
                )
                n_e_min = self.get_n_e() - n_e_seed
                scale = 1.0
                while n_e_min < n_e_max <= n_e_min + scale * n_e_seed:
                    scale *= BALANCE_SEED_STAGE_RATIO
                if scale < 1.0:
                    for element in elements:
                        populations = {
                            ion_stage: scale * self.ionpopdict[(element.Z, ion_stage)]
                            for ion_stage in element.ion_stages[1:]
                        }
                        populations[element.ion_stages[0]] = element.n_elem - sum(populations.values())
                        self._set_balanced_populations(element, populations)
            self._solve_matrix()
            for element in elements:
                if start_again or element.ratecoeffs_per_deposition is None:
                    element.ratecoeffs_per_deposition = self._balanced_ratecoeffs_per_deposition(element)

        # the ionisation rate coefficients per unit deposition rate density that give the populations,
        # keyed by Z, then by the ion stage and n_ejected. The loop mixes them in log space.
        mixed_rates: dict[int, dict[int, dict[int, float]]] = {}
        for element in elements:
            assert element.ratecoeffs_per_deposition is not None
            mixed_rates[element.Z] = {
                ion_stage: dict(rates) for ion_stage, rates in element.ratecoeffs_per_deposition.items()
            }

        # only the balanced ions move in the loop below, so the charge of the fixed ions is
        # the same at every iteration
        n_e_fixed = sum(
            (ion_stage - 1) * n_ion
            for (Z, ion_stage), n_ion in self.ionpopdict.items()
            if Z not in self._balanced_elements
        )

        # The populations of a trial step can give a density at or above n_e_max when the solution is below
        # it. The loop then takes a reduced step.
        # the part of the trial step that the last iteration took
        step = 1.0
        max_residual = math.inf
        # the history of Anderson acceleration (Walker & Ni 2011) of the fixed-point map in ln(rate)
        history_x: list[npt.NDArray[np.float64]] = []
        history_f: list[npt.NDArray[np.float64]] = []
        for iteration in range(1, BALANCE_MAXITER + 1):
            self.balance_iterations = iteration
            cut_coeffs = {element.Z: self._balanced_cut_coeffs(element, mixed_rates[element.Z]) for element in elements}
            if self._n_e_override is not None:
                # the caller gives the free electron density, so the populations follow the cut
                # coefficients at that density and charge neutrality does not have to hold
                n_e = self._n_e_override
            else:
                if n_e_fixed == 0.0 and all(
                    element.ion_stages[0] == 1 and not any(cut_coeffs[element.Z][0]) for element in elements
                ):
                    # no ion leaves the neutral stage, so the gas has no free electrons
                    msg = (
                        "the non-thermal ionisation rate of the neutral stage of every balanced element is zero, so"
                        " the free electron density is zero. The cross sections of those stages are zero at every"
                        f" energy of the grid below emax_ev ({self.engrid[-1]} eV)."
                    )
                    raise ValueError(msg)
                n_e = solve_charge_neutral_n_e_cuts(
                    n_e_fixed,
                    [(element.n_elem, element.ion_stages[0], cut_coeffs[element.Z]) for element in elements],
                )
            # the part of the trial step that the loop takes
            step = 1.0
            if self._n_e_override is None and n_e >= n_e_max:
                # The free electron density is linear in the populations. A part of the step from the
                # current populations to the trial populations thus gives a density between the two. The
                # reduced step ends half-way between the current density and the limit. A trial step that ends
                # below that point stays a full step.
                n_e_current = self.calculate_free_electron_density()
                if n_e_current >= n_e_max:
                    # The reduced steps brought the density to the limit. The solution can be at the limit or
                    # above it. A solution very near the limit and below it can also give this error.
                    msg = (
                        f"the ionisation balance did not converge in {iteration} iterations: the last trial step gave"
                        f" a free electron density at or above {n_e_limit:.4e} cm^-3. That density is the limit of the"
                        f" free-electron loss function at emin_ev ({self.engrid[0]} eV), where the Coulomb logarithm"
                        " is zero. The solution can be at the limit or above it, or it can be very near the limit and"
                        " below it. Raise emin_ev for a denser plasma. A solver with an earlier solution returns to"
                        " it. Else the populations of the last iteration stay in ionpopdict, and they are not a"
                        " solution."
                    )
                    raise ValueError(msg)
                step = min(1.0, 0.5 * (n_e_limit - n_e_current) / (n_e - n_e_current))
            for element in elements:
                fractions = get_ion_fractions_cuts(cut_coeffs[element.Z], n_e)
                populations = {
                    ion_stage: element.n_elem * frac
                    for ion_stage, frac in zip(element.ion_stages, fractions, strict=True)
                }
                if step < 1.0:
                    populations = {
                        ion_stage: (1.0 - step) * self.ionpopdict[(element.Z, ion_stage)] + step * n_trial
                        for ion_stage, n_trial in populations.items()
                    }
                self._set_balanced_populations(element, populations)

            # the loss function takes n_e from ionpopdict (or the override), so the populations and the
            # loss term agree to machine precision whatever the tolerance of the root find
            self._solve_matrix()

            if step < 1.0:
                # The mixed rate coefficients did not give the populations of the matrix. The residual thus has
                # no meaning for this step, and the history of the acceleration does not apply. The next
                # iteration starts from the rate coefficients of this solution.
                max_residual = math.inf
                history_x.clear()
                history_f.clear()
                for element in elements:
                    element.ratecoeffs_per_deposition = self._balanced_ratecoeffs_per_deposition(element)
                    mixed_rates[element.Z] = {
                        ion_stage: dict(rates) for ion_stage, rates in element.ratecoeffs_per_deposition.items()
                    }
                if self.verbose:
                    print(
                        f"  ionisation balance iteration {iteration}: the trial n_e {n_e:.4e} [/cm3] is at or above the"
                        f" limit {n_e_limit:.4e} of the loss function. The step is {step:.3e} of the trial step."
                    )
                continue

            # the residual compares the rate coefficients that the new solution gives with the rate
            # coefficients that gave the populations in the matrix. At convergence the populations,
            # yvec, and the matrix agree, and the flux across every cut is zero to the tolerance.
            # The same loop mixes the rate coefficients in log space for the next iteration. A zero
            # rate coefficient comes from a zero cross section on the grid below emax_ev, so it stays zero.
            max_residual = 0.0
            # the rate coefficients that are greater than zero, as (rates_mixed, n_ejected), with
            # ln(old) and ln(new)
            slots: list[tuple[dict[int, float], int]] = []
            ln_old: list[float] = []
            ln_new: list[float] = []
            for element in elements:
                element.ratecoeffs_per_deposition = self._balanced_ratecoeffs_per_deposition(element)
                for ion_stage, rates_new in element.ratecoeffs_per_deposition.items():
                    rates_mixed = mixed_rates[element.Z][ion_stage]
                    for n_ejected, rate_new in rates_new.items():
                        rate_old = rates_mixed[n_ejected]
                        if rate_new != rate_old:
                            max_residual = max(max_residual, abs(rate_new - rate_old) / max(rate_new, rate_old))
                        if rate_new == 0.0 or rate_old == 0.0:
                            rates_mixed[n_ejected] = 0.0
                        else:
                            slots.append((rates_mixed, n_ejected))
                            ln_old.append(math.log(rate_old))
                            ln_new.append(math.log(rate_new))
            x = np.array(ln_old)
            f = np.array(ln_new) - x
            if history_x and len(history_x[-1]) != len(x):
                history_x.clear()
                history_f.clear()
            history_x.append(x)
            history_f.append(f)
            del history_x[: -BALANCE_ANDERSON_DEPTH - 1], history_f[: -BALANCE_ANDERSON_DEPTH - 1]
            x_next = x + BALANCE_MIXING_WEIGHT * f
            if len(history_x) > 1:
                delta_x = np.diff(np.array(history_x), axis=0).T
                delta_f = np.diff(np.array(history_f), axis=0).T
                gamma = np.linalg.lstsq(delta_f, f, rcond=None)[0]
                x_anderson = x_next - (delta_x + BALANCE_MIXING_WEIGHT * delta_f) @ gamma
                if np.isfinite(x_anderson).all():
                    # a step limit keeps a poor least-squares fit from a jump of many decades
                    x_next = x + np.clip(x_anderson - x, -BALANCE_ANDERSON_MAX_LN_STEP, BALANCE_ANDERSON_MAX_LN_STEP)
            for (rates_mixed, n_ejected), ln_rate in zip(slots, x_next, strict=True):
                rates_mixed[n_ejected] = math.exp(ln_rate)

            if self.verbose:
                print(f"  ionisation balance iteration {iteration}: n_e {n_e:.4e} [/cm3], residual {max_residual:.2e}")
                for element in elements:
                    fractions = " ".join(
                        f"{ion_stage}: {self.ionpopdict[(element.Z, ion_stage)] / element.n_elem:.4e}"
                        for ion_stage in element.ion_stages
                    )
                    print(f"    Z={element.Z} ion fractions {fractions}")

            if max_residual <= balance_tol:
                for element in elements:
                    rates = element.ratecoeffs_per_deposition
                    assert rates is not None
                    cuts = self._balanced_cut_coeffs(element, rates)
                    for ion_stage, cut in zip(element.ion_stages[:-1], cuts, strict=True):
                        if sum(rates[ion_stage].values()) > 0.0:
                            continue
                        # the residual of two zeros is zero, so the loop would call this convergence
                        # although no ion leaves this stage by ionisation. A cut with no term also
                        # leaves every stage above it empty.
                        consequence = (
                            ", so the balance leaves every stage above it empty."
                            if not any(c > 0.0 for c in cut)
                            else ". Only a multiple ionisation from a lower stage fills the stages above it."
                        )
                        _warn(
                            f"the non-thermal ionisation rate of Z={element.Z} ion_stage {ion_stage} is zero"
                            f"{consequence} Its cross sections are zero at every energy of the grid below emax_ev."
                        )
                break
        else:
            # a reduced step has no residual (see above), so the message gives the cause of the reduced step
            cause = (
                f"the last iteration took a reduced step below the limit {n_e_limit:.4e} cm^-3 of the loss function."
                if step < 1.0
                else (
                    f"the largest relative change of an ionisation rate coefficient is {max_residual:.2e}"
                    f" (balance_tol {balance_tol})."
                )
            )
            msg = (
                f"the ionisation balance did not converge in {BALANCE_MAXITER} iterations: {cause} A solver with"
                " an earlier solution returns to it. Else the populations of the last iteration stay in"
                " ionpopdict, and they are not a solution."
            )
            raise RuntimeError(msg)

        for element in elements:
            self._warn_top_stage_leak(element)

    def _balanced_cut_coeffs(
        self, element: _BalancedElement, ratecoeffs_per_deposition: Mapping[int, Mapping[int, float]]
    ) -> list[list[float]]:
        # the cut coefficients C_{j,i} [cm^-3] of pynonthermal.ionbalance.get_ion_fractions_cuts() at
        # the deposition rate density of the solution. The index of a stage in the chain is its
        # offset from the lowest stage. Cut j lies between the stages of index j and j + 1, and an
        # ionisation of stage i with n_ejected > j - i crosses it. The chain has no cut above the top
        # stage. Thus an ionisation that goes above the top stage puts its ion in the top stage, as in
        # ARTIS.
        deposition = self.deposition_ev_per_s_per_cm3
        stages = element.ion_stages
        cuts = []
        for j in range(len(stages) - 1):
            alpha = element.recomb_ratecoeffs[stages[j + 1]]
            cuts.append(
                [
                    sum(
                        ratecoeff
                        for n_ejected, ratecoeff in ratecoeffs_per_deposition[stages[i]].items()
                        if n_ejected > j - i
                    )
                    * deposition
                    / alpha
                    for i in range(j + 1)
                ]
            )
        return cuts

    def _balanced_ratecoeffs_per_deposition(self, element: _BalancedElement) -> dict[int, dict[int, float]]:
        # the ionisation rate coefficient per unit deposition rate density of each stage below the top,
        # keyed by n_ejected
        return {
            ion_stage: {
                n_ejected: self._calculate_ionisation_ratecoeff(element.Z, ion_stage, n_ejected)
                / self.deposition_ev_per_s_per_cm3
                for n_ejected in sorted(
                    {channel.n_ejected for channel in self._ionisation_channels.get((element.Z, ion_stage), [])}
                )
            }
            for ion_stage in element.ion_stages[:-1]
        }

    def _warn_top_stage_leak(self, element: _BalancedElement) -> None:
        # The chain has no stage above its top stage. Each ionisation of the top stage leaves the chain.
        # An ionisation of a lower stage that goes above the top stage also leaves the chain. The rate
        # of these ionisations must be small compared with the total ionisation rate of the element
        # (see BALANCE_TOP_STAGE_LEAK_WARN_FRACTION).
        Z = element.Z
        top = element.ion_stages[-1]
        # the balance already holds the rate coefficient per unit deposition of every stage below
        # the top, from the same solution, so only the top stage needs a new integral
        assert element.ratecoeffs_per_deposition is not None
        deposition = self.deposition_ev_per_s_per_cm3
        rate_total = 0.0
        rate_lower_leaving = 0.0
        # The stage that the longer chain must reach. A channel of the top stage counts also with a rate
        # of zero. In the longer chain, that stage is a lower stage, and a channel of
        # add_ionisation_channel() for a lower stage must end in a stage of the chain. A built-in
        # channel of a lower stage has no such rule, so it counts only if its ionisations occur.
        stage_needed = top + max(
            (channel.n_ejected for channel in self._ionisation_channels.get((Z, top), [])), default=1
        )
        for ion_stage in element.ion_stages[:-1]:
            for n_ejected, ratecoeff in element.ratecoeffs_per_deposition[ion_stage].items():
                rate = self.ionpopdict[(Z, ion_stage)] * ratecoeff * deposition
                rate_total += rate
                if ion_stage + n_ejected > top:
                    rate_lower_leaving += rate
                    if rate > 0.0:
                        stage_needed = max(stage_needed, ion_stage + n_ejected)
        rate_top = self.ionpopdict[(Z, top)] * self._calculate_ionisation_ratecoeff(Z, top)
        rate_total += rate_top
        rate_leaving = rate_top + rate_lower_leaving
        if rate_leaving > BALANCE_TOP_STAGE_LEAK_WARN_FRACTION * rate_total:
            _warn(
                f"the ionisations that go above the top stage {top} of Z={Z} have a rate of {rate_leaving:.2e}"
                f" /s/cm3. The ionisations of the top stage give {rate_top:.2e} /s/cm3. The ionisations of the"
                f" lower stages that go above the top stage give {rate_lower_leaving:.2e} /s/cm3."
                f" The total ionisation rate of the element is {rate_total:.2e} /s/cm3."
                f" Thus {rate_leaving / rate_total:.1%} of the ionisation events of the element leave the chain."
                f" Extend the chain with recombination rate coefficients up to ion stage {stage_needed}."
            )

    def calculate_nt_frac_excitation_ion(self, Z: int, ion_stage: int) -> float:
        """Calculate the share of the deposited energy that goes to the excitations of one ion (KF92 equation 9).

        The value is the sum over the transitions of the ion. An ion that the solver holds without
        excitations gives zero.
        get_frac_excitation_ion() gives the same value from the analysis of the solution.
        """
        self._require_solved()
        if (Z, ion_stage) not in self.excitationlists:
            # zero for an ion that the solver holds without excitations. An ion that the solver does
            # not hold raises, as in get_frac_excitation_ion(), and does not give 0.0.
            return self._get_ion_result(dict.fromkeys(self._get_all_ions(), 0.0), Z, ion_stage, "excitation fraction")

        # integral in KF92 equation 9, but summed over all transitions for given ion
        deltaen = self.deltaen
        npts = len(self.engrid)

        xs_excitation_vec_sum_alltrans = np.zeros(npts)

        for trans in self.excitationlists[(Z, ion_stage)].values():
            xs_excitation_vec_sum_alltrans += trans.levelnumberdensity * trans.epsilon_trans_ev * trans.xs_vec

        return float(np.dot(xs_excitation_vec_sum_alltrans, self.yvec) * deltaen / self.deposition_ev_per_s_per_cm3)

    @staticmethod
    def _npts_subgrid(width_ev: float, J: float) -> int:
        # nodes for a sub-grid spanning width_ev, given that the integrand varies on the scale of J.
        # Odd, so that a Simpson-style rule would see whole panels.
        npts = int(np.clip(NPTS_SUBGRID_PER_J * width_ev / J, NPTS_SUBGRID_MIN, NPTS_SUBGRID_MAX))

        return npts + 1 - npts % 2

    @staticmethod
    def _integrate_shell_secondaries(
        arr_e_p: npt.NDArray[np.float64],
        arr_y: npt.NDArray[np.float64],
        arr_xs: npt.NDArray[np.float64],
        e_s: npt.NDArray[np.float64] | float,
        ionpot_ev: float,
        J: float,
    ) -> float:
        # The integrand shared by both ionisation integrals of KF92 equation 11 (the same
        # integrals appear in their differential equation 6): y(E') sigma(E') P(e_s, E')
        # over the primary energies arr_e_p. Both use E' as the variable of integration, since the first
        # one's epsilon differs from it only by a constant. Each caller supplies y and the cross section
        # however is cheapest for its own nodes: off the grid they have to be evaluated, but on it the
        # solution and the cached cross sections can be sliced directly.
        arr_psecondary = pynonthermal.collion.Psecondary_vec(e_p=arr_e_p, e_s=e_s, ionpot_ev=ionpot_ev, J=J)

        return float(np.trapezoid(arr_y * arr_xs * arr_psecondary, arr_e_p))

    def calculate_N_e(self, energy_ev: float) -> float:
        """Get N(E), the rate per volume at which electrons appear at energy_ev (KF92 equation 11).

        The method is for an energy at or below emin_ev, where KF92 equation 11 applies. Above
        emin_ev the value does not include the source electrons at the top of the grid.
        N(E) does not include the Auger electrons (the extra electrons of a
        multiple ionisation, and the electrons of an autoionisation). calculate_frac_heating() adds
        the energy of those electrons at or below emin_ev in a different term.

        The ionisation integrals of each channel use a lowest energy. It is the larger of 1e-6 emin_ev
        (N_E_ZERO_ENERGY_EMIN_FRACTION) and 1e-11 times the ionisation potential of the channel
        (N_E_ZERO_ENERGY_IONPOT_FRACTION). For an energy below the lowest energy, these integrals are equal
        to their values at the lowest energy. The terms of the excitations and of the autoionisation
        channels use the energy of the call.

        N(0) is approximately equal to the limit from positive energies if each ionisation cross section
        increases linearly from zero at or above its ionisation potential. The built-in ionisation cross
        sections do this. A square root at the ionisation potential also gives a finite limit, and N(0) is
        approximately equal to that limit.

        The integrand of an ionisation integral can have a step at the ionisation potential. A cross section
        function with a step there can give it. An array of a smooth cross section can also give it, because
        the method interpolates the array linearly between the energies of engrid_mid. N(E) then increases
        as E decreases, and the limit at zero energy is infinite. N(0) is then the value at the lowest energy,
        and it is not a limit. For a cross section that increases from zero at the ionisation potential, give
        a function and not an array.

        calculate_frac_heating() does not call this method. It adds an energy for the electrons that
        appear below emin_ev, and that energy is not the integral of E N(E) from zero to emin_ev. The
        energy also has a part from the electrons that appear in the first grid interval above emin_ev.

        For an excitation or an autoionisation, the method interpolates the product of y and the cross
        section between the middle energies (engrid_mid). The cross section of the grid is zero at
        each middle energy below the energy loss. Between the last of these energies and the next middle
        energy, the method does not interpolate. It uses the product at the next middle energy, because
        a cross section usually starts with a step at the energy loss. If a cross section increases from
        zero at the energy loss, the term there is too large.

        A custom cross section can start above the energy loss. The method then interpolates the product
        from the zero at the last middle energy below the start. Thus the term is too large just below the
        start, where the true term is zero. The term is too small just above a step at the start. If the
        energy loss and the start are between the same two middle energies, the method gives the full
        product below the start. That false term is larger, e.g. by a factor of 2 in the centre between the
        two energies.

        The interval of the last column starts at emax_ev, and it has no electrons. From engrid_mid[-2], the
        middle of the last interval below emax_ev, up to emax_ev, the method uses the product at engrid_mid[-2]
        and does not interpolate. The cross section of the grid is zero at engrid_mid[-2] if the energy loss is
        above it. Thus an excitation or an autoionisation with such an energy loss adds nothing to N(E).
        """
        # both this method and calculate_frac_heating() read yvec, which exists only after solve()
        self._require_solved()
        # the chained comparison also rejects nan. A negative energy gave a positive N(E), and nan gave zero.
        if _is_bool(energy_ev) or not 0.0 <= energy_ev < math.inf:
            msg = f"energy_ev must be at least zero and finite but is {energy_ev}"
            raise ValueError(msg)
        # a Python float, because a numpy float16 energy makes the limits of the sub-grids float16
        return self._calculate_N_e(float(energy_ev))

    def _calculate_N_e(self, energy_ev: float) -> float:
        # N(E) of calculate_N_e(). calculate_frac_heating() does not use it: the energy below E_0 comes
        # from the terms of the matrix (see the derivation in calculate_frac_heating()).
        # N(E) of KF92 equation 11: the rate at which electrons appear at an
        # energy E below the solved grid. Its three terms are electrons that excited an ion
        # from E + epsilon_trans, primaries degraded by an ionisation energy loss (with the
        # equation's lambda limit computed as enlambda below), and the secondaries of
        # ionisations by primaries above 2E + I.
        # not valid for energy > E_0
        N_e = 0.0
        e_min = float(self.engrid[0])
        e_max = float(self.engrid[-1])
        # N(E) at zero energy is approximately its limit from positive energies. At exactly zero, the second
        # ionisation integral starts at the ionisation potential, where the secondary-electron distribution is
        # singular and the cross section is zero. The quadrature cannot use that point. At a very small energy,
        # the sum 2E + I loses the digits of E. Thus each channel uses a lowest energy in its ionisation
        # integrals (see N_E_ZERO_ENERGY_EMIN_FRACTION). An earlier version of the method gave zero at E = 0.
        #
        # For the built-in cross sections, the relative difference of N(0) from the limit is approximately
        # 1e-6 emin_ev (dN/dE)/N. It was at most 7e-6 for emin_ev up to 16 eV, and up to 2e-4 for O VIII with
        # emin_ev = 500 eV. This limit is the limit of the quadrature. With finer sub-grids, N(0) changed by
        # up to 4e-3. The docstring of calculate_N_e() describes the error for other cross sections.
        #
        # The terms of the excitations and of the autoionisation channels have no such point, so they use
        # the energy of the call.
        energy_band_ev = energy_ev
        e_mid_min = float(self.engrid_mid[0])
        deltaen = float(self.deltaen)
        # the last interval below e_max. The interval of the last column is above e_max, and yvec is zero there.
        lastindex = len(self.engrid) - 2
        # the energy loss of the channel of the next y_times_xs() call. Set it before each call.
        loss_ev = 0.0

        def y_times_xs(en_ev: float, xsvec: npt.NDArray[np.float64]) -> float:
            # the product of y and a cross section at an energy of the grid range, or zero outside the
            # grid. The solver holds y and the cross section at the middle energies of the grid
            # intervals (engrid_mid). This function interpolates the product linearly between these
            # energies. Below the first middle energy, the values of the first grid interval apply. Above
            # the middle of the last interval below e_max, the values of that interval apply up to e_max.
            # Thus a channel with its energy loss above that middle energy has no term.
            #
            # The cross section is zero at each middle energy below the energy loss. That zero is not the
            # value at the energy loss, because each built-in cross section of an excitation starts with a
            # step. Above the last such energy, this function thus uses the product at the next middle
            # energy. A linear interpolation from the zero gave a term that was too small just above the
            # energy loss. If deltaen is much larger than emin_ev, most terms had this error at each E up
            # to emin_ev. A zero at or above the energy loss is a value of a custom cross section, so the
            # function interpolates from it.
            #
            # The product is the quantity of the matrix, as in _get_y_weighted_by_xs(). Below a
            # threshold, y does not have the loss of that channel. At a low free electron density, y can
            # thus be much larger than y above the threshold. An interpolation of y and of the cross
            # section one by one multiplied that large y by the cross section above the threshold. The
            # test in test_n_e_threshold.py shows this error. On its 102-point grid, N(0.1 eV) was 74
            # times the correct value.
            #
            # This function does not call np.interp. It runs once for each transition at each call of
            # calculate_N_e(), and there the call overhead of np.interp costs more than the arithmetic.
            # The grid is uniform, so the index and the weight are exact.
            if not e_min <= en_ev <= e_max:
                return 0.0
            pos = max((en_ev - e_mid_min) / deltaen, 0.0)
            i = int(pos)
            if i >= lastindex:
                # above the middle of the last interval below e_max, the values of that interval apply
                return float(self.yvec[lastindex] * xsvec[lastindex])
            weight = pos - i
            if weight > 0.0 and xsvec[i] == 0.0 and self.engrid_mid[i] < loss_ev:
                # the energy loss is in this interval, so use the product at the upper energy
                weight = 1.0
            product_lower = self.yvec[i] * xsvec[i]
            return float(product_lower + weight * (self.yvec[i + 1] * xsvec[i + 1] - product_lower))

        # With a value below 2, the part of the second integral on the grid read the first column of a direct
        # ionisation as the cross section at engrid_mid (see NCELLS_SECOND_INTEGRAL_SUBGRID).
        if NCELLS_SECOND_INTEGRAL_SUBGRID < 2:
            msg = f"NCELLS_SECOND_INTEGRAL_SUBGRID must be at least 2 but is {NCELLS_SECOND_INTEGRAL_SUBGRID}"
            raise ValueError(msg)

        for Z, ion_stage in self._get_all_ions():
            N_e_ion = 0.0
            n_ion = self.ionpopdict.get((Z, ion_stage), 0.0)

            transitions = self.excitationlists.get((Z, ion_stage), {})
            for trans in transitions.values():
                loss_ev = trans.epsilon_trans_ev
                # Interpolate the product of y and the cross section at energy_band_ev + epsilon_trans_ev (see
                # y_times_xs()). The two ionisation integrals below also use values between the grid
                # points. Do not snap down to the grid point under that energy.
                #
                # If the method snaps down, the grid point can be below the transition energy. There,
                # get_xs_excitation_vector() gives a cross section of zero, and the transition has no term.
                # An earlier version of the method snapped down. On the helium benchmark at E = 0.25 eV,
                # 280 of 296 transitions then had no term, and these transitions gave 43 % of N_e.
                # the level population is absolute, so this term is not scaled by n_ion below
                N_e += trans.levelnumberdensity * y_times_xs(energy_band_ev + trans.epsilon_trans_ev, trans.xs_vec)

            for channel in self._ionisation_channels.get((Z, ion_stage), ()):
                ionpot_ev = channel.ionpot_ev

                if channel.autoionisation:
                    loss_ev = ionpot_ev
                    # the primary loses exactly ionpot_ev, so the channel enters like the excitation
                    # term above, with the ion population as the level population, and it has no
                    # secondary integrals. The cross section comes from the grid array, as for an
                    # excitation, so the two terms agree to machine precision.
                    N_e_ion += y_times_xs(energy_band_ev + ionpot_ev, channel.xs_grid)
                    continue

                # the larger of the energy of the call and the lowest energy (see N_E_ZERO_ENERGY_EMIN_FRACTION)
                energy_ev = max(
                    energy_band_ev, N_E_ZERO_ENERGY_EMIN_FRACTION * e_min, N_E_ZERO_ENERGY_IONPOT_FRACTION * ionpot_ev
                )
                enlambda = min(e_max - energy_ev, energy_ev + ionpot_ev)
                J = channel.J_ev

                # Integral over epsilon from ionpot_ev to enlambda. Its width is at most energy_ev, which
                # is at most E_0 = emin_ev, so it is usually narrower than one bin of self.engrid and has
                # to be resolved on a sub-grid of its own. Evaluating it on self.engrid instead gave an
                # error that swung between missing the domain entirely and overcounting it by an order of
                # magnitude, depending on where the grid points happened to fall relative to ionpot_ev.
                if enlambda > ionpot_ev:
                    arr_epsilon = np.linspace(
                        ionpot_ev, enlambda, num=self._npts_subgrid(enlambda - ionpot_ev, J), dtype=np.float64
                    )
                    arr_e_p = energy_ev + arr_epsilon
                    # every node here lies between grid points, so y is interpolated (see
                    # _get_y_of_direct_channel()) and the cross section evaluated directly, the latter because
                    # it rises steeply from zero just above the ionisation threshold that starts this integral
                    #
                    # At and above the middle of the last interval below E_max, the cross section of the grid
                    # applies, as y of the grid does. The matrix uses that value for the full interval, and
                    # no grid value is above it to interpolate to. With the function there, a cross section
                    # that increases much from that middle energy to E_max gave too many electrons. For a
                    # narrow peak at 99.9 eV on a grid to 100 eV, N(E) had 664 electrons for each ionisation.
                    N_e_ion += self._integrate_shell_secondaries(
                        arr_e_p=arr_e_p,
                        arr_y=self._get_y_of_direct_channel(channel, arr_e_p),
                        arr_xs=self._get_xs_of_direct_channel(channel, arr_e_p),
                        e_s=arr_epsilon - ionpot_ev,
                        ionpot_ev=ionpot_ev,
                        J=J,
                    )

                # Integral from 2E + I up to E_max. Away from the lower limit self.engrid resolves this
                # domain, but the Psecondary normalisation 1/atan((E' - I) / 2J) varies on the scale of
                # J = 0.6 * I rather than deltaen, and 2E + I sits just above the threshold for the small
                # E this is called with. A single trapezoid panel from 2E + I to the first grid point
                # above it therefore spans the steepest, most convex part of the integrand and
                # overestimates it one-sidedly: for Al I on a 1-3000 eV grid at npts=600 that one panel
                # made the integral 35% high. Resolve the leading panels on a sub-grid, and let the main
                # grid carry the smooth remainder. An empty domain is skipped rather than integrated
                # backwards.
                en_lower2 = 2 * energy_ev + ionpot_ev
                if en_lower2 < e_max:
                    # the solution and the cross sections of the grid are at engrid_mid
                    startindex = pynonthermal.get_energyindex_gteq(en_ev=en_lower2, engrid=self.engrid_mid)
                    # cover whole bins of the grid with the sub-grid, so that it meets the grid part exactly
                    stopindex = min(startindex + NCELLS_SECOND_INTEGRAL_SUBGRID, len(self.engrid) - 1)
                    # the integral ends at E_max, and the last energy of engrid_mid is half an interval above it
                    en_upper_low = min(float(self.engrid_mid[stopindex]), e_max)
                    arr_e_p_low = np.linspace(
                        en_lower2, en_upper_low, num=self._npts_subgrid(en_upper_low - en_lower2, J), dtype=np.float64
                    )
                    # The normalisation 1/atan((E' - I) / 2J) changes on the scale of E' - I, which is 2E at the
                    # lower limit. Nodes with equal spacing do not resolve it at a small E. For a cross section
                    # that is not zero just above the potential, the first panel then gave an N(E) that was
                    # too large by orders of magnitude. Thus nodes with a constant ratio of E' - I replace the
                    # nodes below the energy at which the two spacings are equal.
                    width_lower = en_lower2 - ionpot_ev
                    width_switch = min(
                        float(arr_e_p_low[1] - arr_e_p_low[0]) / (SUBGRID_NODE_RATIO - 1.0), en_upper_low - ionpot_ev
                    )
                    # The lowest energy of the channel keeps width_lower above zero (see
                    # N_E_ZERO_ENERGY_IONPOT_FRACTION). The first comparison protects the logarithm if that
                    # constant becomes smaller than the rounding of the potential.
                    if 0.0 < width_lower < width_switch:
                        npts_ratio = math.ceil(math.log(width_switch / width_lower) / math.log(SUBGRID_NODE_RATIO)) + 1
                        arr_e_p_ratio = ionpot_ev + np.geomspace(width_lower, width_switch, num=npts_ratio)
                        # the two ends are exact, so that the integral keeps its limits
                        arr_e_p_ratio[0] = en_lower2
                        arr_e_p_ratio[-1] = min(float(arr_e_p_ratio[-1]), en_upper_low)
                        arr_e_p_low = np.concatenate((arr_e_p_ratio, arr_e_p_low[arr_e_p_low > arr_e_p_ratio[-1]]))
                    N_e_ion += self._integrate_shell_secondaries(
                        arr_e_p=arr_e_p_low,
                        arr_y=self._get_y_of_direct_channel(channel, arr_e_p_low),
                        # the cross section of the grid applies at and above the middle of the last interval
                        # below E_max, as in the first integral
                        arr_xs=self._get_xs_of_direct_channel(channel, arr_e_p_low),
                        e_s=energy_ev,
                        ionpot_ev=ionpot_ev,
                        J=J,
                    )
                    # the rest is smooth on the scale of J, so y comes from the solution, and the
                    # cross section from the array of the channel. The last point is E_max, which is half
                    # an interval above the last energy of engrid_mid below it. The interval of the last
                    # column is above E_max, and it has no electrons (see sourcevec in __init__). At E_max,
                    # the values of the last interval below E_max apply, as in the sub-grid above.
                    #
                    # With the function cross section at E_max, this part did not agree with the matrix. A
                    # narrow peak at 99.9 eV on a grid to 100 eV gave 74 electrons for each ionisation. The
                    # call also gave the function one energy, which IonisationChannel.from_xs() does not test.
                    if stopindex < len(self.engrid) - 1:
                        N_e_ion += self._integrate_shell_secondaries(
                            arr_e_p=np.append(self.engrid_mid[stopindex:-1], e_max),
                            arr_y=np.append(self.yvec[stopindex:-1], self.yvec[lastindex]),
                            arr_xs=np.append(channel.xs_grid[stopindex:-1], channel.xs_grid[lastindex]),
                            e_s=energy_ev,
                            ionpot_ev=ionpot_ev,
                            J=J,
                        )

            N_e += n_ion * N_e_ion

        # source term not here because it should be zero at the low end anyway

        return float(N_e)

    def _get_y_of_direct_channel(
        self, channel: IonisationChannel, arr_en_ev: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        # y of the primaries of a direct ionisation at energies between the grid points. The active part is from
        # ionpot_ev to the first grid point above it. The matrix gives the ionisations of the active part to
        # the column of that grid point (see IonisationChannel.xs_grid). Thus N(E) uses y of that column in the
        # active part. xs_grid is zero below the middle of the interval that contains ionpot_ev, so the
        # weight of _get_y_weighted_by_xs() gave y = 0 there. N(E) then did not have a part of these
        # ionisations.
        #
        # If the term of the active part is zero, the matrix has no ionisation of the active part. This occurs
        # if the energies of from_xs() do not find a narrow feature. N(E) then also has no such ionisation.
        if channel.xs_active_part <= 0.0:
            return self._get_y_weighted_by_xs(channel.xs_grid, arr_en_ev)
        # the same column as in IonisationChannel.from_xs()
        first_column = int(np.count_nonzero(self.engrid <= channel.ionpot_ev))
        # Outside the active part, the weight is the cross section at the middle energies, as in the matrix.
        # That cross section does not have the term of the active part. With the term in the weight, a first
        # column with a cross section of zero at its middle energy had a weight. N(E) then read the function
        # with y of that column up to the next middle energy, and the matrix has no such ionisation. For the
        # narrow cross section of test_threshold_interval.py on 77 points, N(E) had 2195 electrons for each
        # ionisation.
        xs_mid = channel.xs_grid.copy()
        # the sum of two values that are not below zero is at least the term, so the difference is not below zero
        xs_mid[first_column] -= channel.xs_active_part
        active = (arr_en_ev > channel.ionpot_ev) & (arr_en_ev < self.engrid[first_column])
        return np.where(active, self.yvec[first_column], self._get_y_weighted_by_xs(xs_mid, arr_en_ev))

    def _get_xs_of_direct_channel(
        self, channel: IonisationChannel, arr_en_ev: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        # the cross section of a direct ionisation at energies between the grid points, for the sub-grid
        # integrals of N(E). At and above the middle of the last interval below E_max, the cross section of
        # the grid applies (see _calculate_N_e()).
        # the last interval below E_max
        lastindex = len(self.engrid) - 2
        # the middle of that interval. From this energy to E_max, the matrix has one value of each cross section.
        e_mid_last = float(self.engrid_mid[lastindex])
        # the same column as in IonisationChannel.from_xs()
        first_column = int(np.count_nonzero(self.engrid <= channel.ionpot_ev))
        if first_column == lastindex:
            # The column of the last interval below E_max is here the first column of the channel. It also
            # holds the term of the active part (see IonisationChannel.xs_grid). N(E) has the ionisations of
            # the active part from the energies of that part. Thus N(E) reads the function at the middle
            # energy, which does not have that term. With xs_grid there, N(E) had a part of these
            # ionisations two times. For a step at 100.1 eV on 101 points from 2 to 102 eV, the integral of
            # N(E) was 24 % too large.
            return channel.evaluate_xs(np.minimum(arr_en_ev, e_mid_last))
        return np.where(arr_en_ev >= e_mid_last, channel.xs_grid[lastindex], channel.evaluate_xs(arr_en_ev))

    def _get_y_weighted_by_xs(
        self, xs_grid: npt.NDArray[np.float64], arr_en_ev: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        # y at energies between the grid points, as an average of the grid values of y weighted by the
        # cross section of a channel on the grid. The matrix uses y only where the channel has a cross
        # section. Near the threshold, y below it, or at a grid point where the cross section is still
        # almost zero, holds only the losses to the free electrons. At a low free electron density that
        # y is much larger than the y above it, and a linear interpolation of y spread it over the bin.
        # The heating of N(E) was then 2.6 times too large at x_e = 1e-6.
        #
        # the solution and the cross section of the grid are at engrid_mid. Below the first of these energies,
        # the values of the first interval apply. Above the last of these energies below emax_ev, the values of
        # the last interval below emax_ev apply. The interval of the last column is above emax_ev, and yvec is
        # zero there.
        #
        # Above emax_ev, the function also gives the values of the last interval below emax_ev, but no electron
        # has such an energy. Give energies up to emax_ev only. Do not set y to zero at emax_ev. The first
        # integral of _calculate_N_e() can end one rounding step above emax_ev.
        xs_interp = np.interp(arr_en_ev, self.engrid_mid[:-1], xs_grid[:-1])
        y_xs_interp = np.interp(arr_en_ev, self.engrid_mid[:-1], self.yvec[:-1] * xs_grid[:-1])
        return np.divide(y_xs_interp, xs_interp, out=np.zeros_like(xs_interp), where=xs_interp > 0.0)

    def _band_energy_below_e0(self, xs_vec: npt.NDArray[np.float64], epsilon_ev: float) -> float:
        # the integral over [0, E_0] of E N(E) for the electrons of one excitation band (a transition or
        # an autoionisation channel), for a unit level population. The value comes from the weights of
        # the band in the matrix (see _add_excitation_band()), so the analysis and the matrix agree to
        # rounding. An interpolation of N(E) between the grid points did not agree with the matrix where
        # a cross section starts inside the range, and the heating was wrong by orders of magnitude.
        # An excitation in column j of the band has the weight 1 in each row in (j - k, j], and the weight
        # frac in row j - k. Each unit of weight takes deltaen from the electron, and a unit of weight in
        # row 0 takes E_0 more (see E_init_ev in __init__). The excitation takes epsilon_ev. The rest is
        # the energy of the electron below E_0. Only the columns j <= k have a weight in row 0, so the
        # rest is zero in the other columns.
        deltaen = self.deltaen
        k = int(epsilon_ev / deltaen)
        frac = epsilon_ev / deltaen - k
        # xs_vec is zero in the columns where the band has no cross section (see _get_excitation_xs_on_grid())
        jstop = min(k, len(self.engrid) - 1) + 1
        j = np.arange(jstop)
        weight_total = np.minimum(j + 1, k) + np.where(j >= k, frac, 0.0)
        weight_row0 = np.where(j < k, 1.0, frac)
        energy_below_e0_ev = deltaen * weight_total + float(self.engrid[0]) * weight_row0 - epsilon_ev
        return float(np.dot(xs_vec[:jstop] * self.yvec[:jstop], energy_below_e0_ev) * deltaen)

    def _ionisation_energy_below_e0(self, channel: IonisationChannel) -> float:
        # the energy below E_0 of the electrons of the ionisations of one channel, for a unit population.
        # The value comes from the terms of the channel in the matrix (see
        # _add_ionisation_channel_to_matrix()), so the analysis and the matrix agree to rounding.
        # For an ionisation in column j, the rows times deltaen hold the energy of the secondary above
        # E_0, and the term E_0 y(E_0) L(E_0) adds E_0 times the weight of the secondary in row 0. The
        # rest of the energy of the secondary is min(E_s, E_0) less E_0 times that weight.
        # The primary has the weight 1 in each row from 0 to j before the ionisation, which is the
        # energy engrid[j] + deltaen with the term at E_0 (see E_init_ev in __init__). It keeps the
        # weight 1 less its loss term in each row. For a primary that ends at E_f below E_0, the rows and
        # the term at E_0 keep (1 - w) (deltaen + E_0), where w is its loss term in row 0. The rest
        # of E_f + deltaen is also energy below E_0.
        deltaen = self.deltaen
        E_0 = float(self.engrid[0])
        ionpot_ev = channel.ionpot_ev
        J = channel.J_ev
        epsilon_uppers = np.minimum((self.engrid + ionpot_ev) / 2, self.engrid)
        # from the difference of the energies, as int_eps_uppers in _build_channel_fill()
        atan_uppers = np.arctan(np.minimum(0.5 * (self.engrid - ionpot_ev), self.engrid - ionpot_ev) / J)

        def atan_integral(epsilon: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            # the integral from ionpot_ev to epsilon of the atan function, which keeps its value at the
            # upper limit of epsilon above that limit
            u = np.maximum(np.minimum(epsilon, epsilon_uppers) - ionpot_ev, 0.0) / J
            integral: npt.NDArray[np.float64] = J * (u * np.arctan(u) - 0.5 * np.log1p(u * u))
            integral_above: npt.NDArray[np.float64] = atan_uppers * np.maximum(epsilon - epsilon_uppers, 0.0)
            return integral + integral_above

        valid = (atan_uppers > 0.0) & (channel.xs_grid > 0.0)
        norm = np.where(valid, atan_uppers, 1.0)

        # the secondary, with the energy E_s = epsilon - ionpot_ev
        row0_lower = np.full_like(self.engrid, E_0 + ionpot_ev)
        secondary_below_e0 = E_0 - atan_integral(row0_lower) / norm
        secondary_weight_row0 = 1.0 - (atan_integral(row0_lower + deltaen) - atan_integral(row0_lower)) / (
            deltaen * norm
        )
        secondary_energy_ev = secondary_below_e0 - E_0 * secondary_weight_row0

        # the primary, with the energy E_f = engrid[j] - epsilon. offsets is the loss that moves it to E_0.
        offsets = self.engrid - E_0
        atan_integral_offsets = atan_integral(offsets)
        primary_loss_row0 = 1.0 - (atan_integral(offsets + deltaen) - atan_integral_offsets) / (deltaen * norm)
        # the mean of E_0 - E_f over the primaries that end below E_0
        loss_ends = self.engrid + deltaen
        primary_depth_below_e0 = (loss_ends - offsets) - (atan_integral(loss_ends) - atan_integral_offsets) / norm
        primary_energy_ev = (deltaen + E_0) * primary_loss_row0 - primary_depth_below_e0

        energy_below_e0_ev = secondary_energy_ev + primary_energy_ev
        return float(np.dot(np.where(valid, channel.xs_grid * self.yvec, 0.0), energy_below_e0_ev) * deltaen)

    def calculate_frac_heating(self) -> float:
        """Calculate the share of the deposited energy that heats the free thermal electrons (KF92 equation 8).

        The method also stores the value, and get_frac_heating() then gives it without a new
        calculation. The value includes the energy of the electrons that thermalise below emin_ev.

        The method does not integrate calculate_N_e() for that energy. It calculates the energy from
        the terms of the matrix. The comment in the source code of the method gives the derivation.
        """
        # KF92 equation 8 gives the heating. E_0 is emin_ev, and D is the deposition rate density
        # (deposition_ev_per_s_per_cm3):
        #
        #   D * frac_heating = integral from E_0 to E_max of y(E) L_e(E) dE    (first term)
        #                      + E_0 y(E_0) L_e(E_0)                           (second term)
        #                      + integral from 0 to E_0 of E N(E) dE           (third term)
        #
        # The first term is the Coulomb loss of the electrons on the grid. The second term is the energy
        # of the electrons that the Coulomb loss moves through the bottom of the grid. The third term is
        # the energy of the electrons that a collision puts below the grid. N(E) is the rate at which
        # these electrons appear at the energy E (KF92 equation 11):
        #
        #   N(E) = sum over the transitions of n y(E + eps_trans) sigma_exc(E + eps_trans)        (excitation)
        #        + sum over the shells of
        #          n integral from I to lambda of y(E + eps) sigma_ic(E + eps, eps) d eps         (primary)
        #        + sum over the shells of
        #          n integral from 2E + I to E_max of y(E') sigma_ic(E', E + I) dE'               (secondary)
        #
        # The first term of equation 8 is a sum over the grid intervals. The loss function of each grid
        # interval is at engrid_mid, as in the matrix. The second term uses the values of the first grid
        # interval.
        #
        # The third term without a quadrature of N(E)
        # -------------------------------------------
        # This method does not call calculate_N_e(), and it has no quadrature over E from 0 to E_0. Each
        # term of N(E) is an integral over y(E'), so the third term is a double integral over E and E'.
        # This method calculates the two integrals in the opposite order:
        #
        #   integral from 0 to E_0 of E N(E) dE = integral from E_0 to E_max of y(E') K(E') dE'
        #
        # K(E') is the energy that one electron at E' puts below E_0 for each unit of its path length.
        # It is a sum over the collisions of n sigma(E') times the mean energy below E_0 of the
        # electrons that leave the collision:
        # - an excitation leaves one electron at E' - eps_trans (the excitation term of N);
        # - an ionisation with the energy transfer eps leaves the primary electron at E' - eps (the
        #   primary term of N);
        # - the same ionisation ejects the secondary electron at eps - I (the secondary term of N).
        # For an ionisation, the mean is over eps with the distribution P of KF92 equation 4. That mean
        # has a closed form, as the terms of the ionisation in the matrix have.
        #
        # The integral over E' is a sum over the columns of the matrix. Two methods calculate it:
        # - _band_energy_below_e0() for one transition, or for the primary electron of one autoionisation
        #   channel;
        # - _ionisation_energy_below_e0() for the primary and the secondary electrons of one ionisation
        #   channel.
        # KF92 equation 11 does not have the Auger electrons (S20). The last block of this method adds
        # their energy below E_0.
        #
        # This form has two advantages. First, it counts each collision with the weights of the matrix.
        # The energy fractions then sum to one on each grid, and the difference is rounding. Second, it
        # reads y and each cross section only at engrid_mid, where the solver has them. A quadrature of
        # N(E) must interpolate them between these energies. Such an interpolation gave a large error of
        # the heating where a cross section starts between two energies of the grid.
        #
        # The first grid interval
        # -----------------------
        # On the grid, the energy "below E_0" of an electron is the energy that the rows of the matrix do
        # not hold. The solver counts the electron of column j at engrid[j] + deltaen (see E_init_ev in
        # __init__). Row i holds the energy deltaen of each electron at or above engrid[i] + deltaen. The
        # second term adds E_0 for each electron in row 0.
        #
        # The first grid interval is from E_0 to E_0 + deltaen. An electron that appears at an energy E in
        # that grid interval has only a part of the weight of row 0. That part is (E - E_0) / deltaen. Row 0
        # and the second term then hold only that part of deltaen + E_0, and the third term holds the
        # remaining part of E. The energy in the third term for one electron at E is:
        #
        #   E                                   for E < E_0
        #   E_0 * (1 - (E - E_0) / deltaen)     for E from E_0 to E_0 + deltaen
        #   0                                   for E above E_0 + deltaen
        #
        # The third term of this method is thus the integral of N(E) times that energy, from 0 to
        # E_0 + deltaen, plus the Auger part. Without the Auger part, it is the third term of KF92
        # equation 8 only if deltaen is much smaller than E_0.
        #
        # Thus the integral of E calculate_N_e(E) from 0 to E_0 does not give the third term of this
        # method. On the default grid (E_0 = 0.1 eV, deltaen = 3.9 eV), that integral is about 3 % of the
        # third term. This value is for an O II plasma and for a plasma of Fe I to Fe IV. With E_0 = 1 eV
        # and deltaen = 0.05 eV, the integral is 95 % of the third term for the O II plasma.
        # calculate_N_e() also interpolates between the energies of engrid_mid. Thus the integral of
        # calculate_N_e(E) times the energy of the three cases above agrees with the third term only approximately.
        #
        # it reads yvec, which exists only after solve(), and it caches its result in _frac_heating
        self._require_solved()
        frac_heating = 0.0
        # a Python float, so that the result is a Python float as for the other fractions
        E_0 = float(self.engrid[0])
        n_e = self.get_n_e()

        deltaen = self.deltaen
        # the loss function at the energies of the matrix diagonal (see _solve_matrix())
        lossvec = _get_lossvec(self.engrid_mid, n_e)
        frac_heating += deltaen / self.deposition_ev_per_s_per_cm3 * float(np.dot(lossvec, self.yvec))

        # the term of row 0 of the matrix, so that the sum of the fractions is one to rounding
        frac_heating_E_0_part = E_0 * float(self.yvec[0]) * float(lossvec[0]) / self.deposition_ev_per_s_per_cm3

        frac_heating += frac_heating_E_0_part

        # the heating-only matrix routes all deposited energy through the loss function, so the
        # N_e term below E_0 would count the same energy twice. calculate_N_e() itself still
        # gives the secondary-electron rate of the approximate solution.
        if not self.heating_only_approximation:
            # the energy below E_0 of the electrons of each ionisation, from the terms of the matrix
            # (see _ionisation_energy_below_e0())
            integral_e_n_e = 0.0
            for (Z, ion_stage), channels in self._ionisation_channels.items():
                n_ion = self.ionpopdict.get((Z, ion_stage), 0.0)
                for channel in channels:
                    if not channel.autoionisation and n_ion > 0.0:
                        integral_e_n_e += n_ion * self._ionisation_energy_below_e0(channel)

            # the excitation terms of N(E): every transition, and every autoionisation channel. The energy
            # comes from the band of the term in the matrix (see _band_energy_below_e0()).
            for Z, ion_stage in self._get_all_ions():
                for trans in self.excitationlists.get((Z, ion_stage), {}).values():
                    integral_e_n_e += trans.levelnumberdensity * self._band_energy_below_e0(
                        trans.xs_vec, trans.epsilon_trans_ev
                    )
                n_ion = self.ionpopdict.get((Z, ion_stage), 0.0)
                for channel in self._ionisation_channels.get((Z, ion_stage), ()):
                    if channel.autoionisation:
                        integral_e_n_e += n_ion * self._band_energy_below_e0(channel.xs_grid, channel.ionpot_ev)

            frac_heating_N_e = integral_e_n_e / self.deposition_ev_per_s_per_cm3

            # the matrix holds only the part above E_0 of the energy of the Auger electrons
            # of a channel, and N(E) does not hold them (see _get_auger_electron_rows()). The rest
            # thermalises, so it is heating. An electron at or below E_0 gives all of its energy. An
            # electron in the first grid interval gives the part that the weighted first row does
            # not hold.
            deposition = self.deposition_ev_per_s_per_cm3
            for (Z, ion_stage), channels in self._ionisation_channels.items():
                n_ion = self.ionpopdict.get((Z, ion_stage), 0.0)
                for channel in channels:
                    auger_rowstop, auger_lastrow_weight = self._get_auger_electron_rows(channel)
                    if channel.auger_electron_energy_ev <= 0.0 or auger_rowstop > 1:
                        continue
                    auger_heat_ev = (
                        channel.auger_electron_energy_ev
                        if auger_rowstop == 0
                        else channel.n_auger_electrons * (1.0 - auger_lastrow_weight) * E_0
                    )
                    frac_heating_N_e += (
                        n_ion * auger_heat_ev * float(np.dot(self.yvec, channel.xs_grid)) * deltaen / deposition
                    )

            if self.verbose:
                print(f" frac_heating(E<EMIN): {frac_heating_N_e:.5f}")

            frac_heating += frac_heating_N_e

        self._frac_heating = frac_heating
        return frac_heating

    def _reset_channel_fractions(self) -> None:
        # clear the per-ion accumulators, which analyse_ntspectrum() sums into
        self._analysed = False
        self._frac_ionisation_tot = 0.0
        self._frac_excitation_tot = 0.0
        self._frac_ionisation_ion = {}
        self._frac_excitation_ion = {}
        self._nt_ionisation_ratecoeff = {}
        self._eff_ionpot = {}

    def reset_solution_analysis(self) -> None:
        """Discard the stored energy fractions and rate coefficients of the analysis of the solution.

        The next getter of a result calculates them again from yvec. solve() calls this method.
        """
        self._reset_channel_fractions()
        self._frac_heating = None

    def analyse_ntspectrum(self) -> None:
        """Calculate the energy fractions and the rate coefficients of each ion from the solution.

        The getters of the results call this method when they need it, so a call is not necessary.
        With verbose=True, the method prints a per-ion and per-shell breakdown. It warns if the
        energy fractions do not sum to one within 5 per cent. With heating_only_approximation, it
        warns if the heating fraction is not one within 5 per cent.
        """
        self._require_solved()
        # keep any frac_heating already computed for this solution, since it only depends on yvec
        self._reset_channel_fractions()

        deltaen = self.deltaen

        if self.verbose:
            print(f"    n_e_nt: {self.get_n_e_nt():.2e} [/cm3]")

        n_ion_tot = self.get_n_ion_tot()
        for Z, ion_stage in self._get_all_ions():
            n_ion = self.ionpopdict.get((Z, ion_stage), 0.0)
            X_ion = n_ion / n_ion_tot if n_ion_tot > 0.0 else 0.0
            # an ion added only for excitation has no ionisation channels in the matrix
            channels = self._ionisation_channels.get((Z, ion_stage), [])

            # the ionisation potential of the ion from the NIST data, for the label and the work function
            # estimate below. For an ion that the data does not hold, it is the energy that the ion keeps
            # in its cheapest channel. The channels can hold only a multiple ionisation, whose threshold
            # is a sum of potentials, so the NIST value comes first.
            ionpot_valence = (
                _get_nist_ionisation_energies_ev_cached().get(
                    (Z, ion_stage),
                    min(channel.ionpot_ev - channel.auger_electron_energy_ev for channel in channels),
                )
                if channels
                else None
            )

            if self.verbose:
                valencestr = (
                    "no ionisation channel" if ionpot_valence is None else f"valence potential {ionpot_valence:.1f} eV"
                )
                print(f"\n====> Z={Z:2d} ion_stage {ion_stage} {_ionstring(Z, ion_stage)} ({valencestr})")

                print(f"               n_ion: {n_ion:.2e} [/cm3]")
                print(f"     n_ion/n_ion_tot: {X_ion:.5f}")

            self._frac_ionisation_ion[(Z, ion_stage)] = 0.0
            xs_integral_sum = 0.0
            for channel in channels:
                ar_xs_array = channel.xs_grid
                xs_integral = float(np.dot(self.yvec, ar_xs_array))
                xs_integral_sum += xs_integral

                # the channel's part of the ionisation fraction eta_ic of KF92
                # equation 10: n_ion * ionpot * the integral of y(E) sigma_ic(E) dE, divided
                # by the deposition rate density. The Auger electrons of a channel return
                # their energy to the electrons of the plasma, so only the energy that the ion
                # keeps counts here.
                frac_ionisation_shell = (
                    n_ion
                    * (channel.ionpot_ev - channel.auger_electron_energy_ev)
                    * xs_integral
                    * deltaen
                    / self.deposition_ev_per_s_per_cm3
                )

                if self.verbose:
                    print(
                        f"frac_ionisation_shell({channel.key}):"
                        f" {frac_ionisation_shell:.4f} (ionpot"
                        f" {channel.ionpot_ev:.2f} eV, n_ejected {channel.n_ejected}"
                        f"{', autoionisation' if channel.autoionisation else ''})"
                    )

                # the heating-only approximation lets the fractions exceed one, so in that mode
                # only a negative or NaN value is invalid (NaN fails every comparison)
                if not frac_ionisation_shell >= 0.0 or (
                    not self.heating_only_approximation and frac_ionisation_shell > 1.0
                ):
                    _warn(f"invalid frac_ionisation_shell of {frac_ionisation_shell} included in the total")

                self._frac_ionisation_ion[(Z, ion_stage)] += frac_ionisation_shell

            self._frac_ionisation_tot += self._frac_ionisation_ion[(Z, ion_stage)]

            # the ion's effective ionisation potential (KF92 equation 12, modified to
            # a sum over the ion's shells): the shell ionisation rates add. The rate of shell a is
            # proportional to eta_shell_a / (ionpot_a - auger_a), with auger_a the energy of its
            # Auger electrons, because the ionisation fraction counts only the energy that the
            # ion keeps. So X_ion / eff_ionpot = eta_shell_a / (ionpot_a - auger_a) + ... .
            # The population cancels from that ratio, so the potential is taken from the ionisation
            # rate coefficient, which stays finite for a stage with zero population.
            # the same sum that _calculate_ionisation_ratecoeff() makes, from the loop above
            ratecoeff = deltaen * xs_integral_sum
            eff_ionpot = (
                self.deposition_ev_per_s_per_cm3 / n_ion_tot / ratecoeff
                if ratecoeff > 0.0 and n_ion_tot > 0.0
                else float("inf")
            )
            self._eff_ionpot[(Z, ion_stage)] = eff_ionpot

            if self.verbose:
                print(f"     frac_ionisation: {self._frac_ionisation_ion[(Z, ion_stage)]:.4f}")

            frac_excitation_thision = self.calculate_nt_frac_excitation_ion(Z, ion_stage)

            if not frac_excitation_thision >= 0.0 or (
                not self.heating_only_approximation and frac_excitation_thision > 1.0
            ):
                # keep it in the total, as for frac_ionisation_shell, so that the energy conservation
                # check below still sees the problem instead of a total that silently lost a channel
                _warn(f"invalid frac_excitation_ion of {frac_excitation_thision} included in the total")

            self._frac_excitation_ion[(Z, ion_stage)] = frac_excitation_thision
            self._frac_excitation_tot += frac_excitation_thision

            if self.verbose and frac_excitation_thision > 0.0:
                print(f"     frac_excitation: {self._frac_excitation_ion[(Z, ion_stage)]:.4f}")

            # ionisation rate coefficient: KF92 equation 13 with the deposition rate
            # density per ion in place of their gamma-ray energy absorption rate 4 pi J_gamma
            # sigma_gamma, divided by the effective potential. That equals the direct integral
            # of y(E) sigma(E) dE summed over the shells, which stays finite for a zero population.
            self._nt_ionisation_ratecoeff[(Z, ion_stage)] = ratecoeff
            if self.verbose and ionpot_valence is not None:
                print(f"   workfn eff_ionpot: {eff_ionpot:8.2f} [eV]")
                # the estimate needs the shell tables, which stop at Z=108, and a mean atomic number,
                # which needs a total population above zero. The diagnostic output must not raise
                # where the analysis without it succeeds.
                if n_ion_tot > 0.0 and len(get_shell_configs()) >= Z:
                    workfn_ev = get_workfn_ev(
                        Z,
                        ion_stage,
                        ionpot_ev=ionpot_valence,
                        Zbar=get_Zbar(ions=tuple(self.ionpopdict.keys()), ionpopdict=self.ionpopdict),
                        lotz_a_cm2_ev2=self._lotz_a_cm2_ev2,
                    )
                    print(f"       approx workfn: {workfn_ev:8.2f} [eV] (without Spencer-Fano solution)")
                # print(f'  eff_ionpot_usevalence: {eff_ionpot_usevalence:.2f} [eV]')
                print(f"ionisation ratecoeff: {self._nt_ionisation_ratecoeff[(Z, ion_stage)]:.2e} [/s]")

        # n_e_nt = get_n_e_nt(engrid, yvec)
        # print(f'               n_e_nt: {n_e_nt:.2e} /s/cm3')

        if self.verbose:
            print()
            print(f"  frac_excitation_tot: {self._frac_excitation_tot:.4f}")
            print(f"  frac_ionisation_tot: {self._frac_ionisation_tot:.4f}")

        frac_heating = self.get_frac_heating()

        self._analysed = True

        frac_sum = self._frac_excitation_tot + self._frac_ionisation_tot + frac_heating

        if self.verbose:
            print(f"         frac_heating: {frac_heating:.4f}")
            print(f"             frac_sum: {frac_sum:.4f}")

        # every deposited eV must end up in exactly one of the three channels. The terms of the matrix and
        # of the analysis give a sum of one to rounding on each grid, so a warning here means that a
        # channel is counted two times or not at all. A sum of one does not show that the grid is fine
        # enough (see get_frac_sum()). The heating-only approximation makes
        # the sum more than one, so there the conserved quantity is the heating fraction alone, which must be
        # near one.
        if self.heating_only_approximation:
            if not math.isclose(frac_heating, 1.0, rel_tol=0.05):
                _warn(
                    f"the heating fraction is {frac_heating:.4f} instead of 1 with the heating-only"
                    f" approximation. Try a finer energy grid (npts is {len(self.engrid)})."
                )
        elif not math.isclose(frac_sum, 1.0, rel_tol=0.05):
            _warn(
                f"the energy fractions sum to {frac_sum:.4f} instead of 1: heating {frac_heating:.4f},"
                f" ionisation {self._frac_ionisation_tot:.4f}, excitation {self._frac_excitation_tot:.4f}."
                " The solver or a custom channel counts some energy two times or not at all."
            )

    def _calculate_ionisation_ratecoeff(self, Z: int, ion_stage: int, n_ejected: int | None = None) -> float:
        # the non-thermal ionisation rate coefficient [s^-1] of one ion from the solved y(E): the
        # integral of y(E) sigma(E) dE summed over the ion's channels, or over the channels that
        # remove n_ejected electrons. It does not depend on the ion's population, so the ionisation
        # balance can use it for a stage with zero population.
        return float(
            self.deltaen
            * sum(
                np.dot(self.yvec, channel.xs_grid)
                for channel in self._ionisation_channels.get((Z, ion_stage), [])
                if n_ejected is None or channel.n_ejected == n_ejected
            )
        )

    def get_n_e_nt(self) -> float:
        """Get the number density of non-thermal electrons in cm^-3."""
        self._require_solved()
        # yvec[j] is the solution at the middle of grid interval j
        arr_velocity = CLIGHT * np.sqrt(get_betasq(self.engrid_mid))  # cm/s

        return float(np.sum(self.yvec / arr_velocity) * self.deltaen)

    def get_frac_heating(self) -> float:
        """Get the share of the deposited energy that heats the thermal electrons (KF92 equation 8)."""
        self._require_solved()
        if self._frac_heating is None:
            return self.calculate_frac_heating()

        return self._frac_heating

    def get_frac_excitation_tot(self) -> float:
        """Get the share of the deposited energy that goes to excitation, over every ion."""
        self._require_solved()
        if not self._analysed:
            self.analyse_ntspectrum()

        return self._frac_excitation_tot

    def get_frac_ionisation_tot(self) -> float:
        """Get the share of the deposited energy that goes to ionisation, over every ion."""
        self._require_solved()
        if not self._analysed:
            self.analyse_ntspectrum()

        return self._frac_ionisation_tot

    def _get_ion_result(self, results: dict[tuple[int, int], float], Z: int, ion_stage: int, name: str) -> float:
        # one ion's entry of a result of the analysis. A bare KeyError gave the caller no way to see
        # which ions the solver holds, or that ion_stage is one more than the charge.
        # the ion check runs first, so a string or a float gives its own message
        Z, ion_stage = _check_ion(Z, ion_stage)
        if (Z, ion_stage) not in results:
            stages_of_element = sorted(stage for Z_ion, stage in results if Z_ion == Z)
            elements = sorted({Z_ion for Z_ion, _ in results})
            held = (
                f"Z={Z} has the ion stages {stages_of_element}"
                if stages_of_element
                else f"the solver holds no ion of Z={Z}, but holds the elements {elements}"
            )
            msg = f"the solver has no {name} for Z={Z} ion_stage {ion_stage}: {held}. {ION_STAGE_HINT}."
            raise ValueError(msg)
        return results[(Z, ion_stage)]

    def get_frac_ionisation_ion(self, Z: int, ion_stage: int) -> float:
        """Get one ion's share of the ionisation fraction (KF92 equation 10)."""
        self._require_solved()
        if not self._analysed:
            self.analyse_ntspectrum()

        return self._get_ion_result(self._frac_ionisation_ion, Z, ion_stage, "ionisation fraction")

    def get_frac_excitation_ion(self, Z: int, ion_stage: int) -> float:
        """Get one ion's share of the excitation fraction (KF92 equation 9)."""
        self._require_solved()
        if not self._analysed:
            self.analyse_ntspectrum()

        return self._get_ion_result(self._frac_excitation_ion, Z, ion_stage, "excitation fraction")

    def get_eff_ionpot(self, Z: int, ion_stage: int) -> float:
        """Get the ion's effective ionisation potential in eV (KF92 equation 12)."""
        self._require_solved()
        if not self._analysed:
            self.analyse_ntspectrum()

        return self._get_ion_result(self._eff_ionpot, Z, ion_stage, "effective ionisation potential")

    def get_ionisation_ratecoeff(self, Z: int, ion_stage: int, n_ejected: int | None = None) -> float:
        """Get the non-thermal ionisation rate coefficient in s^-1 for one ion.

        This is KF92 equation 13 with the deposition rate density per ion in
        place of their gamma-ray energy absorption rate, divided by the effective ionisation
        potential. It scales with deposition_ev_per_s_per_cm3.

        n_ejected:
            None (the default) gives the rate coefficient of every channel of the ion. An integer
            gives only the channels that remove n_ejected electrons (see add_ionisation_channel()),
            and zero if the ion has no such channel.
        """
        self._require_solved()
        if not self._analysed:
            self.analyse_ntspectrum()

        ratecoeff = self._get_ion_result(self._nt_ionisation_ratecoeff, Z, ion_stage, "ionisation rate coefficient")
        if n_ejected is None:
            return ratecoeff
        # the same checks as add_ionisation_channel(). A bool is not an integer here, and it would
        # otherwise select the channels with n_ejected=1.
        if not _is_integer(n_ejected) or n_ejected < 1:
            msg = f"n_ejected must be None or an integer of at least 1 but is {n_ejected!r}"
            raise ValueError(msg)
        return self._calculate_ionisation_ratecoeff(Z, ion_stage, int(n_ejected))

    def get_excitation_ratecoeff(self, Z: int, ion_stage: int, transitionkey: t.Any) -> float:
        """Get the non-thermal excitation rate coefficient in s^-1 for one transition.

        This is the integral of y(E) * sigma(E) dE in KF92 equation 9, matching the
        convention of get_ionisation_ratecoeff(). It scales with deposition_ev_per_s_per_cm3.

        transitionkey is the key given to add_excitation(); for transitions added by
        add_ion_excitation() it is (lower level index, upper level index).
        """
        self._require_solved()
        Z, ion_stage = _check_ion(Z, ion_stage, needs_electron=True)
        transitions = self.excitationlists.get((Z, ion_stage))
        if transitions is None:
            ions_with_excitations = sorted(self.excitationlists)
            msg = (
                f"the solver has no excitation of Z={Z} ion_stage {ion_stage}. Its ions with excitations are"
                f" {ions_with_excitations} as (Z, ion_stage) pairs. Add them with add_element(excitation=True),"
                f" add_ion_excitation(), or add_excitation(). {ION_STAGE_HINT}."
            )
            raise ValueError(msg)
        if transitionkey not in transitions:
            keys = list(transitions)
            shown = keys[:6]
            msg = (
                f"Z={Z} ion_stage {ion_stage} has no transition {transitionkey!r}. It has"
                f" {len(keys)} transitions, which start {shown}."
                " The key of a transition of add_ion_excitation() is (lower level index, upper level index)."
            )
            raise ValueError(msg)
        trans = transitions[transitionkey]

        return float(np.dot(trans.xs_vec, self.yvec) * self.deltaen)

    def get_frac_sum(self) -> float:
        """Get the sum of the heating, ionisation, and excitation fractions.

        The matrix and the analysis count each energy loss with the same weights, so the sum is one
        to rounding on each energy grid. The solver warns when it is far from one. A sum of one does
        not show that each fraction has converged. To check a result, compare it with a finer grid
        (npts).
        """
        return self.get_frac_heating() + self.get_frac_excitation_tot() + self.get_frac_ionisation_tot()

    def get_ion_results(self) -> pl.DataFrame:
        """Get the results of the solution as a table with one row for each ion, sorted by Z and ion_stage.

        The columns are:

        - Z and ion_stage;
        - n_ion: the number density of the ion [cm^-3], or null if the solver has no population for
          the ion. An ion with only add_excitation() transitions that give a level density has no
          population;
        - frac_ionisation and frac_excitation: the shares of the deposited energy, as from
          get_frac_ionisation_ion() and get_frac_excitation_ion();
        - ionisation_ratecoeff: the non-thermal ionisation rate coefficient [s^-1], as from
          get_ionisation_ratecoeff();
        - eff_ionpot_ev: the effective ionisation potential [eV], as from get_eff_ionpot().

        The table has a row for each ion that has a population, an ionisation channel, or an
        excitation in the solver.
        """
        self._require_solved()
        if not self._analysed:
            self.analyse_ntspectrum()

        ions = self._get_all_ions()
        return pl.DataFrame(
            {
                "Z": [Z for Z, _ in ions],
                "ion_stage": [ion_stage for _, ion_stage in ions],
                # an unknown population is null and not zero. A zero population stays zero.
                "n_ion": [self.ionpopdict.get(ion) for ion in ions],
                "frac_ionisation": [self._frac_ionisation_ion[ion] for ion in ions],
                "frac_excitation": [self._frac_excitation_ion[ion] for ion in ions],
                "ionisation_ratecoeff": [self._nt_ionisation_ratecoeff[ion] for ion in ions],
                "eff_ionpot_ev": [self._eff_ionpot[ion] for ion in ions],
            },
            schema={
                "Z": pl.Int64,
                "ion_stage": pl.Int64,
                "n_ion": pl.Float64,
                "frac_ionisation": pl.Float64,
                "frac_excitation": pl.Float64,
                "ionisation_ratecoeff": pl.Float64,
                "eff_ionpot_ev": pl.Float64,
            },
        ).sort("Z", "ion_stage")

    def get_d_etaheating_by_d_en_vec(self) -> npt.NDArray[np.float64]:
        """Get d(eta_heating)/dE [eV^-1] at each energy of engrid_mid.

        This is the share of the deposited energy that goes to heating per unit electron energy,
        L(E) y(E) divided by the deposition rate density. The array excludes the energy that
        thermalises below emin_ev, which get_frac_heating() includes. plot_channels() draws E times
        this array.
        """
        self._require_solved()
        # an array, as the two other get_d_eta*_by_d_en_vec() methods give. A list repeats under * 2.
        n_e = self.get_n_e()
        lossvec = _get_lossvec(self.engrid_mid, n_e)
        return lossvec * self.yvec / self.deposition_ev_per_s_per_cm3

    def get_d_etaexcitation_by_d_en_vec(self) -> npt.NDArray[np.float64]:
        """Get d(eta_excitation)/dE [eV^-1] at each energy of engrid_mid, summed over every ion.

        This is the share of the deposited energy that goes to excitation per unit electron energy.
        The sum of the array times deltaen is get_frac_excitation_tot(). plot_channels() draws E
        times this array.
        """
        self._require_solved()
        part_integrand = np.zeros(len(self.engrid))

        for Z, ion_stage in self.excitationlists:
            for trans in self.excitationlists[(Z, ion_stage)].values():
                part_integrand += (
                    trans.levelnumberdensity * trans.epsilon_trans_ev * trans.xs_vec / self.deposition_ev_per_s_per_cm3
                )

        return self.yvec * part_integrand

    def get_d_etaion_by_d_en_vec(self) -> npt.NDArray[np.float64]:
        """Get d(eta_ionisation)/dE [eV^-1] at each energy of engrid_mid, summed over every ion.

        This is the share of the deposited energy that goes to ionisation per unit electron energy.
        Only the energy that the ion keeps counts, so the energy of an Auger electron is not part of
        it. The sum of the array times deltaen is get_frac_ionisation_tot(). plot_channels() draws E
        times this array. The first column of a direct ionisation also holds the ionisation from the
        potential to the grid point of that column (see IonisationChannel.xs_grid).
        """
        self._require_solved()
        part_integrand = np.zeros(len(self.engrid))

        for (Z, ion_stage), channels in self._ionisation_channels.items():
            n_ion = self.ionpopdict[(Z, ion_stage)]

            for channel in channels:
                # as in analyse_ntspectrum(), only the energy that the ion keeps counts as ionisation
                part_integrand += (
                    n_ion
                    * (channel.ionpot_ev - channel.auger_electron_energy_ev)
                    * channel.xs_grid
                    / self.deposition_ev_per_s_per_cm3
                )

        return self.yvec * part_integrand

    def plot_yspectrum(
        self,
        en_y_on_d_en: bool = False,
        xscalelog: bool = False,
        outputfilename: Path | str | None = None,
        axis: mplax.Axes | None = None,
    ) -> None:
        """Plot the solved degradation spectrum y(E) against electron energy.

        en_y_on_d_en:
            plot log(E y(E)), the spectrum per unit log energy, instead of log y(E)
        xscalelog:
            use a logarithmic energy axis
        outputfilename:
            save the figure to this path; None shows it interactively instead
        axis:
            an existing matplotlib Axes to draw into. Then the method makes no figure, and the
            caller saves or shows the figure
        """
        self._require_solved()
        import matplotlib.pyplot as plt  # noqa: PLC0415

        fs = 12
        fig = None
        if axis is None:
            fig, ax = plt.subplots(
                nrows=1,
                ncols=1,
                sharex=True,
                figsize=(5, 4),
                tight_layout={"pad": 0.5, "w_pad": 0.3, "h_pad": 0.3},
            )
        else:
            ax = axis

        # yvec[j] is the solution at the middle of grid interval j. The interval of the last column is above
        # emax_ev, and yvec is zero there, so the plot ends at the last interval below emax_ev.
        arr_en_ev = self.engrid_mid[:-1]
        if en_y_on_d_en:
            arr_y = np.log10(self.yvec[:-1] * arr_en_ev)
            ax.set_ylabel(r"log(E y(E))", fontsize=fs)
        else:
            arr_y = np.log10(self.yvec[:-1])
            ax.set_ylabel(r"log y [y (e$^-$ / cm$^2$ / s / eV)]", fontsize=fs)

        # A grid of 2 points has one interval below emax_ev. A line of one point with no marker shows nothing.
        ax.plot(arr_en_ev, arr_y, marker="o" if len(arr_en_ev) == 1 else "None", lw=1.5, color="black")
        # axes[0].plot(engrid, np.log10(yvec), marker="None", lw=1.5, color='black')
        # axes[0].set_ylabel(r'log y(E) [s$^{-1}$ cm$^{-2}$ eV$^{-1}$]', fontsize=fs)
        # axes[0].set_ylim(bottom=15.5, top=19.)

        if xscalelog:
            ax.set_xscale("log")
        ax.set_xlim(left=min(1.0, self.engrid[0]))
        ax.set_xlim(right=self.engrid[-1] * 1.0)
        ax.set_xlabel(r"Electron energy [eV]", fontsize=fs)
        if axis is None:
            if outputfilename is not None:
                if self.verbose:
                    print(f"Saving '{outputfilename}'")
                assert fig is not None
                try:
                    fig.savefig(str(outputfilename))
                finally:
                    # the figure of this call, also when savefig() raises
                    plt.close(fig)
            else:
                plt.show()

    def plot_channels(
        self, outputfilename: Path | str | None = None, axis: mplax.Axes | None = None, xscalelog: bool = False
    ) -> None:
        """Plot each electron energy's contribution to ionisation, excitation, and heating.

        The curves are E d(eta)/dE for each deposition channel, scaled so the largest peak is one
        (compare KF92 figure 2).

        outputfilename:
            save the figure to this path; None shows it interactively instead
        axis:
            an existing matplotlib Axes to draw into. Then the method makes no figure, and the
            caller saves or shows the figure
        xscalelog:
            use a logarithmic energy axis
        """
        self._require_solved()
        import matplotlib.pyplot as plt  # noqa: PLC0415

        fs = 12
        fig = None
        if axis is None:
            fig, ax = plt.subplots(
                nrows=1,
                ncols=1,
                sharex=True,
                figsize=(5, 4),
                tight_layout={"pad": 0.5, "w_pad": 0.3, "h_pad": 0.3},
            )
        else:
            ax = axis

        E_0 = self.engrid[0]

        # The interval of the last column is above emax_ev, and yvec is zero there. The curves end at the last
        # interval below emax_ev, as in plot_yspectrum(). With the last column, each curve decreased to zero at
        # engrid_mid[-1]. At emax_ev, the right limit of the axes, it had half of its value at engrid_mid[-2].
        arr_en_ev = self.engrid_mid[:-1]
        d_etaion_by_d_en_vec = self.get_d_etaion_by_d_en_vec()[:-1]

        d_etaexc_by_d_en_vec = self.get_d_etaexcitation_by_d_en_vec()[:-1]

        d_etaheat_by_d_en_vec = self.get_d_etaheating_by_d_en_vec()[:-1]

        # The plot extends below E_0 to show where the channels stand there. Every ionisation threshold
        # is above E_0 (add_ionisation rejects any that are not), so that curve is genuinely zero;
        # excitation is drawn flat because add_excitation does allow a transition energy below E_0.
        # The heating curve stops at E_0 instead of continuing, because l(E) * y(E) needs y, which the
        # solver only has above E_0. The energy that thermalises below E_0 is in get_frac_heating()
        # (from the terms of the matrix, see calculate_frac_heating(), and from the Auger electrons of
        # a channel below E_0), but it has no per-energy curve to draw here.
        engrid_low = np.arange(0.0, E_0, E_0 / 20.0, dtype=float)
        npts_low = len(engrid_low)
        # the three arrays are at the middle of each grid interval
        engridfull = np.append(engrid_low, arr_en_ev)

        detaymax = max(
            [
                float(np.max(d_etaion_by_d_en_vec * arr_en_ev)),
                float(np.max(d_etaexc_by_d_en_vec * arr_en_ev)),
                float(np.max(d_etaheat_by_d_en_vec * arr_en_ev)),
            ]
        )
        ax.plot(
            engridfull,
            np.append(np.zeros(npts_low), d_etaion_by_d_en_vec) * engridfull / detaymax,
            marker="None",
            lw=1.5,
            color="C0",
            label="Ionisation",
        )

        # test the curve itself rather than get_frac_excitation_tot(), so that drawing a plot does not
        # trigger analyse_ntspectrum() and its diagnostic warnings as a side effect
        if d_etaexc_by_d_en_vec.any():
            ax.plot(
                engridfull,
                np.append(np.zeros(npts_low), d_etaexc_by_d_en_vec) * engridfull / detaymax,
                marker="None",
                lw=1.5,
                color="C1",
                label="Excitation",
            )

        # The heating curve of a grid of 2 points has one point. A line of one point with no marker shows nothing.
        ax.plot(
            arr_en_ev,
            (d_etaheat_by_d_en_vec * arr_en_ev) / detaymax,
            marker="o" if len(arr_en_ev) == 1 else "None",
            lw=1.5,
            color="C2",
            label="Heating",
        )

        ax.set_ylim(bottom=0, top=1.0)
        ax.legend(loc="best", handlelength=2, frameon=False, numpoints=1, prop={"size": 10})
        ax.set_ylabel(r"E d$\eta$ / dE (normalised)", fontsize=fs)

        #    ax.annotate(modellabel, xy=(0.97, 0.95), xycoords='axes fraction', horizontalalignment='right',
        #                verticalalignment='top', fontsize=fs)
        if xscalelog:
            ax.set_xscale("log")
        # ax.set_yscale('log')
        ax.set_xlim(left=min(1.0, self.engrid[0]))
        ax.set_xlim(right=self.engrid[-1] * 1.0)
        ax.set_xlabel(r"Electron energy [eV]", fontsize=fs)
        if axis is None:
            if outputfilename is not None:
                if self.verbose:
                    print(f"Saving '{outputfilename}'")
                assert fig is not None
                try:
                    fig.savefig(str(outputfilename))
                finally:
                    # the figure of this call, also when savefig() raises
                    plt.close(fig)
            else:
                plt.show()

    def plot_spec_channels(
        self,
        outputfilename: Path | str | None = None,
        xscalelog: bool = False,
        axes: Sequence[mplax.Axes] | npt.NDArray[np.object_] | None = None,
    ) -> None:
        """Plot the degradation spectrum and the deposition channels as two stacked panels.

        outputfilename:
            save the figure to this path; None shows it interactively instead
        xscalelog:
            use a logarithmic energy axis
        axes:
            two existing matplotlib Axes to draw into. The method draws the spectrum into the first
            and the channels into the second. Then the method makes no figure, and the caller saves
            or shows the figure. The two Axes of plt.subplots(nrows=2) are an example.
        """
        # the check runs before the figure exists, so a call on an unsolved solver leaves no open figure
        self._require_solved()
        if axes is not None:
            # a numpy array of Axes from plt.subplots() is also correct here
            ax_spectrum, ax_channels = axes
            self.plot_yspectrum(axis=ax_spectrum, en_y_on_d_en=True, xscalelog=xscalelog)
            self.plot_channels(axis=ax_channels, xscalelog=xscalelog)
            return

        import matplotlib.pyplot as plt  # noqa: PLC0415

        fig, new_axes = plt.subplots(
            nrows=2,
            ncols=1,
            sharex=True,
            figsize=(4.5, 5),
            tight_layout={"pad": 0.5, "w_pad": 0.3, "h_pad": 0.3},
        )
        assert isinstance(new_axes, np.ndarray)

        self.plot_yspectrum(axis=new_axes[0], en_y_on_d_en=True, xscalelog=xscalelog)

        self.plot_channels(axis=new_axes[1], xscalelog=xscalelog)

        if outputfilename is not None:
            if self.verbose:
                print(f"Saving '{outputfilename}'")
            try:
                fig.savefig(str(outputfilename))
            finally:
                # the figure of this call, also when savefig() raises
                plt.close(fig)
        else:
            plt.show()
