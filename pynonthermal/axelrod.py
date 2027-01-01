"""The Lotz ionisation cross section and the shell tables of the A80 non-thermal treatment.

The comments and the docstrings of this module cite these publications by their labels:

- A80: Axelrod 1980, PhD thesis, University of California, Santa Cruz, ADS 1980PhDT.........1A
- L70: Lotz 1970, J. Opt. Soc. Am., 60, 206-210, doi:10.1364/JOSA.60.000206
"""

import math
from collections.abc import Mapping
from functools import cache
from functools import lru_cache
from pathlib import Path

import numpy as np
import numpy.typing as npt

import pynonthermal
from pynonthermal.base import _check_ion
from pynonthermal.base import _is_bool
from pynonthermal.base import get_betasq
from pynonthermal.constants import CLIGHT
from pynonthermal.constants import EV
from pynonthermal.constants import ME
from pynonthermal.constants import QE

# The default constant A of the Lotz formula sigma = A q ln(E / P) / (E P) in cm^2 eV^2. The
# relativistic form of Axelrod (1980, "Late time optical spectra from the Ni-56 model for type I
# supernovae", PhD thesis, University of California, Santa Cruz,
# https://ui.adsabs.harvard.edu/abs/1980PhDT.........1A) gives this formula at low energy, and the
# default is his value. Lotz (1967, "An empirical formula for the electron-impact ionization
# cross-section", Zeitschrift fuer Physik, 206, 205-211, doi:10.1007/BF01325928) gives
# a_i = 4.5e-14 for most shells in his table 1. The fits of Arnaud & Rothenflug (1985, "An
# updated evaluation of recombination and ionization rates", Astronomy and Astrophysics
# Supplement Series, 60, 425-457, https://ui.adsabs.harvard.edu/abs/1985A%26AS...60..425A) agree
# with the Lotz value at high energy. The default is therefore a factor of about 3 below both.
# The solver takes the constant as lotz_a_cm2_ev2, and it warns when a Lotz channel is in use.
LOTZ_A_CM2_EV2: float = 1.33e-14
LOTZ_A_CM2_EV2_LOTZ1967: float = 4.5e-14


@lru_cache
def get_binding_energies() -> npt.NDArray[np.float64]:
    """Get the subshell binding energies [erg] of L70.

    Row i holds the element Z = i + 1, and each column is one subshell. A value that is not positive
    means that the table has no binding energy. The array is read-only.
    """
    collionfilepath = Path(pynonthermal.DATADIR, "binding_energies_lotz1970.txt")

    with collionfilepath.open(encoding="utf-8") as f:
        line = f.readline()
        while line.startswith("#"):
            line = f.readline()
        nt_shells, num_elements = (int(x) for x in line.split())
        electron_binding = np.zeros((num_elements, nt_shells))

        for i in range(num_elements):
            line = f.readline()
            while line.startswith("#"):
                line = f.readline()
            linesplit = line.split()
            assert len(linesplit) == nt_shells + 1
            assert int(linesplit[0]) == i + 1
            electron_binding[i] = np.array([float(x) for x in linesplit[1:]]) * EV

    # handed straight to callers from the cache, so a write must raise at the mutation site
    electron_binding.flags.writeable = False

    return electron_binding


@lru_cache
def get_shell_configs() -> npt.NDArray[np.int64]:
    """Get the number of electrons in each subshell of each neutral atom.

    Row i holds the element Z = i + 1, and the columns are the subshells of get_binding_energies().
    The array is read-only.
    """
    shellfilepath = Path(pynonthermal.DATADIR, "electron_shell_occupancy.txt")

    with shellfilepath.open(encoding="utf-8") as f:
        line = f.readline()
        while line.startswith("#"):
            line = f.readline()
        nt_shells, num_elements = (int(x) for x in line.split())
        shells_q = np.zeros((num_elements, nt_shells), dtype=int)

        for i in range(num_elements):
            line = f.readline()
            while line.startswith("#"):
                line = f.readline()
            linesplit = line.split()
            assert len(linesplit) == nt_shells + 1
            assert int(linesplit[0]) == i + 1
            shells_q[i, :] = np.array([int(x) for x in linesplit[1:]])
            assert sum(shells_q[i]) == i + 1

    # handed straight to callers from the cache, so a write must raise at the mutation site
    shells_q.flags.writeable = False

    return shells_q


def get_shell_occupancies(atomic_number: int, ion_stage: int) -> npt.NDArray[np.int64]:
    """Get the number of electrons in each subshell of one ion.

    The values are those of the neutral atom of get_shell_configs(), with the outermost electrons
    removed. A ValueError reports an element that the shell tables do not hold. The array is read-only.
    """
    # An ion outside the tables gave a row of another element, a bare AssertionError, or a bare
    # IndexError.
    # The check runs before the cache. A float or a bool that is equal to a cached integer key
    # otherwise got the cached array with no check.
    atomic_number, ion_stage = _check_ion(atomic_number, ion_stage)
    z_max = min(len(get_shell_configs()), len(get_binding_energies()))
    if atomic_number > z_max:
        msg = f"the shell tables hold the elements up to Z={z_max}, so they have no shells for Z={atomic_number}"
        raise ValueError(msg)
    return _get_shell_occupancies_cached(atomic_number, ion_stage)


@cache
def _get_shell_occupancies_cached(atomic_number: int, ion_stage: int) -> npt.NDArray[np.int64]:
    # the occupancies of get_shell_occupancies() for a checked ion. Cached, like the two tables it
    # reads, because every ionisation cross section evaluation needs it and it depends only on the ion.
    electron_binding = get_binding_energies()
    all_shells_q = get_shell_configs()
    nbound = atomic_number - ion_stage + 1
    element_shells_q_neutral = all_shells_q[atomic_number - 1]
    shellcount = min(len(element_shells_q_neutral), len(electron_binding[atomic_number - 1]))
    element_shells_q: npt.NDArray[np.int64] = np.zeros_like(element_shells_q_neutral)

    electron_count = 0
    for shellindex in range(shellcount):
        electronsinshell_neutral = element_shells_q_neutral[shellindex]

        electronsinshell = 0
        if (electron_count + electronsinshell_neutral) <= nbound:
            electronsinshell = electronsinshell_neutral
        else:
            electronsinshell = nbound - electron_count
        assert electronsinshell <= electronsinshell_neutral
        element_shells_q[shellindex] = electronsinshell
        electron_count += electronsinshell
        assert electron_count <= nbound

    assert sum(element_shells_q) == nbound

    # the cached array is handed straight to callers, so make a write raise at the mutation site
    # rather than silently changing the occupancies every later cross section evaluation sees
    element_shells_q.flags.writeable = False

    return element_shells_q


def get_sum_q_over_binding_energy(atomic_number: int, ion_stage: int, ionpot_ev: float) -> float:
    """Get the sum over the subshells of one ion of q / max(B, I) [erg^-1].

    q is the number of electrons in a subshell, B is its binding energy, and I is ionpot_ev. A
    subshell without a binding energy takes the binding energy of the next inner subshell.
    get_workfn_ev() uses the sum.
    """
    # LJS: translated from artis nonthermal.cc
    # the chained comparison also rejects nan, and it raises TypeError for a str, which float() accepts
    if _is_bool(ionpot_ev) or not 0.0 < ionpot_ev < math.inf:
        msg = f"ionpot_ev must be greater than zero and finite but is {ionpot_ev!r}"
        raise ValueError(msg)
    electron_binding = get_binding_energies()
    q = get_shell_occupancies(atomic_number, ion_stage)

    total = 0.0
    for electron_loop in range(q.size):
        electronsinshell = q[electron_loop]
        if (electronsinshell) > 0:
            enbinding = electron_binding[atomic_number - 1][electron_loop]
            # a Python float, because the product underflows in half precision
            ionpot = float(ionpot_ev) * EV
            if enbinding <= 0:
                # fall back to the next shell in, which a negative index would silently
                # turn into the outermost shell instead
                if electron_loop == 0:
                    msg = f"No binding energy for the innermost shell of Z={atomic_number}"
                    raise ValueError(msg)
                enbinding = electron_binding[atomic_number - 1][electron_loop - 1]
                assert enbinding > 0

            # Python floats, so that the sum has the float type of the annotation
            total += float(electronsinshell) / max(float(enbinding), ionpot)

    return total


def get_workfn_ev(
    atomic_number: int, ion_stage: int, ionpot_ev: float, Zbar: float, lotz_a_cm2_ev2: float = LOTZ_A_CM2_EV2
) -> float:
    """Get an estimate [eV] of the work per ion pair W of one ion, without a Spencer-Fano solution.

    This is the A80 approximation 1/W = sigma / L, with both terms in their high-energy limits and
    without the losses to the free electrons. It is an estimate of the effective ionisation
    potential. Zbar is the mean atomic number of the plasma (see pynonthermal.base.get_Zbar()), and
    lotz_a_cm2_ev2 [cm^2 eV^2] is the constant of the Lotz formula.
    """
    if _is_bool(Zbar) or not 0.0 < Zbar < math.inf:
        msg = f"Zbar must be greater than zero and finite but is {Zbar!r}"
        raise ValueError(msg)
    if _is_bool(lotz_a_cm2_ev2) or not 0.0 < lotz_a_cm2_ev2 < math.inf:
        msg = f"lotz_a_cm2_ev2 must be greater than zero and finite but is {lotz_a_cm2_ev2!r}"
        raise ValueError(msg)
    # the approximation reduces to the sum of the shell occupancies over the binding energies
    binding = get_sum_q_over_binding_energy(atomic_number, ion_stage, ionpot_ev)
    # Python floats, because the quotient by a float16 Zbar underflows to zero in half precision
    oneoverW = float(lotz_a_cm2_ev2) * EV * EV * binding / float(Zbar) / (2 * math.pi * pow(QE, 4))

    return (1 / oneoverW) / EV


def get_lotz_xs_ionisation_vec(
    shell: Mapping[str, int | float], arr_en_ev: npt.NDArray[np.float64], lotz_a_cm2_ev2: float = LOTZ_A_CM2_EV2
) -> npt.NDArray[np.float64]:
    """Get the Lotz ionisation cross section [cm^2] of one subshell at each energy of arr_en_ev [eV].

    This is A80 equation 3.38, with its relativistic terms, and the constant A of the Lotz formula
    lotz_a_cm2_ev2 [cm^2 eV^2]. shell is a row of pynonthermal.collion.read_colliondata() with
    n < 0, and -l is the index of its subshell. The cross section is zero at and below the
    ionisation potential of the shell.
    """
    arr_en_erg = arr_en_ev * EV

    # relativistic, to match the relativistic correction terms in the Axelrod equation below. The
    # classical form reaches one at 255 keV, above which every cross section was silently set to zero.
    betasq = get_betasq(arr_en_ev)

    atomic_number = int(shell["Z"])
    ion_stage = int(shell["ion_stage"])
    ionpot_ev = shell["ionpot_ev"]
    # the chained comparison also rejects nan, and it raises TypeError for a str, which float() accepts
    if _is_bool(ionpot_ev) or not 0.0 < ionpot_ev < math.inf:
        msg = f"the ionpot_ev of a shell must be greater than zero and finite but is {ionpot_ev!r}"
        raise ValueError(msg)
    # a Python float, because the conversion of a float16 potential to erg underflows to zero
    ionpot_ev = float(ionpot_ev)
    shellindex = -int(shell["l"])

    electronsinshell = get_shell_occupancies(atomic_number, ion_stage)[shellindex]

    p = ionpot_ev * EV

    # WARNING: The Axelrod equation uses both ln() and log10(), but the log10() term is likely a typo and has been
    # corrected to ln(). Fortunately, the electrons at our typical EMAX of 16 keV are only mildly relativistic
    # (the electron rest energy is 511 keV), and the log(1 - beta^2) term is small anyway.
    valid = arr_en_erg > p
    with np.errstate(divide="ignore", invalid="ignore"):
        part_sigma_shell = (
            electronsinshell / p * (np.log(betasq * ME * CLIGHT**2 / 2.0 / p) - np.log(1 - betasq) - betasq)
        )
        xs: npt.NDArray[np.float64] = 2 * lotz_a_cm2_ev2 * EV * EV / betasq / ME / CLIGHT**2 * part_sigma_shell

    return np.where(valid & (part_sigma_shell > 0), xs, 0.0)
