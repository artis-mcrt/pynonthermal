"""Shared checks, the energy grid helpers, and the loss function of the free electrons.

The comments and the docstrings of this module cite these publications by their labels:

- KF92: Kozma & Fransson 1992, ApJ, 390, 602-621, doi:10.1086/171311
- SH71: Schunk & Hays 1971, Planet. Space Sci., 19, 113-117, doi:10.1016/0032-0633(71)90071-7
"""

import math
import warnings
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import numpy.typing as npt

from pynonthermal.constants import CLIGHT
from pynonthermal.constants import EV
from pynonthermal.constants import H
from pynonthermal.constants import ME
from pynonthermal.constants import QE

DATADIR = Path(__file__).absolute().parent / "data"

# ion_stage is one more than the charge. A caller who uses the charge gives a stage of 0 for a
# neutral atom, so the messages that reject a stage below 1 give this hint.
ION_STAGE_HINT: str = "ion_stage is one more than the charge, so a neutral atom is ion_stage 1"


def _warn(message: str, category: type[Warning] = UserWarning) -> None:
    warnings.warn(message, category, stacklevel=2, skip_file_prefixes=_PACKAGE_MODULE_FILES)


# The warnings of the package name the line of the caller outside the modules of the package,
# whatever the depth of the call inside them. A fixed stacklevel names a line in the package when the
# depth changes. The prefixes are the module files and not the directory. The directory also holds
# the tests, and a warning must name a line in a test.
# The directory comes from the file name of a code object of this module, because the frames give that
# form of the path. pathlib removes a doubled separator, so a pathlib path can fail to match. The
# module names come from the source files, or from the compiled files of an install without them.
# Each prefix ends before the suffix of the file, because Python 3.13 does not match a prefix that
# is the whole file name.
_PACKAGE_MODULE_FILES: tuple[str, ...] = tuple(
    _warn.__code__.co_filename.removesuffix("base.py") + module_name
    for module_name in sorted(
        {path.name.split(".")[0] for path in Path(__file__).parent.iterdir() if path.suffix in {".py", ".pyc"}}
    )
)


def _check_bool(value: object, name: str) -> bool:
    # a Python or numpy bool, as a Python bool. A string such as "False" is true in a condition, so it
    # must not pass.
    if not isinstance(value, bool | np.bool_):
        msg = f"{name} must be True or False but is {value!r}"
        raise TypeError(msg)
    return bool(value)


def _is_bool(value: object) -> bool:
    # a Python or numpy bool. A bool passes a numeric comparison as 0 or 1, so every check of a
    # number rejects it first. Else True became a density of 1 cm^-3 or a temperature of 1 K.
    return isinstance(value, bool | np.bool_)


def _is_integer(value: object) -> bool:
    # a Python or numpy integer, but not a bool, which is an int in Python
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _check_ion(Z: int, ion_stage: int, needs_electron: bool = False) -> tuple[int, int]:
    """Check an ion identity, and get Z and ion_stage as Python integers.

    ion_stage is one more than the charge, so it runs from 1 (neutral) to Z + 1 (the bare
    nucleus). With needs_electron, the bare nucleus is rejected. An ionisation or an excitation
    needs a bound electron.
    """
    if not _is_integer(Z) or Z < 1:
        msg = f"Z must be an integer of at least 1 but is {Z!r}"
        raise ValueError(msg)
    Z = int(Z)
    if not _is_integer(ion_stage) or not 1 <= ion_stage <= Z + 1:
        msg = f"ion_stage of Z={Z} must be an integer between 1 and {Z + 1} but is {ion_stage!r}"
        if _is_integer(ion_stage) and ion_stage < 1:
            msg = f"{msg}. {ION_STAGE_HINT}"
        raise ValueError(msg)
    ion_stage = int(ion_stage)
    if needs_electron and ion_stage == Z + 1:
        msg = f"Z={Z} ion_stage {ion_stage} is a bare nucleus, which has no bound electron"
        raise ValueError(msg)
    return Z, ion_stage


# A cross section sigma(E) [cm^2] at an array of electron energies [eV].
# An IonisationChannel holds one of these, because calculate_N_e() evaluates an ionisation cross
# section between the points of the solver energy grid. A channel built from an array on that grid
# interpolates the array there.
type CrossSectionFunc = Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]


def get_xs_on_grid(
    xs: npt.NDArray[np.float64] | CrossSectionFunc, engrid: npt.NDArray[np.float64], name: str
) -> npt.NDArray[np.float64]:
    """Get the cross sections [cm^2] of xs on the energy grid engrid [eV], and check them.

    xs is either an array on engrid or a function of an array of energies [eV]. name identifies
    xs in an error message. The result is a new read-only array. A later write to the array of
    the caller, or to a buffer that the function of the caller keeps, cannot change it.
    """
    # isinstance first, because callable() alone leaves the type checkers with an array that
    # might also be callable
    if isinstance(xs, np.ndarray):
        arr_xs = xs
    elif callable(xs):
        arr_xs = xs(engrid)
    else:
        msg = f"{name} must be a numpy array on the energy grid, but it is a {type(xs).__name__}"
        raise TypeError(msg)

    # np.array copies, so the checks below hold for the lifetime of the result
    xs_grid = np.array(arr_xs, dtype=np.float64)

    if xs_grid.shape != engrid.shape:
        msg = (
            f"{name} must give one value for each of the {len(engrid)} energies of engrid,"
            f" but it gave an array of shape {xs_grid.shape}"
        )
        raise ValueError(msg)

    if not np.isfinite(xs_grid).all():
        msg = f"{name} must be finite at every energy of the grid"
        raise ValueError(msg)

    if not (xs_grid >= 0.0).all():
        msg = f"{name} must be non-negative but its lowest value is {xs_grid.min()} cm^2"
        raise ValueError(msg)

    # handed on to the solver, so a write must raise at the mutation site
    xs_grid.flags.writeable = False

    return xs_grid


def get_betasq(en_ev: npt.NDArray[np.float64] | float) -> npt.NDArray[np.float64]:
    """Get (v/c)^2 for an electron of kinetic energy en_ev [eV], relativistically.

    The classical 2 * en_ev * EV / (ME * CLIGHT**2) reaches one at 255 keV and is already 5 per cent
    high at 16 keV, which is within the range of emax_ev this package is used over.
    """
    gamma = np.asarray(en_ev, dtype=np.float64) * EV / (ME * CLIGHT**2) + 1.0

    return 1.0 - 1.0 / gamma**2


def electronlossfunction(energy_ev: float, n_e_cgs: float) -> float:
    """Get the loss function L(E) [eV cm^-1] of a non-thermal electron to the free thermal electrons.

    L(E) is the energy loss rate -dE/dx of an electron of kinetic energy energy_ev [eV] in a plasma
    with the free electron density n_e_cgs [cm^-3]. It follows KF92: their equation 1 above 14 eV and
    their equation 2 below it, with the plasma energy zeta_e of their equation 3 in the high-energy
    Coulomb logarithm. The value is positive.

    A ValueError reports a density or an energy that is not positive and finite. It also reports a
    plasma that is so dense that the Coulomb logarithm is not positive.
    """
    # the chained comparisons also reject nan, for which every comparison is False
    if _is_bool(n_e_cgs) or not 0.0 < n_e_cgs < math.inf:
        # the plasma frequency would be zero, making the Coulomb logarithm infinite
        msg = f"the free-electron loss function requires a positive finite free electron density but n_e is {n_e_cgs}"
        raise ValueError(msg)
    if _is_bool(energy_ev) or not 0.0 < energy_ev < math.inf:
        msg = f"the free-electron loss function requires a positive finite energy but energy_ev is {energy_ev}"
        raise ValueError(msg)

    # Python floats, because a numpy float32 argument makes the products below float32. The factor
    # QE**4 is about 5e-37, so the loss rate then underflows to zero.
    n_e_cgs = float(n_e_cgs)
    n_e = n_e_cgs
    energy = float(energy_ev) * EV  # convert eV to erg

    omegap = math.sqrt(4 * math.pi * n_e_cgs * QE**2 / ME)
    zetae = H * omegap / 2 / math.pi

    # KF92 give separate Coulomb logarithms above and below 14 eV, and the two do not meet there. At 14 eV the
    # branch below is lower by ln(exp(eulergamma) * QE^2 / (hbar * v)), which is about 0.56. That is a step of
    # about 2.6 to 3.6 per cent in the loss rate for free electron densities from 1e5 to 1e10 cm^-3. The step is
    # part of the published prescription and of the ARTIS implementation that this code follows. So the code
    # keeps the step, and it does not smooth the step with a formula that no publication gives.
    if energy_ev > 14:
        coulomblog_arg = 2 * energy / zetae
    else:
        v = math.sqrt(2 * energy / ME)  # velocity in cm/s (energy is in erg and ME in g, so cgs)
        # KF92 eq. 2 describes the gamma in this Coulomb logarithm as "Euler's
        # constant (Schunk & Hays 1971)", but SH71 (page 114) define it by "ln gamma is
        # Euler's constant", i.e. gamma = exp(0.5772) = 1.781 rather than 0.5772 itself.
        exp_eulergamma = math.exp(np.euler_gamma)
        coulomblog_arg = ME * pow(v, 3) / (exp_eulergamma * pow(QE, 2) * omegap)

    # Both branches lose their meaning once the plasma is dense enough that the Coulomb logarithm
    # reaches zero, which would put a non-positive loss rate on the Spencer-Fano matrix diagonal. The
    # low-energy branch fails first, at n_e ~ 7e19 for a 1 eV electron against ~6e23 for the other.
    # The limit falls as the cube of the energy, so it is n_e ~ 7e16 at the 0.1 eV bottom of the
    # default grid of SpencerFanoSolver.
    if coulomblog_arg <= 1.0:
        msg = (
            f"the free-electron loss function is not valid at {energy_ev} eV for n_e = {n_e_cgs} cm^-3."
            f" The plasma energy hbar*omega_p is {zetae / EV:.3g} eV, which is too near to the electron energy."
            " Then the Coulomb logarithm is not positive."
        )
        raise ValueError(msg)

    lossfunc = n_e * 2 * math.pi * QE**4 / energy * math.log(coulomblog_arg)

    # lossfunc is now [erg / cm]
    return lossfunc / EV  # return as [eV / cm]


def _get_lossvec(energies_ev: npt.NDArray[np.float64], n_e_cgs: float) -> npt.NDArray[np.float64]:
    # electronlossfunction() at every energy of an array, in one pass of numpy. The solver needs the loss
    # function at every grid energy, and 4096 calls of the scalar function took most of the time of the
    # heating fraction. The formulas and the order of the products are those of electronlossfunction().
    arr_en_ev = np.asarray(energies_ev, dtype=np.float64)
    if not (np.isfinite(arr_en_ev) & (arr_en_ev > 0.0)).all() or not 0.0 < n_e_cgs < math.inf or _is_bool(n_e_cgs):
        # the scalar function gives the message of the first bad value
        for energy_ev in arr_en_ev.tolist():
            electronlossfunction(energy_ev, n_e_cgs)
    n_e = float(n_e_cgs)
    energy = arr_en_ev * EV
    omegap = math.sqrt(4 * math.pi * n_e * QE**2 / ME)
    zetae = H * omegap / 2 / math.pi
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.sqrt(2 * energy / ME)
        coulomblog_arg = np.where(
            arr_en_ev > 14, 2 * energy / zetae, ME * v**3 / (math.exp(np.euler_gamma) * QE**2 * omegap)
        )
    invalid = coulomblog_arg <= 1.0
    if invalid.any():
        # the scalar function gives the message of the first energy where the logarithm is not positive
        electronlossfunction(float(arr_en_ev[np.argmax(invalid)]), n_e)
    lossvec: npt.NDArray[np.float64] = n_e * 2 * math.pi * QE**4 / energy * np.log(coulomblog_arg) / EV
    return lossvec


def _get_n_e_limit(energy_ev: float) -> float:
    # the free electron density [cm^-3] at which the Coulomb logarithm of electronlossfunction() is zero
    # at this energy. The loss function is valid only below this density. The limit increases with the
    # energy, so the lowest energy of a grid gives the limit of the grid.
    energy = energy_ev * EV
    if energy_ev > 14:
        omegap_limit = 4 * math.pi * energy / H
    else:
        omegap_limit = ME * math.sqrt(2 * energy / ME) ** 3 / (math.exp(np.euler_gamma) * QE**2)
    return omegap_limit**2 * ME / (4 * math.pi * QE**2)


def get_n_tot(ions: Iterable[tuple[int, int]], ionpopdict: Mapping[tuple[int, int], float]) -> float:
    """Get the total number density [cm^-3] of the nuclei of the ions, from ionpopdict."""
    n_tot = 0.0
    for Z, ion_stage in ions:
        n_tot += ionpopdict[(Z, ion_stage)]
    return n_tot


def get_Zbar(ions: Iterable[tuple[int, int]], ionpopdict: Mapping[tuple[int, int], float]) -> float:
    """Get the mean atomic number of the ions, weighted by their number densities in ionpopdict.

    This is the mean number of protons per nucleus.
    """
    # a list, because the sum of the densities and the loop below both read the ions. A second pass
    # over a generator finds nothing, and then Zbar was zero.
    ions = list(ions)
    Zbar = 0.0
    n_tot = get_n_tot(ions, ionpopdict)
    # the comparison also rejects nan. A total of zero gave a bare ZeroDivisionError.
    if not n_tot > 0.0:
        msg = f"the mean atomic number needs a total number density greater than zero, but the total is {n_tot}"
        raise ValueError(msg)
    for Z, ion_stage in ions:
        n_ion = ionpopdict[(Z, ion_stage)]
        Zbar += Z * n_ion / n_tot

    return Zbar


def _get_energyindex(en_ev: float, engrid: npt.NDArray[np.float64], round_up: bool) -> int:
    # index of the energy bin holding en_ev, clamped into the grid at both ends. A binary search
    # on the grid is exact at the grid points. A division by the grid spacing gave the next bin
    # for most of them.
    if math.isnan(en_ev):
        msg = "the energy must not be nan"
        raise ValueError(msg)
    if round_up:
        index = int(np.searchsorted(engrid, en_ev, side="left"))
    else:
        index = int(np.searchsorted(engrid, en_ev, side="right")) - 1

    return 0 if index < 0 else min(index, len(engrid) - 1)


def get_energyindex_lteq(en_ev: float, engrid: npt.NDArray[np.float64]) -> int:
    """Get the index of the energy bin whose lower boundary is less than or equal to en_ev."""
    return _get_energyindex(en_ev, engrid, round_up=False)


def get_energyindex_gteq(en_ev: float, engrid: npt.NDArray[np.float64]) -> int:
    """Get the index of the energy bin whose lower boundary is greater than or equal to en_ev."""
    return _get_energyindex(en_ev, engrid, round_up=True)
