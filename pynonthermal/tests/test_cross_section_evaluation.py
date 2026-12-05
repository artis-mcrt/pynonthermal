"""Check cross sections between the energy grid points."""

import math

import numpy as np
import numpy.typing as npt
import pytest

import pynonthermal


# The grid interval that contains the potential of 14 eV is from 10.2 eV to 15.2 eV. add_ionisation_channel()
# reads the cross section at 16 energies from 14.04 eV to 15.21 eV, with a spacing of 0.078 eV. The matrix reads it at
# the middles of the next intervals, 17.8 eV and 22.8 eV. At 0.1 eV, the first integral of N(E) reads the
# cross section from 14.1 eV to 14.2 eV. The second integral reads it above 14.2 eV.
@pytest.mark.parametrize(
    ("window_ev", "match_ev"),
    [((14.13, 14.18), r"14\.1"), ((15.3, 15.9), r"15\.")],
    ids=["first integral", "second integral"],
)
@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -1e-17])
def test_invalid_cross_section_between_grid_points(
    invalid_value: float, window_ev: tuple[float, float], match_ev: str
) -> None:
    # each window of invalid values is between the energies that add_ionisation_channel() and the matrix read
    def xs(energy: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        u = energy / 14.0
        values = np.where(energy > 14.0, 1e-17 * np.log(np.maximum(u, 1.0)) / u, 0.0)
        return np.where((energy > window_ev[0]) & (energy < window_ev[1]), invalid_value, values)

    sf = pynonthermal.SpencerFanoSolver(npts=100, emin_ev=0.1, emax_ev=500)
    sf.add_ionisation_channel(1, 1, 1e7, 14.0, xs, channelkey="custom")
    sf.override_n_e(1e7)
    sf.solve(1e8)

    # The heating fraction comes from the terms of the matrix. These terms hold the cross section at the
    # middles of the grid intervals, and a term for the active part. Only N(E) reads the window.
    with pytest.raises(ValueError, match=rf"channel custom.*finite and non-negative.*{match_ev}.* eV"):
        sf.calculate_N_e(0.1)
    assert np.isfinite(sf.yvec).all()
    assert math.isclose(sf.get_frac_sum(), 1.0, abs_tol=1e-9)


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -1e-17])
def test_invalid_cross_section_in_the_threshold_interval(invalid_value: float) -> None:
    # The matrix holds a term for the active part, from 14 eV to 15.2 eV. Thus add_ionisation_channel() reads
    # the cross section there and gives the error.
    def xs(energy: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        u = energy / 14.0
        values = np.where(energy > 14.0, 1e-17 * np.log(np.maximum(u, 1.0)) / u, 0.0)
        return np.where((energy > 14.0) & (energy < 14.2), invalid_value, values)

    sf = pynonthermal.SpencerFanoSolver(npts=100, emin_ev=0.1, emax_ev=500)
    with pytest.raises(ValueError, match=r"channel custom.*finite and non-negative.*14\..* eV"):
        sf.add_ionisation_channel(1, 1, 1e7, 14.0, xs, channelkey="custom")
    # the rejected call leaves the solver unchanged
    assert not sf.ionpopdict
    assert not sf.sfmatrix.any()


def test_wrong_cross_section_shape_between_grid_points() -> None:
    def xs(energy: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        values = np.where(energy > 14.0, 1e-17, 0.0)
        if ((energy > 15.3) & (energy < 15.9)).any():
            return values[:-1]
        return values

    sf = pynonthermal.SpencerFanoSolver(npts=100, emin_ev=0.1, emax_ev=500)
    sf.add_ionisation_channel(1, 1, 1e7, 14.0, xs, channelkey="custom")
    sf.override_n_e(1e7)
    sf.solve(1e8)

    with pytest.raises(ValueError, match="channel custom must have shape"):
        sf.calculate_N_e(0.1)


def test_wrong_cross_section_shape_in_the_threshold_interval() -> None:
    def xs(energy: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        values = np.where(energy > 14.0, 1e-17, 0.0)
        if ((energy > 14.0) & (energy < 14.2)).any():
            return values[:-1]
        return values

    sf = pynonthermal.SpencerFanoSolver(npts=100, emin_ev=0.1, emax_ev=500)
    with pytest.raises(ValueError, match="channel custom must have shape"):
        sf.add_ionisation_channel(1, 1, 1e7, 14.0, xs, channelkey="custom")


def test_function_that_ignores_its_argument() -> None:
    # The function gives its values on the grid for each argument. The probe of add_ionisation_channel() finds
    # this before the term of the active part reads the function.
    sf = pynonthermal.SpencerFanoSolver(npts=100, emin_ev=0.1, emax_ev=500)
    values = np.where(sf.engrid_mid > 14.0, 1e-17, 0.0)

    def xs(_energy: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return values

    with pytest.raises(ValueError, match="channel custom must give one value for each energy that it receives"):
        sf.add_ionisation_channel(1, 1, 1e7, 14.0, xs, channelkey="custom")
    assert not sf.ionpopdict
