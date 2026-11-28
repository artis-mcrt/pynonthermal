"""Check cross sections between the energy grid points."""

import math

import numpy as np
import numpy.typing as npt
import pytest

import pynonthermal


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -1e-17])
def test_invalid_cross_section_between_grid_points(invalid_value: float) -> None:
    # the grid interval that contains the potential of 14 eV is from 10.2 eV to 15.2 eV, and the middles of
    # the next two intervals are at 17.8 eV and 22.8 eV. The invalid values are between 15.3 eV and 15.5 eV,
    # so the solver does not read them for the matrix.
    def xs(energy: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        u = energy / 14.0
        values = np.where(energy > 14.0, 1e-17 * np.log(np.maximum(u, 1.0)) / u, 0.0)
        return np.where((energy > 15.3) & (energy < 15.5), invalid_value, values)

    sf = pynonthermal.SpencerFanoSolver(npts=100, emin_ev=0.1, emax_ev=500)
    sf.add_ionisation_channel(1, 1, 1e7, 14.0, xs, channelkey="custom")
    sf.override_n_e(1e7)
    sf.solve(1e8)

    # the heating fraction comes from the terms of the matrix, which hold the cross section at the grid
    # energies, and its mean over the interval that contains the potential. N(E) reads the cross section
    # between the other grid points.
    with pytest.raises(ValueError, match=r"channel custom.*finite and non-negative.*15\..* eV"):
        sf.calculate_N_e(0.1)
    assert np.isfinite(sf.yvec).all()
    assert math.isclose(sf.get_frac_sum(), 1.0, abs_tol=1e-9)


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -1e-17])
def test_invalid_cross_section_in_the_threshold_interval(invalid_value: float) -> None:
    # the matrix holds the mean of the cross section over the grid interval that contains the potential, so
    # the add call reads the cross section there and gives the error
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
        if ((energy > 15.3) & (energy < 15.5)).any():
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
