"""Check the grid interval that contains the potential of a direct ionisation channel."""

import math

import numpy as np
import numpy.typing as npt
import pytest

import pynonthermal


def _xs_narrow(energies_ev: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    # a cross section that is not zero only from 10.2 eV to 10.8 eV, inside one interval of a 1 eV grid
    u = (energies_ev - 10.2) / 0.6
    return np.where((u > 0.0) & (u < 1.0), 4e-15 * u * (1.0 - u), 0.0)


def _get_narrow_channel_solver(npts: int) -> pynonthermal.SpencerFanoSolver:
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=101, npts=npts)
    sf.add_ionisation_channel(8, 1, 1e8, 10.2, _xs_narrow)
    sf.override_n_e(1e6)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)
    return sf


def test_channel_inside_one_interval_has_its_ionisation() -> None:
    # On 101 points, the cross section is all inside the interval from 10 eV to 11 eV, which starts below
    # the potential. With zero in that column, the ionisation fraction was zero. Grids of 401 and 801 points
    # resolve the cross section. A grid of 6401 points gives 0.01565.
    sf_coarse = _get_narrow_channel_solver(101)
    sf_fine = _get_narrow_channel_solver(401)
    sf_finer = _get_narrow_channel_solver(801)
    for sf in (sf_coarse, sf_fine, sf_finer):
        assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-12)

    assert sf_finer.get_frac_ionisation_tot() == pytest.approx(0.01565, rel=0.03)
    assert sf_fine.get_frac_ionisation_tot() == pytest.approx(0.01565, rel=0.03)
    assert sf_coarse.get_frac_ionisation_tot() == pytest.approx(0.01565, rel=0.1)

    # the column of the interval holds the integral of the cross section over the interval, per deltaen
    channel = sf_coarse._ionisation_channels[8, 1][0]
    assert np.flatnonzero(channel.xs_grid).tolist() == [9]
    assert math.isclose(channel.xs_grid[9], 4e-15 * 0.6 / 6.0, rel_tol=5e-3)


@pytest.mark.parametrize("ionpot_ev", [30.0, 30.2, 30.5, 30.9])
@pytest.mark.parametrize("emin_ev", [1.0, 0.25])
def test_threshold_column_holds_the_energy_of_each_ionisation(ionpot_ev: float, emin_ev: float) -> None:
    # The sum of the rows of a column times deltaen is the energy that the matrix takes from the heating for
    # one ionisation in that column. The solver counts the primary of column j at engrid[j] + deltaen, so the
    # rows hold its loss epsilon up to that energy less E_0. The rows also hold the energy of the secondary
    # above E_0, with the opposite sign. The test gets both means from a quadrature of the distribution of
    # KF92 equation 4, for a primary at the middle of the part of the interval above the potential.
    def xs(energies_ev: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        u = np.maximum(energies_ev / ionpot_ev, 1.0)
        return 1e-16 * np.log(u) / u

    sf = pynonthermal.SpencerFanoSolver(emin_ev=emin_ev, emax_ev=emin_ev + 300.0, npts=301)
    sf.add_ionisation_channel(10, 1, 1.0, ionpot_ev, xs)
    channel = sf._ionisation_channels[10, 1][0]
    column = int(np.flatnonzero(sf.engrid <= ionpot_ev)[-1])
    assert channel.xs_grid[column] > 0.0
    assert not channel.xs_grid[:column].any()

    E_0 = float(sf.engrid[0])
    J = channel.J_ev
    en_primary = 0.5 * (ionpot_ev + float(sf.engrid[column]) + sf.deltaen)
    arr_epsilon = np.linspace(ionpot_ev, 0.5 * (en_primary + ionpot_ev), 200001)
    arr_pdf = 1.0 / (1.0 + ((arr_epsilon - ionpot_ev) / J) ** 2)
    arr_pdf /= np.trapezoid(arr_pdf, arr_epsilon)
    loss_on_grid = np.minimum(arr_epsilon, float(sf.engrid[column]) + sf.deltaen - E_0)
    secondary_above_e0 = np.maximum(arr_epsilon - ionpot_ev - E_0, 0.0)
    expected_ev = float(np.trapezoid(arr_pdf * (loss_on_grid - secondary_above_e0), arr_epsilon))

    energy_ev = sf.deltaen * sf.sfmatrix[:, column].sum() / (channel.xs_grid[column] * sf.deltaen)
    assert math.isclose(energy_ev, expected_ev, rel_tol=1e-8)
    # the terms of the column are in the rows at and below the diagonal
    assert not sf.sfmatrix[column + 1 :, column].any()

    sf.override_n_e(0.01)
    sf.solve(deposition_ev_per_s_per_cm3=1.0)
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-12)


def test_threshold_column_reduces_the_grid_error() -> None:
    # Each built-in shell has its ionisation in the interval that contains its potential. Without that
    # interval, the ionisation fraction of this oxygen plasma was 0.24914 on 400 points. A grid of 12000
    # points gives 0.24998.
    sf = pynonthermal.SpencerFanoSolver(npts=400)
    sf.add_element(Z=8, ion_densities={1: 5e7, 2: 5e7})
    sf.solve(deposition_ev_per_s_per_cm3=1e5)
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-11)
    assert sf.get_frac_ionisation_tot() == pytest.approx(0.24998, abs=5e-4)


def test_threshold_column_with_auger_electrons_and_a_balance() -> None:
    # A double ionisation with its potential inside an interval: the column of that interval also has the
    # source of the Auger electron. The stages of a balance add the column through their unit matrices.
    def xs_double(energies_ev: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        u = np.maximum(energies_ev / 60.3, 1.0)
        return 2e-18 * np.log(u) / u

    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=3000, npts=300)
    sf.add_element(Z=8, n_elem=1e8, recomb_ratecoeffs={2: 1e-12, 3: 3e-12, 4: 5e-12, 5: 1e-11})
    sf.add_ionisation_channel(8, 1, None, 60.3, xs_double, channelkey="double", n_ejected=2)
    channel = next(channel for channel in sf._ionisation_channels[8, 1] if channel.key == "double")
    column = int(np.flatnonzero(sf.engrid <= 60.3)[-1])
    assert channel.auger_electron_energy_ev > 0.0
    assert channel.xs_grid[column] > 0.0

    sf.solve(deposition_ev_per_s_per_cm3=1e3)
    assert sf.get_ionisation_ratecoeff(8, 1, n_ejected=2) > 0.0
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-11)
    assert math.isclose(sum(sf.get_ion_fractions(8).values()), 1.0, rel_tol=1e-9)


def test_array_cross_section_in_the_threshold_interval() -> None:
    # An array has only the values at the middles of the intervals. The solver interpolates it for the mean
    # over the interval that contains the potential, so the result is near that of the function.
    def xs(energies_ev: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        u = np.maximum(energies_ev / 35.4, 1.0)
        return 1e-16 * np.log(u) / u

    results = []
    for use_array in (False, True):
        sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=3000, npts=300)
        sf.add_ionisation_channel(8, 2, 1e8, 35.4, xs(sf.engrid_mid) if use_array else xs)
        sf.solve(deposition_ev_per_s_per_cm3=1e5)
        assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-12)
        results.append(sf.get_frac_ionisation_tot())
    assert results[1] == pytest.approx(results[0], rel=5e-3)


def test_potential_at_the_ends_of_the_grid() -> None:
    # the potential at emin_ev: the first interval is all active
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=101, npts=101)
    sf.add_ionisation_channel(8, 1, 1e8, 1.0, np.where(sf.engrid_mid > 1.0, 1e-16, 0.0))
    sf.override_n_e(1e6)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)
    assert sf._ionisation_channels[8, 1][0].xs_grid[0] > 0.0
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-12)

    # the potential at emax_ev: the column of the last grid point holds the interval above it
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=101, npts=101)
    sf.add_ionisation_channel(8, 1, 1e8, 101.0, np.where(sf.engrid_mid > 101.0, 1e-16, 0.0))
    sf.override_n_e(1e6)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-12)
