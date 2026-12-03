"""Check the grid interval that contains the potential of a direct ionisation channel."""

import math
import typing as t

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
    # the potential. The fill starts at 11 eV, and the ionisation fraction was zero. Grids of 401 and 801
    # points resolve the cross section. A grid of 6401 points gives 0.01565.
    sf_coarse = _get_narrow_channel_solver(101)
    sf_fine = _get_narrow_channel_solver(401)
    sf_finer = _get_narrow_channel_solver(801)
    for sf in (sf_coarse, sf_fine, sf_finer):
        assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-12)
        assert sf.get_frac_ionisation_tot() == pytest.approx(0.01565, rel=0.03)

    # the first column above the potential holds the integral of the cross section, per deltaen
    channel = sf_coarse._ionisation_channels[8, 1][0]
    assert np.flatnonzero(channel.xs_grid).tolist() == [10]
    assert sf_coarse.engrid[10] == 11.0
    assert math.isclose(channel.xs_grid[10], 4e-15 * 0.6 / 6.0, rel_tol=5e-3)


def test_active_part_reduces_the_grid_error() -> None:
    # Each built-in shell has the cross section between its potential and the first grid point above it.
    # Without that part, the ionisation fraction of this oxygen plasma was 0.24602 on 200 points and 0.24914
    # on 400 points. A grid of 12000 points gives 0.24998.
    for npts, abs_tol in ((200, 2e-3), (400, 3e-4)):
        sf = pynonthermal.SpencerFanoSolver(npts=npts)
        sf.add_element(Z=8, ion_densities={1: 5e7, 2: 5e7})
        sf.solve(deposition_ev_per_s_per_cm3=1e5)
        assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-11)
        assert sf.get_frac_ionisation_tot() == pytest.approx(0.24998, abs=abs_tol)


def test_electrons_below_the_potential_do_not_ionise() -> None:
    # One grid interval of 15.6 eV holds the potential of 13.6 eV of neutral oxygen, and the gas has almost
    # no free electrons. The cross section of the active part is in the first column above the potential,
    # which holds only electrons that can ionise. With that cross section in the column of the interval of
    # the potential, the electrons below the potential also ionised. The heating fraction was then 0.002.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=0.1, emax_ev=16000, npts=1024)
    sf.add_ionisation(8, 1, 1e8)
    sf.override_n_e(1e3)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)
    assert sf.deltaen > 13.6
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-11)
    # grids of 16001 points give 0.24
    assert 0.2 < sf.get_frac_heating() < 0.4


def test_active_part_with_auger_electrons_and_a_balance() -> None:
    # a double ionisation with its potential inside an interval, in the unit matrices of a balance
    def xs_double(energies_ev: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        u = np.maximum(energies_ev / 60.3, 1.0)
        return 2e-18 * np.log(u) / u

    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=3000, npts=300)
    sf.add_element(Z=8, n_elem=1e8, recomb_ratecoeffs={2: 1e-12, 3: 3e-12, 4: 5e-12, 5: 1e-11})
    sf.add_ionisation_channel(8, 1, None, 60.3, xs_double, channelkey="double", n_ejected=2)
    channel = next(channel for channel in sf._ionisation_channels[8, 1] if channel.key == "double")
    first_column = int(np.flatnonzero(sf.engrid > 60.3)[0])
    assert channel.auger_electron_energy_ev > 0.0
    assert channel.xs_grid[first_column] > xs_double(sf.engrid_mid[first_column : first_column + 1])[0]

    sf.solve(deposition_ev_per_s_per_cm3=1e3)
    assert sf.get_ionisation_ratecoeff(8, 1, n_ejected=2) > 0.0
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-11)
    assert math.isclose(sum(sf.get_ion_fractions(8).values()), 1.0, rel_tol=1e-9)


def test_array_cross_section_in_the_threshold_interval() -> None:
    # An array has only the values at the middles of the intervals. The solver interpolates it between the
    # potential and the first grid point above it, so the result is near that of the function.
    def xs(energies_ev: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        u = np.maximum(energies_ev / 35.4, 1.0)
        return 1e-16 * np.log(u) / u

    xs_first_column = []
    results = []
    for use_array in (False, True):
        sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=3000, npts=300)
        sf.add_ionisation_channel(8, 2, 1e8, 35.4, xs(sf.engrid_mid) if use_array else xs)
        first_column = int(np.flatnonzero(sf.engrid > 35.4)[0])
        xs_first_column.append(sf._ionisation_channels[8, 2][0].xs_grid[first_column])
        # the term of the active part adds 19 % to the value at the middle of the interval
        assert xs_first_column[-1] > 1.1 * xs(sf.engrid_mid[first_column : first_column + 1])[0]
        sf.solve(deposition_ev_per_s_per_cm3=1e5)
        assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-12)
        results.append(sf.get_frac_ionisation_tot())
    # The array and the function agree to 2.3 % in the first column. The ionisation fractions agree better,
    # because the term is a small part of the ionisation.
    assert math.isclose(xs_first_column[1], xs_first_column[0], rel_tol=5e-2)
    assert results[1] == pytest.approx(results[0], rel=5e-3)


def test_array_cross_section_with_the_potential_at_emin() -> None:
    # The first interval is all above the potential. The value of an array for that interval applies from
    # emin_ev to the middle of the interval. With zero below the middle, the first column above the
    # potential had one half of the cross section of the first interval.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=101, npts=101)
    sf.add_ionisation_channel(8, 1, 1e8, 1.0, np.full(101, 1e-16))
    channel = sf._ionisation_channels[8, 1][0]
    assert channel.xs_grid[0] == 0.0
    assert math.isclose(channel.xs_grid[1], 2e-16, rel_tol=1e-12)
    assert np.array_equal(channel.xs_grid[2:], np.full(99, 1e-16))
    assert channel.evaluate_xs(np.array([0.9, 1.0, 1.2, 1.5]))[1:].tolist() == [0.0, 1e-16, 1e-16]
    # The arrays of the function are read-only. Thus a write cannot change the function after the checks.
    xs = channel.xs
    assert isinstance(xs, pynonthermal.collion._GridXs)
    assert not xs.arr_enev.flags.writeable
    assert not xs.xs_grid.flags.writeable
    sf.override_n_e(1e6)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-12)


def test_float32_grid_gives_the_term_to_the_first_column_above_the_potential() -> None:
    # In float32, the potential is equal to grid point j. In float64, it is below that grid point. The cross
    # section is zero in column j, so the term must go to column j + 1.
    grid32 = np.float32(1.0) + np.arange(1001, dtype=np.float32) * np.float32(0.019)
    j = int(np.argmin(np.abs(grid32 - 10.2)))
    ionpot_ev = float(grid32[j]) - 0.25 * (float(grid32[j]) - float(np.nextafter(grid32[j], np.float32(0.0))))
    assert np.float32(ionpot_ev) == grid32[j]
    assert float(grid32[j]) > ionpot_ev

    def xs(energies_ev: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.where(energies_ev > ionpot_ev, 1e-16, 0.0)

    channel = pynonthermal.IonisationChannel.from_xs(
        t.cast("npt.NDArray[np.float64]", grid32), 8, 1, ionpot_ev, xs, "float32"
    )
    assert channel.xs_grid[j] == 0.0
    # the cross section at the middle of the interval, and the term of the active part of one grid interval
    assert math.isclose(channel.xs_grid[j + 1], 2e-16, rel_tol=1e-3)


def test_n_e_has_the_ionisations_of_the_active_part() -> None:
    # On 101 points, the narrow cross section is all in the active part, from 10.2 eV to 11 eV. Each
    # ionisation puts both electrons below E_0 = 1 eV. Thus the integral of N(E) from zero to E_0 is two times
    # the ionisation rate. N(E) had y = 0 below 10.5 eV, the middle of the interval, and the ratio was 0.499.
    sf = _get_narrow_channel_solver(101)
    rate = sf.get_ionisation_ratecoeff(8, 1) * 1e8
    arr_en_ev = np.linspace(1e-6, 1.0, 201)
    integral = float(np.trapezoid([sf.calculate_N_e(en_ev) for en_ev in arr_en_ev], arr_en_ev))
    assert math.isclose(integral, 2.0 * rate, rel_tol=1e-2)


@pytest.mark.parametrize("grid_point_ev", [31.0, 100.0])
def test_potential_one_rounding_step_below_a_grid_point(grid_point_ev: float) -> None:
    # (engrid + ionpot_ev) / 2 rounded to the grid point, so the upper limit of the energy loss was two times
    # too large. The column of the grid point then had a probability of 2. The sum of the fractions was 0.994
    # below 31 eV and 0.873 below 100 eV. Both potentials are below the last grid interval, so the test does
    # not depend on the treatment of that interval.
    ionpot_ev = math.nextafter(grid_point_ev, 0.0)

    def xs(energies_ev: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.where(energies_ev > ionpot_ev, 1e-14, 0.0)

    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=101, npts=101)
    assert grid_point_ev in sf.engrid
    sf.add_ionisation_channel(8, 1, 1e8, ionpot_ev, xs)
    sf.override_n_e(1e6)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-12)


def test_direct_channel_at_emax_is_rejected() -> None:
    # A direct ionisation needs an electron above its potential, so a channel at emax_ev cannot ionise. A
    # potential in the interval below the last one has its term in the column of 100 eV. The potential is below
    # the last grid interval, so the test does not depend on the treatment of that interval.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=101, npts=101)
    with pytest.raises(ValueError, match=r"ionpot_ev \(101.0 eV\) is at the top of the energy grid"):
        sf.add_ionisation_channel(8, 1, 1e8, 101.0, np.where(sf.engrid_mid > 101.0, 1e-16, 0.0))
    assert not sf.ionpopdict

    def xs(energies_ev: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.where(energies_ev > 99.5, 1e-16, 0.0)

    sf.add_ionisation_channel(8, 1, 1e8, 99.5, xs)
    assert np.flatnonzero(sf._ionisation_channels[8, 1][0].xs_grid).tolist() == [99, 100]
    # an autoionisation channel keeps its value at the threshold, so it can be at emax_ev
    sf.add_ionisation_channel(8, 1, None, 101.0, np.full(101, 1e-18), channelkey="auto", autoionisation=True)
    sf.override_n_e(1e6)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-12)
