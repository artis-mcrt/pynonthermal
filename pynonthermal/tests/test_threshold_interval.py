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
        # the term of the active part adds 19 % (function) or 17 % (array) to the value at the middle of the interval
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
    # with no term of the active part, the rate and the integral are zero, and they are then equal
    assert rate > 0.0
    arr_en_ev = np.linspace(1e-6, 1.0, 201)
    integral = float(np.trapezoid([sf.calculate_N_e(en_ev) for en_ev in arr_en_ev], arr_en_ev))
    assert math.isclose(integral, 2.0 * rate, rel_tol=1e-2)


def test_n_e_with_no_cross_section_at_the_middle_of_the_first_column() -> None:
    # On 77 points, the first grid point above the potential is at 10.2105 eV, and the middle of its interval
    # is at 10.87 eV, above the narrow cross section. Thus the first column holds only the term of the active
    # part, and the matrix has only the ionisations of the active part. Both electrons of these ionisations
    # are below 0.0105 eV. The weight of y had the term of the active part, so N(E) also read the function
    # from 10.2105 eV to 10.8 eV with y of the first column. The integral of N(E) was then 2195 times the
    # ionisation rate.
    sf = _get_narrow_channel_solver(77)
    channel = sf._ionisation_channels[8, 1][0]
    assert np.flatnonzero(channel.xs_grid).tolist() == [7]
    assert channel.xs_grid[7] == channel.xs_active_part > 0.0
    assert _xs_narrow(sf.engrid_mid[7:8])[0] == 0.0
    rate = sf.get_ionisation_ratecoeff(8, 1) * 1e8
    assert rate > 0.0
    arr_en_ev = np.linspace(0.0, 0.02, 801)
    integral = float(np.trapezoid([sf.calculate_N_e(en_ev) for en_ev in arr_en_ev], arr_en_ev))
    assert math.isclose(integral, 2.0 * rate, rel_tol=1e-2)
    assert [sf.calculate_N_e(en_ev) for en_ev in (0.02, 0.1, 0.5, 1.0)] == [0.0, 0.0, 0.0, 0.0]


@pytest.mark.parametrize("grid_point_ev", [31.0, 100.0])
def test_potential_one_rounding_step_below_a_grid_point(grid_point_ev: float) -> None:
    # (engrid + ionpot_ev) / 2 rounded to the grid point, so the upper limit of the energy loss was two times
    # too large. The column of the grid point then had a probability of 2. The sum of the fractions was 0.994
    # below 31 eV and 0.873 below 100 eV. Both potentials are below the last grid interval, so the test does
    # not depend on the treatment of that interval.
    ionpot_ev = math.nextafter(grid_point_ev, 0.0)
    calls_at_potential = []

    def xs(energies_ev: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        calls_at_potential.append(bool((energies_ev == ionpot_ev).any()))
        return np.where(energies_ev > ionpot_ev, 1e-14, 0.0)

    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=101, npts=101)
    assert grid_point_ev in sf.engrid
    sf.add_ionisation_channel(8, 1, 1e8, ionpot_ev, xs)
    # The active part has a width of one rounding step, so its energies round to the potential or to the grid
    # point. A function can be singular at its potential, so the solver does not call it there. With such a
    # call, 8 of the 16 energies were equal to the potential.
    assert calls_at_potential
    assert not any(calls_at_potential)
    sf.override_n_e(1e6)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-12)


def test_active_part_in_the_last_interval_below_emax() -> None:
    # A potential of 99.5 eV is between the grid points of 99 eV and 100 eV, and its term is in the column of
    # 100 eV. That column is the last column with electrons. The solver rejects a direct ionisation with its
    # potential from 100 eV to emax_ev (see test_upper_energy_limit.py).
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=101, npts=101)

    def xs(energies_ev: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.where(energies_ev > 99.5, 1e-16, 0.0)

    sf.add_ionisation_channel(8, 1, 1e8, 99.5, xs)
    assert np.flatnonzero(sf._ionisation_channels[8, 1][0].xs_grid).tolist() == [99, 100]
    # an autoionisation channel keeps its value at the threshold, so it can be at emax_ev
    sf.add_ionisation_channel(8, 1, None, 101.0, np.full(101, 1e-18), channelkey="auto", autoionisation=True)
    sf.override_n_e(1e6)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-12)


@pytest.mark.parametrize("ionpot_ev", [100.1, 100.5])
def test_n_e_does_not_count_the_active_part_two_times_below_emax(ionpot_ev: float) -> None:
    # The grid has points at 100, 101, and 102 eV. The first column of the channel is that of 101 eV, which is
    # also the last column with electrons. Its xs_grid has the term of the active part. Above 101.5 eV, the
    # middle of that interval, N(E) reads the cross section of the grid. With xs_grid there, N(E) had a part
    # of the active part two times, and the ratios below were 1.237 and 1.167. A primary has 1.9 eV or less
    # above the potential, so each ionisation puts both electrons below E_0 = 2 eV.
    def xs(energies_ev: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.where(energies_ev > ionpot_ev, 1e-16, 0.0)

    sf = pynonthermal.SpencerFanoSolver(emin_ev=2, emax_ev=102, npts=101)
    sf.add_ionisation_channel(8, 1, 1e8, ionpot_ev, xs)
    sf.override_n_e(1e6)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)
    assert np.flatnonzero(sf._ionisation_channels[8, 1][0].xs_grid).tolist() == [99, 100]
    rate = sf.get_ionisation_ratecoeff(8, 1) * 1e8
    assert rate > 0.0
    # N(E) increases as ln(1/E) at a small energy, so the energies below 0.01 eV have a constant ratio
    arr_en_ev = np.concatenate((np.geomspace(1e-6, 1e-2, 200), np.linspace(1e-2, 2.0, 400)[1:]))
    integral = float(np.trapezoid([sf.calculate_N_e(en_ev) for en_ev in arr_en_ev], arr_en_ev))
    assert math.isclose(integral, 2.0 * rate, rel_tol=1e-2)


@pytest.mark.parametrize("ionpot_ev", [35.4, 38.9])
def test_n_e_at_a_small_energy_with_a_step_at_the_potential(ionpot_ev: float) -> None:
    # Just above a step of the height sigma at the potential I, the integrand of the second integral of N(E)
    # is 2 y sigma / (E' - I) from the lower limit 2E + I. Thus N(E) increases by 2 n y sigma ln(10) when E
    # decreases by a factor of 10. With nodes of equal spacing, the first panel of that integral gave an N(E)
    # proportional to 1 / E, and these increases were more than 300 and 3000 times too large. The potential
    # of 35.4 eV is below the middle of its grid interval, and 38.9 eV is above it. Before the y of the active
    # part, N(E) had y = 0 below that middle, so the error was only at 38.9 eV. The energies of the test are
    # above the lowest energy of the ionisation integrals (see N_E_ZERO_ENERGY_EMIN_FRACTION).
    def xs(energies_ev: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.where(energies_ev > ionpot_ev, 1e-16, 0.0)

    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=3000, npts=300)
    sf.add_ionisation_channel(8, 2, 1e8, ionpot_ev, xs)
    sf.override_n_e(1e6)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)
    first_column = int(np.flatnonzero(sf.engrid > ionpot_ev)[0])
    assert (ionpot_ev < sf.engrid_mid[first_column - 1]) == (ionpot_ev == 35.4)
    expected = 2.0 * 1e8 * float(sf.yvec[first_column]) * 1e-16 * math.log(10.0)
    n_e = [sf.calculate_N_e(energy_ev) for energy_ev in (1e-5, 1e-4, 1e-3)]
    # the trapezoid rule on the nodes with a constant ratio is 0.13 % too large (see SUBGRID_NODE_RATIO)
    assert math.isclose(n_e[0] - n_e[1], expected, rel_tol=5e-3)
    assert math.isclose(n_e[1] - n_e[2], expected, rel_tol=5e-3)


def test_n_e_has_no_ionisation_that_the_matrix_does_not_have() -> None:
    # The cross section is not zero only from 10.23 eV to 10.27 eV. The 16 energies of the active part have a
    # spacing of 0.05 eV, and two of them are at 10.225 eV and 10.275 eV. Thus the first column has no cross
    # section, and the rate is zero. N(E) reads the cross section at more energies. With y of the first
    # column in the active part, the integral of N(E) from zero to 1 eV was 24.5 /cm3/s.
    def xs(energies_ev: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.where((energies_ev > 10.23) & (energies_ev < 10.27), 1e-15, 0.0)

    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=101, npts=101)
    sf.add_ionisation_channel(8, 1, 1e8, 10.2, xs)
    sf.override_n_e(1e6)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)
    assert not sf._ionisation_channels[8, 1][0].xs_grid.any()
    assert sf._ionisation_channels[8, 1][0].xs_active_part == 0.0
    assert sf.get_ionisation_ratecoeff(8, 1) == 0.0
    # the energy of 0.02 eV has nodes of the first integral in the range of the cross section
    assert xs(np.linspace(10.22, 10.24, 65)).any()
    assert [sf.calculate_N_e(energy_ev) for energy_ev in (0.005, 0.02, 0.5)] == [0.0, 0.0, 0.0]


def test_constants_of_the_active_part_have_a_lower_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    def xs(energies_ev: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.where(energies_ev > 10.2, 1e-16, 0.0)

    # with no energy in the active part, the mean of the cross section was nan, and the matrix held nan
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=101, npts=101)
    monkeypatch.setattr(pynonthermal.collion, "NPTS_THRESHOLD_INTERVAL", 0)
    with pytest.raises(ValueError, match="NPTS_THRESHOLD_INTERVAL must be at least 1 but is 0"):
        sf.add_ionisation_channel(8, 1, 1e8, 10.2, xs)
    assert not sf.ionpopdict
    monkeypatch.undo()

    # With one grid interval on the sub-grid, the part of the second integral on the grid starts in the first
    # column. It then reads the term of the active part as a cross section at engrid_mid. For the narrow
    # cross section, N(0.1 eV) was 11 % too large.
    sf = _get_narrow_channel_solver(101)
    monkeypatch.setattr(pynonthermal.spencerfano, "NCELLS_SECOND_INTEGRAL_SUBGRID", 1)
    with pytest.raises(ValueError, match="NCELLS_SECOND_INTEGRAL_SUBGRID must be at least 2 but is 1"):
        sf.calculate_N_e(0.1)
