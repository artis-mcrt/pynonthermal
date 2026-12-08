"""Check an array cross section of a direct ionisation between its potential and the next middle energy."""

import math

import numpy as np
import numpy.typing as npt
import pytest

import pynonthermal


@pytest.mark.parametrize("ionpot_ev", [13.2, 13.5, 13.8, 14.0])
def test_array_cross_section_increases_linearly_from_zero_at_the_potential(ionpot_ev: float) -> None:
    # The middle energies of the grid are 1.5 eV, 2.5 eV, and so on. The potentials are below, on, and above the
    # middle energy 13.5 eV, and on the grid point 14 eV.
    grid = np.linspace(1.0, 101.0, 101)
    mid = grid + 0.5
    xs_vec = np.where(mid > ionpot_ev, 1e-16 * (1.0 - ionpot_ev / mid), 0.0)
    channel = pynonthermal.collion.IonisationChannel.from_xs_grid(grid, 8, 1, ionpot_ev, xs_vec, "k")

    first = int(np.flatnonzero(mid > ionpot_ev)[0])
    fractions = np.array([0.0, 0.25, 0.5, 1.0])
    # An earlier version interpolated from the zero at the middle energy below the potential. For the
    # potential 13.8 eV, it gave 0.475 times the first value at the fraction 0.25, and not 0.25 times.
    np.testing.assert_allclose(
        channel.xs(ionpot_ev + fractions * (mid[first] - ionpot_ev)), fractions * xs_vec[first], rtol=1e-12, atol=0.0
    )
    np.testing.assert_array_equal(channel.xs(np.array([ionpot_ev - 0.1, ionpot_ev])), 0.0)
    # above the first middle energy, the function interpolates between the values of the array
    np.testing.assert_allclose(
        channel.xs(np.array([mid[first] + 0.5, mid[first + 4], 80.2])),
        [0.5 * (xs_vec[first] + xs_vec[first + 1]), xs_vec[first + 4], 0.3 * xs_vec[78] + 0.7 * xs_vec[79]],
        rtol=1e-12,
    )


def test_array_cross_section_of_an_autoionisation_keeps_its_interpolation() -> None:
    # An autoionisation channel can have a cross section at its threshold. Its interpolation uses each middle
    # energy, and the function is zero below the threshold only.
    grid = np.linspace(1.0, 101.0, 101)
    mid = grid + 0.5
    channel = pynonthermal.collion.IonisationChannel.from_xs_grid(
        grid, 8, 1, 13.8, np.where(mid >= 13.8, 1e-16, 0.0), "k", autoionisation=True
    )
    np.testing.assert_allclose(channel.xs(np.array([13.7, 13.8, 14.0, 14.5, 20.2])), [0.0, 3e-17, 5e-17, 1e-16, 1e-16])


def test_array_cross_section_with_no_middle_energy_above_the_potential() -> None:
    # The potential is above the last middle energy below the top of the grid, which is 100.5 eV. The
    # interpolation then has only the node at the potential. The last value of the array is for the interval
    # above the top of the grid.
    grid = np.linspace(1.0, 101.0, 101)
    mid = grid + 0.5
    channel = pynonthermal.collion.IonisationChannel.from_xs_grid(
        grid, 8, 1, 100.7, np.where(mid > 100.7, 1e-16, 0.0), "k"
    )
    np.testing.assert_array_equal(
        channel.xs(np.array([100.6, 100.7, 100.9, 101.0, 101.5, 101.6])), [0, 0, 0, 0, 1e-16, 0]
    )


@pytest.mark.parametrize("ionpot_ev", [13.2, 13.5, 13.8])
def test_n_e_of_an_array_cross_section_agrees_with_the_function(ionpot_ev: float) -> None:
    # The potentials are below, on, and above the middle energy 13.5 eV of the grid interval from 13 eV to 14 eV.
    def xs(en_ev: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        u = np.maximum(en_ev / ionpot_ev, 1.0)
        return 1e-16 * np.log(u) / u

    solvers = []
    for as_array in (False, True):
        sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=301, npts=301)
        assert sf.engrid_mid[12] == 13.5
        sf.add_ionisation_channel(8, 1, 1e8, ionpot_ev, xs(sf.engrid_mid) if as_array else xs)
        sf.override_n_e(1e2)
        sf.solve(deposition_ev_per_s_per_cm3=1e3)
        solvers.append(sf)
    sf_function, sf_array = solvers

    # the two forms have the same cross section at each middle energy, so the solutions agree
    np.testing.assert_allclose(sf_array.yvec, sf_function.yvec, rtol=2e-2)
    assert math.isclose(sf_array.calculate_frac_heating(), sf_function.calculate_frac_heating(), abs_tol=1e-4)
    # N(E) of the array form is 0.5 % to 1.3 % below the function form, because a linear interpolation between
    # the potential and the next middle energy is below this cross section. With the potential 13.8 eV, an
    # earlier version gave 7.3, 1.8, 1.2, and 1.06 times the function form at the first four energies.
    for energy_ev in (1e-4, 1e-3, 1e-2, 0.1, 0.5):
        assert math.isclose(sf_array.calculate_N_e(energy_ev), sf_function.calculate_N_e(energy_ev), rel_tol=2e-2)


def test_n_e_of_iron_as_arrays_agrees_with_the_built_in_cross_sections() -> None:
    # The first potential of Fe I is 7.9 eV. On the default grid, it is in the grid interval from 4.007 eV to
    # 7.914 eV, above the middle energy 5.961 eV.
    sf_function = pynonthermal.SpencerFanoSolver()
    sf_function.add_ionisation(26, 1, 1e8)
    sf_array = pynonthermal.SpencerFanoSolver()
    channels = pynonthermal.collion.get_ion_ionisation_channels(sf_array.dfcollion, 26, 1, sf_array.engrid)
    assert sf_array.engrid_mid[1] < channels[0].ionpot_ev < sf_array.engrid[2]
    for channel in channels:
        sf_array.add_ionisation_channel(26, 1, 1e8, channel.ionpot_ev, np.array(channel.xs(sf_array.engrid_mid)))
    for sf in (sf_function, sf_array):
        sf.override_n_e(1e4)
        sf.solve(deposition_ev_per_s_per_cm3=1e3)

    np.testing.assert_allclose(sf_array.yvec, sf_function.yvec, rtol=5e-2)
    assert math.isclose(sf_array.calculate_frac_heating(), sf_function.calculate_frac_heating(), abs_tol=1e-3)
    # N(E) of the array form is 6.6 % below the built-in form. The first middle energy above the potential is
    # 9.87 eV, and a linear interpolation from the potential to that energy is below the cross section. An
    # earlier version gave 38, 4.9, and 1.22 times the built-in form at these energies.
    for energy_ev in (1e-4, 1e-3, 0.05):
        assert math.isclose(sf_array.calculate_N_e(energy_ev), sf_function.calculate_N_e(energy_ev), rel_tol=8e-2)
