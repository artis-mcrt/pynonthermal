"""Check that the source, the cross sections, and the integrals of the analysis all end at emax_ev."""

import math

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pytest

import pynonthermal


def test_cross_section_above_emax_gives_no_ionisation() -> None:
    # The middle of the last column is at 100.495 eV, above the emax_ev of 100 eV. With a source in that
    # column, a channel with a cross section only above 100 eV had an ionisation fraction of 0.24546.
    # The potential of 98 eV is below the start of the last interval (99.01 eV), so the solver accepts it.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=100, npts=101)
    # a function, so that the cross section is zero up to 100 eV also between the middles of the grid intervals
    sf.add_ionisation_channel(
        8, 1, 1e10, 98.0, lambda energies_ev: np.where(energies_ev > 100.0, 1e-16, 0.0), channelkey="above"
    )
    sf.override_n_e(1e5)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)

    channel = sf._ionisation_channels[8, 1][0]
    assert channel.xs_grid[-1] == 1e-16
    assert not channel.xs_grid[:-1].any()
    assert sf.get_ionisation_ratecoeff(8, 1) == 0.0
    assert sf.get_frac_ionisation_ion(8, 1) == 0.0
    assert math.isclose(sf.get_frac_heating(), 1.0, rel_tol=1e-12)
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-12)


@pytest.mark.parametrize("ionpot_ev", [100.0, 100.5, 100.99, 101.0])
def test_direct_ionisation_in_the_last_interval_is_rejected(ionpot_ev: float) -> None:
    # The last interval is from 100 eV to 101 eV. Its column has no cross section, and the column above it
    # has no electrons. Thus the channel cannot ionise. Without the check, its ionisation fraction is zero
    # with no error. On a grid of 1601 points, the fraction is 0.011 for a potential of 100.5 eV.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=101, npts=101)
    # A check of the top of the grid can also reject a potential at emax_ev. Thus, at emax_ev, the test accepts
    # each message that names the potential.
    match = (
        r"in the last interval of the energy grid \(100\.0 to 101\.0 eV\)"
        if ionpot_ev < 101.0
        else r"^ionpot_ev \(101\.0 eV\)"
    )
    with pytest.raises(ValueError, match=match):
        sf.add_ionisation_channel(
            8, 1, 1e8, ionpot_ev, lambda energies_ev: np.where(energies_ev > ionpot_ev, 1e-16, 0.0)
        )
    assert not sf._ionisation_channels

    # a potential below the start of the last interval ionises
    sf.add_ionisation_channel(8, 1, 1e8, 99.99, lambda energies_ev: np.where(energies_ev > 99.99, 1e-16, 0.0))
    # an autoionisation channel has no such check, because it uses the values at the middles, as an excitation.
    # Above the middle of the last interval (100.5 eV), only the last column has a cross section, so the
    # channel has no ionisation.
    sf.add_ionisation_channel(
        8, 2, 1e8, ionpot_ev, lambda energies_ev: np.where(energies_ev >= ionpot_ev, 1e-16, 0.0), autoionisation=True
    )
    sf.override_n_e(1e6)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)
    assert sf.get_frac_ionisation_ion(8, 1) > 0.0
    assert (sf.get_ionisation_ratecoeff(8, 2) > 0.0) == (ionpot_ev <= sf.engrid_mid[-2])
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-9)


@pytest.mark.parametrize("npts", [2, 3, 101, 200])
def test_source_ends_at_emax(npts: int) -> None:
    # The source is in the intervals below emax_ev, so the solution is zero in the column that starts at
    # emax_ev. E_init_ev uses the upper limit of each interval of the source. Thus E_init_ev is equal to
    # emax_ev for a source in one interval (2 and 3 points), and less than emax_ev for more intervals.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=100, npts=npts)
    sf.add_ionisation(8, 1, 1e6)
    sf.override_n_e(1e5)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)

    n_source = math.ceil(npts / 30.0)
    assert math.isclose(sf.E_init_ev, 100.0 - 0.5 * (n_source - 1) * sf.deltaen, rel_tol=1e-12)
    assert sf.rhsvec[-1] == 0.0
    assert math.isclose(sf.rhsvec[0], 1.0, rel_tol=1e-12)
    assert sf.yvec[-1] == 0.0
    # each interval of the source has electrons
    assert (sf.yvec[-1 - n_source : -1] > 0.0).all()
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-9)


def test_n_e_uses_the_last_interval_below_emax() -> None:
    # The first integral of N(E) at 49.6 eV uses the solution from 63.2 eV to 100 eV. That range includes the
    # top half of the last interval below emax_ev. The values of that interval apply up to emax_ev. Thus a grid
    # of 101 points agrees with a grid of 801 points. With the source in the last column, the value was 1.3e-2
    # below that of 801 points.
    def get_n_e(npts: int) -> float:
        sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=100, npts=npts)
        sf.add_ionisation(8, 1, 1e6)
        sf.override_n_e(1e5)
        sf.solve(deposition_ev_per_s_per_cm3=1e5)
        return sf.calculate_N_e(49.6)

    assert get_n_e(101) == pytest.approx(get_n_e(801), rel=5e-3)


def test_array_cross_section_above_emax_gives_no_n_e() -> None:
    # An array that is zero in each interval below emax_ev and not zero in the last column. The cross section
    # between the middles of the intervals must not use the value of the last column. With an interpolation
    # to that value, the cross section was above zero from 99.5 eV to 100 eV.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=100, npts=100)
    sf.add_ionisation(8, 1, 1e6)
    xs_vec = np.zeros(100)
    xs_vec[-1] = 1e-16
    sf.add_ionisation_channel(8, 2, 1e6, 95.0, xs_vec, channelkey="above")
    sf.solve(deposition_ev_per_s_per_cm3=1e5)

    channel = sf._ionisation_channels[8, 2][0]
    assert not channel.evaluate_xs(np.linspace(95.0, 100.0, 51)).any()
    assert sf.get_ionisation_ratecoeff(8, 2) == 0.0

    sf_without = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=100, npts=100)
    sf_without.add_ionisation(8, 1, 1e6)
    sf_without.override_n_e(sf.get_n_e())
    sf_without.solve(deposition_ev_per_s_per_cm3=1e5)
    for energy_ev in (0.5, 1.0, 2.0):
        assert sf.calculate_N_e(energy_ev) == sf_without.calculate_N_e(energy_ev) > 0.0


def test_function_cross_section_only_above_the_last_middle_gives_no_n_e() -> None:
    # The function is zero up to 99.8 eV, above the middle of the last interval below emax_ev (99.505 eV). Thus
    # only the last column has a cross section, and the channel has no ionisation. Its N(E) must also be zero.
    # With yvec[-2] at emax_ev and the cross section of the function there, the grid part of the second
    # integral gave a fraction of 3.2e-3 of N(E).
    def get_solver(with_channel: bool) -> pynonthermal.SpencerFanoSolver:
        sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=100, npts=101)
        sf.add_ionisation(8, 1, 1e6)
        if with_channel:
            sf.add_ionisation_channel(8, 2, 1e6, 90.0, lambda energies_ev: np.where(energies_ev > 99.8, 1e-16, 0.0))
        sf.override_n_e(1e5)
        sf.solve(deposition_ev_per_s_per_cm3=1e5)
        return sf

    sf = get_solver(with_channel=True)
    sf_without = get_solver(with_channel=False)
    assert sf.get_ionisation_ratecoeff(8, 2) == 0.0
    for energy_ev in (0.5, 1.0, 2.0, 3.0):
        assert sf.calculate_N_e(energy_ev) == sf_without.calculate_N_e(energy_ev) > 0.0


@pytest.mark.parametrize(("emax_ev", "npts"), [(100, 183), (3000, 43), (1000, 122), (100, 101)])
def test_array_cross_section_at_emax_is_that_of_the_last_interval_below_emax(emax_ev: float, npts: int) -> None:
    # On the first three grids, a top of the grid from the last two middle energies is one rounding step
    # below emax_ev. The function of the array then gave the mean of the last two values at emax_ev.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=emax_ev, npts=npts)
    xs_vec = np.where(sf.engrid_mid > 0.5 * emax_ev, 1e-17, 0.0)
    xs_vec[-1] = 1e-16
    sf.add_ionisation_channel(8, 2, 1e6, 0.5 * emax_ev, xs_vec, channelkey="array")

    channel = sf._ionisation_channels[8, 2][0]
    arr_xs = channel.evaluate_xs(np.array([sf.engrid_mid[-2], sf.engrid[-1], sf.engrid_mid[-1]]))
    assert arr_xs.tolist() == [1e-17, 1e-17, 1e-16]


def test_last_column_of_array_cross_section_does_not_change_n_e() -> None:
    # The threshold of 98 eV is near the emax_ev of 100 eV. Thus the integrals of N(E) at 0.5 eV and at 1 eV
    # end at emax_ev, where calculate_N_e() evaluates the cross section. The last column has no electrons, so
    # its cross section has no effect on N(E). On this grid, the function of the array gave the mean of the
    # last two values at emax_ev. N(E) then changed by a fraction of 1.3e-4.
    def get_solver(xs_last_column: float) -> pynonthermal.SpencerFanoSolver:
        sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=100, npts=183)
        sf.add_ionisation(8, 1, 1e6)
        xs_vec = np.where(sf.engrid_mid > 98.0, 1e-17, 0.0)
        xs_vec[-1] = xs_last_column
        sf.add_ionisation_channel(8, 2, 1e6, 98.0, xs_vec, channelkey="array")
        sf.override_n_e(1e5)
        sf.solve(deposition_ev_per_s_per_cm3=1e5)
        return sf

    sf = get_solver(1e-16)
    sf_same_value = get_solver(1e-17)
    for energy_ev in (0.5, 1.0):
        assert sf.calculate_N_e(energy_ev) == sf_same_value.calculate_N_e(energy_ev) > 0.0


def test_excitation_term_of_n_e_uses_the_last_interval_below_emax() -> None:
    # E + epsilon_trans_ev is from 99.51 eV to 99.99 eV, between the middle of the last interval below emax_ev
    # (99.505 eV) and emax_ev. The values of that interval apply there. An interpolation towards the zero of the
    # last column gave a value that was up to 20 % too small.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=100, npts=101)
    sf.add_excitation(8, 1, 1e6, lambda energies_ev: np.where(energies_ev >= 99.4, 1e-16, 0.0), 99.4, "top")
    sf.override_n_e(1e5)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)

    trans = sf.excitationlists[8, 1]["top"]
    expected = trans.levelnumberdensity * float(sf.yvec[-2] * trans.xs_vec[-2])
    assert expected > 0.0
    for energy_ev in (0.11, 0.3, 0.59):
        assert math.isclose(sf.calculate_N_e(energy_ev), expected, rel_tol=1e-12)


@pytest.mark.parametrize("as_array", [False, True])
def test_n_e_has_no_step_where_the_sub_grid_reaches_emax(as_array: bool) -> None:
    # At this energy, 2E + I is at engrid_mid[-4]. Above it, the sub-grid of the second integral covers the top
    # half of the last interval below emax_ev. Below it, the grid part covers that half. Both parts must use the
    # same y and the same cross section there. With xs_grid[-2] at emax_ev in the grid part, the step was
    # 5.7e-3 for a function. With the mean of yvec[-2] and yvec[-1] at emax_ev, the step was 1.8e-2 for an array.
    def get_xs(energies_ev: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        u = np.maximum(energies_ev / 96.5, 1.0)
        return 3e-17 * np.log(u) / u

    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=100, npts=101)
    sf.add_ionisation_channel(8, 1, 1e6, 96.5, get_xs(np.asarray(sf.engrid_mid)) if as_array else get_xs)
    sf.override_n_e(1e5)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)

    energy_step_ev = 0.5 * (float(sf.engrid_mid[-4]) - 96.5)
    n_e_below = sf.calculate_N_e(energy_step_ev - 1e-6)
    n_e_above = sf.calculate_N_e(energy_step_ev + 1e-6)
    # the array has a step of 3.1e-4 from the trapezoid of the secondary distribution over the top half interval
    assert abs(n_e_below - n_e_above) < (1e-3 if as_array else 1e-5) * n_e_above


def test_channel_plot_ends_below_emax() -> None:
    # the last column has no electrons, so a curve with that column fell to zero above the last interval
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=100, npts=100)
    sf.add_ionisation(8, 1, 1e6)
    sf.override_n_e(1e5)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)
    fig, ax = plt.subplots()
    try:
        sf.plot_channels(axis=ax)
        for line in ax.get_lines():
            assert np.asarray(line.get_xdata(), dtype=np.float64).max() == sf.engrid_mid[-2] < sf.engrid[-1]
        # the source is in the last intervals below emax_ev, so the heating curve is above zero at its end
        heating_line = next(line for line in ax.get_lines() if line.get_label() == "Heating")
        assert np.asarray(heating_line.get_ydata(), dtype=np.float64)[-1] > 0.0
    finally:
        plt.close(fig)
