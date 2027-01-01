"""Check that the source, the cross sections, and the integrals of the analysis all end at emax_ev."""

import math
import typing as t
from decimal import Decimal

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pytest

import pynonthermal


def test_cross_section_above_emax_gives_no_ionisation() -> None:
    # The middle of the interval of the last column is at 100.495 eV, above the emax_ev of 100 eV. With a source
    # in that column, a channel with a cross section only above 100 eV had an ionisation fraction of 0.24546.
    # The potential of 98 eV is below the start of the last interval below emax_ev (99.01 eV), so the solver accepts it.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=100, npts=101)
    # a function, so that the cross section is zero up to 100 eV also between the middles of the intervals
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
    # The last interval below emax_ev is from 100 eV to 101 eV. Its column has no cross section, and the column
    # above it has no electrons. Thus the channel cannot ionise. Without the check, its ionisation fraction is
    # zero with no error. On a grid of 1601 points, the fraction is 0.011 for a potential of 100.5 eV.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=101, npts=101)
    # A check of the top of the grid can also reject a potential at emax_ev. Thus, at emax_ev, the test accepts
    # each message that names the potential.
    match = (
        r"in the last interval below emax_ev \(100\.0 to 101\.0 eV\)"
        if ionpot_ev < 101.0
        else r"^ionpot_ev \(101\.0 eV\)"
    )
    with pytest.raises(ValueError, match=match):
        sf.add_ionisation_channel(
            8, 1, 1e8, ionpot_ev, lambda energies_ev: np.where(energies_ev > ionpot_ev, 1e-16, 0.0)
        )
    assert not sf._ionisation_channels

    # a potential below the start of the last interval below emax_ev ionises
    sf.add_ionisation_channel(8, 1, 1e8, 99.99, lambda energies_ev: np.where(energies_ev > 99.99, 1e-16, 0.0))
    # an autoionisation channel has no such check, because it uses the values at the middles, as an excitation.
    # Above the middle of the last interval below emax_ev (100.5 eV), only the last column has a cross section,
    # so the channel has no ionisation.
    sf.add_ionisation_channel(
        8, 2, 1e8, ionpot_ev, lambda energies_ev: np.where(energies_ev >= ionpot_ev, 1e-16, 0.0), autoionisation=True
    )
    sf.override_n_e(1e6)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)
    assert sf.get_frac_ionisation_ion(8, 1) > 0.0
    assert (sf.get_ionisation_ratecoeff(8, 2) > 0.0) == (ionpot_ev <= sf.engrid_mid[-2])
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-9)


def test_check_of_the_last_interval_keeps_the_error_of_an_invalid_potential() -> None:
    # The check of the last interval below emax_ev runs before the build of the channel. It must skip a value
    # that the build rejects, so that the build names the fault. With float() on each value, an array with
    # one invalid value gave a TypeError of float().
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=101, npts=101)
    bad_ionpots_ev: list[t.Any] = [np.array([-1.0]), np.array([0.0]), np.array([math.nan])]
    for ionpot_ev in bad_ionpots_ev:
        with pytest.raises(ValueError, match="ionpot_ev must be greater than zero and finite"):
            sf.add_ionisation_channel(8, 1, 1e8, ionpot_ev, np.zeros_like)
    assert not sf._ionisation_channels


def test_message_of_the_last_interval_gives_the_value_of_the_check() -> None:
    # float() rounds this value up to 100.0 eV, the start of the last interval below emax_ev. The check
    # compares the float, so the message must give the float. It gave the value of the caller, which is
    # below the interval of the message.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=101, npts=101)
    ionpot_ev: t.Any = Decimal("99.99999999999999999999")
    with pytest.raises(ValueError, match=r"^ionpot_ev \(100\.0 eV\) of a direct ionisation is in the last interval"):
        sf.add_ionisation_channel(8, 1, 1e8, ionpot_ev, np.zeros_like)


@pytest.mark.parametrize("emax_ev", [100.0, 1e5])
def test_message_of_the_last_interval_gives_the_start_of_that_interval(emax_ev: float) -> None:
    # A grid of 2 points has one interval below emax_ev, so the check rejects each direct ionisation. A larger
    # emax_ev does not help there. The message gives the start of the interval as a function of the grid.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=emax_ev, npts=2)
    match = r"below emax_ev - \(emax_ev - emin_ev\) / \(npts - 1\).*A larger emax_ev helps only for 3 or more points"
    with pytest.raises(ValueError, match=match):
        sf.add_ionisation_channel(8, 1, 1e8, 50.0, lambda energies_ev: np.where(energies_ev > 50.0, 1e-16, 0.0))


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


def test_n_e_near_emax_agrees_with_a_fine_grid() -> None:
    # The first integral of N(E) at 49.6 eV uses the solution from 63.2 eV to 100 eV, which includes the
    # source. With the source in the intervals below emax_ev, a grid of 101 points agrees with a grid of 801
    # points. With the source in the last column, the value was 1.3e-2 below that of 801 points.
    #
    # This test detects only the position of the source. The tests below check the rule of the last interval
    # below emax_ev.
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


@pytest.mark.parametrize("xs_low", [0.0, 1e-40])
def test_function_cross_section_only_above_the_last_middle_gives_no_n_e(xs_low: float) -> None:
    # The function has the value xs_low up to 99.8 eV, above the middle of the last interval below emax_ev
    # (99.505 eV). Thus only the last column has a cross section of 1e-16 cm^2, and the channel has almost no
    # ionisation. Its N(E) must agree with that rate.
    #
    # With yvec[-2] and the function cross section at emax_ev, the grid part of the second integral gave
    # 3.2e-3 of N(E). A zero of y where xs_grid[-2] is zero removed that term only for an xs_low of zero.
    def get_solver(with_channel: bool) -> pynonthermal.SpencerFanoSolver:
        sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=100, npts=101)
        sf.add_ionisation(8, 1, 1e6)
        if with_channel:
            sf.add_ionisation_channel(
                8,
                2,
                1e6,
                90.0,
                lambda energies_ev: np.where(energies_ev > 99.8, 1e-16, np.where(energies_ev > 90.0, xs_low, 0.0)),
            )
        sf.override_n_e(1e5)
        sf.solve(deposition_ev_per_s_per_cm3=1e5)
        return sf

    sf = get_solver(with_channel=True)
    sf_without = get_solver(with_channel=False)
    ratecoeff = sf.get_ionisation_ratecoeff(8, 2)
    assert (ratecoeff == 0.0) == (xs_low == 0.0)
    assert ratecoeff < 1e-25
    for energy_ev in (0.5, 1.0, 2.0, 3.0):
        n_e_without = sf_without.calculate_N_e(energy_ev)
        assert n_e_without > 0.0
        assert math.isclose(sf.calculate_N_e(energy_ev), n_e_without, rel_tol=1e-12)


@pytest.mark.parametrize(("ionpot_ev", "electrons_per_ionisation"), [(90.0, 1.0), (98.3, 2.0)])
def test_n_e_of_a_cross_section_peak_at_emax_agrees_with_the_rate(
    ionpot_ev: float, electrons_per_ionisation: float
) -> None:
    # The cross section is a narrow peak at 99.9 eV. At the middle of the last interval below emax_ev
    # (99.505 eV) it is 4.1e-20 cm^2, and at emax_ev it is 6.1e-17 cm^2. The matrix uses the value at the
    # middle for the full interval, so N(E) must use that value up to emax_ev.
    #
    # An ionisation from 90 eV gives a maximum of one electron below 1 eV, because the two electrons share
    # more than 9 eV. An ionisation from 98.3 eV gives a maximum of two. With the function cross section at
    # emax_ev in the grid part of the second integral, the count for 90 eV was 74 for each ionisation. With
    # the function above the middle in the first integral, the count for 98.3 eV was 664.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=100, npts=101)
    sf.add_ionisation_channel(
        8,
        1,
        1e6,
        ionpot_ev,
        lambda energies_ev: np.where(
            energies_ev > ionpot_ev, 1e-16 * np.exp(-0.5 * ((energies_ev - 99.9) / 0.1) ** 2), 0.0
        ),
    )
    sf.override_n_e(1e5)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)

    arr_energy_ev = np.linspace(1e-3, 1.0, 201)
    electrons = float(np.trapezoid([sf.calculate_N_e(float(energy_ev)) for energy_ev in arr_energy_ev], arr_energy_ev))
    ionisations = 1e6 * sf.get_ionisation_ratecoeff(8, 1)
    assert 0.0 < electrons < electrons_per_ionisation * ionisations


def test_calculate_n_e_gives_the_function_more_than_one_energy() -> None:
    # IonisationChannel.from_xs() tests the function with 3 or 4 energies and with the grid. A function that
    # fails for an array of one energy passes that test. Thus calculate_N_e() must not call the function with
    # one energy. It called the function with emax_ev alone in the grid part of the second integral.
    sizes: list[int] = []

    def get_xs(energies_ev: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        sizes.append(len(energies_ev))
        return np.where(energies_ev > 50.0, 1e-17, 0.0)

    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=100, npts=101)
    sf.add_ionisation_channel(8, 1, 1e6, 50.0, get_xs)
    sf.override_n_e(1e5)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)

    sizes.clear()
    for energy_ev in (0.1, 0.5, 1.0):
        assert sf.calculate_N_e(energy_ev) > 0.0
    assert min(sizes) > 1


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
    # The potential of 98 eV is near the emax_ev of 100 eV. At 0.5 eV the second integral of N(E) ends at
    # emax_ev, and at 1 eV the first integral ends there. The last column has no electrons, so its cross
    # section has no effect on N(E). On this grid, the function of the array gave the mean of the last two
    # values at emax_ev. With that value in the integrals, N(E) changed by a fraction of 1.3e-4.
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
    # last column gave a value that was up to 49 % too small.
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
    # same y and the same cross section there, which are yvec[-2] and xs_grid[-2]. With the function cross
    # section in the sub-grid and xs_grid[-2] in the grid part, the step was 5.7e-3 for a function. With the
    # mean of yvec[-2] and yvec[-1] at emax_ev, the step was 1.8e-2 for an array.
    #
    # N(E) also has a step of 2.4e-3 (2.6e-3 for an array) where 2E + I crosses engrid_mid[-5]. The trapezoids
    # of the sub-grid and of the grid part cause it. This test does not examine that step.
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
    # The step is 3.1e-4. It comes from the trapezoid of the secondary distribution over the top half interval.
    assert abs(n_e_below - n_e_above) < 1e-3 * n_e_above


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


@pytest.mark.parametrize("en_y_on_d_en", [False, True])
def test_plots_of_a_grid_of_two_points_show_the_point(en_y_on_d_en: bool) -> None:
    # A grid of 2 points has one interval below emax_ev, so each curve has one point. A line of one point
    # with no marker shows nothing.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=100, npts=2)
    sf.add_ionisation(8, 1, 1e6)
    sf.override_n_e(1e5)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)
    fig, (ax_spectrum, ax_channels) = plt.subplots(2)
    try:
        sf.plot_yspectrum(en_y_on_d_en=en_y_on_d_en, axis=ax_spectrum)
        sf.plot_channels(axis=ax_channels)
        heating_line = next(line for line in ax_channels.get_lines() if line.get_label() == "Heating")
        for line in (ax_spectrum.get_lines()[0], heating_line):
            assert len(line.get_xdata()) == 1
            assert line.get_marker() == "o"
    finally:
        plt.close(fig)
