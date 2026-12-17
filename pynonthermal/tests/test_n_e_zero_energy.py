"""Check N(E) at zero energy against its limit from positive energies."""

import math

import numpy as np

import pynonthermal


def test_n_e_at_zero_energy_is_the_limit_from_positive_energies() -> None:
    # The limit of N(E) from positive energies is 1.5998658. An earlier version of the method gave exactly
    # zero at E = 0.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=300, npts=300)
    sf.add_ionisation(8, 1, 1e6)
    sf.override_n_e(1e5)
    sf.solve(deposition_ev_per_s_per_cm3=1e3)

    n_e_zero = sf.calculate_N_e(0.0)
    # the tolerance allows a small change of the solver code
    assert math.isclose(n_e_zero, 1.5999, rel_tol=2e-3)
    # Near zero, N(E) is almost a linear function of E, so a linear extrapolation from 1e-4 eV and 2e-4 eV
    # gives the limit. The first check fails if the lowest energy of the ionisation integrals is 1e-4 eV or
    # more, because N(1e-4) is then equal to N(0).
    n_e_1 = sf.calculate_N_e(1e-4)
    n_e_2 = sf.calculate_N_e(2e-4)
    assert not math.isclose(n_e_1, n_e_zero, rel_tol=5e-8)
    assert math.isclose(n_e_zero, 2 * n_e_1 - n_e_2, rel_tol=1e-7)
    # Without the lowest energy, the sum 2E + I loses digits of E. The error of N(E) is then about 7e-8 at
    # 1e-12 eV, 1e-5 at 1e-14 eV, and 1e-4 at 1e-15 eV and below.
    for energy_ev in (1e-300, 1e-15, 1e-12):
        assert sf.calculate_N_e(energy_ev) == n_e_zero


def test_n_e_at_zero_energy_with_an_excitation_and_an_autoionisation() -> None:
    # At zero energy, the term of an excitation or of an autoionisation channel is the product of the
    # population, y, and the cross section at the energy loss.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=300, npts=300)
    # A direct ionisation channel comes before the autoionisation channel and before the excitation of the
    # next ion. It has no cross section, so it adds no term, but the method calculates its lowest energy.
    sf.add_ionisation_channel(8, 1, 1e6, 13.6, np.zeros_like(sf.engrid_mid))
    sf.add_ionisation_channel(8, 1, 1e6, 20.5, np.where(sf.engrid_mid >= 20.5, 1e-17, 0.0), autoionisation=True)
    sf.add_excitation(8, 2, 1e6, np.where(sf.engrid_mid >= 9.5, 1e-16, 0.0), 9.5)
    sf.override_n_e(1e5)
    sf.solve(deposition_ev_per_s_per_cm3=1e3)

    n_e_zero = sf.calculate_N_e(0.0)
    assert n_e_zero > 0.0
    assert math.isclose(sf.calculate_N_e(1e-9), n_e_zero, rel_tol=1e-7)
    assert math.isclose(sf.calculate_N_e(1e-3), n_e_zero, rel_tol=1e-2)
    # These two terms have no singular point, so they use the energy of the call. They do not use the lowest
    # energy of the ionisation integrals, which is 1e-6 eV here. With that energy, N(0) differs by 8e-8 for
    # the excitation and by 7e-9 for the autoionisation channel. The energy losses 9.5 eV and 20.5 eV are
    # the middle energies of the grid intervals 8 and 19, so the interpolation gives the products there.
    assert sf.engrid_mid[8] == 9.5
    assert sf.engrid_mid[19] == 20.5
    assert math.isclose(n_e_zero, 1e6 * (sf.yvec[8] * 1e-16 + sf.yvec[19] * 1e-17), rel_tol=1e-12)


def test_n_e_at_zero_energy_with_a_small_emin_and_a_large_potential() -> None:
    # The ionisation potential of O VIII is 871 eV. If the lowest energy is 1e-6 emin_ev only (1e-13 eV), the
    # sum 2E + I keeps only one digit of 2E, and N(0) has an error of 5e-4.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1e-7, emax_ev=2000, npts=2000)
    # A trace of H I comes before O VIII. Its lowest energy is 1e-11 times 13.6 eV. If O VIII also uses that
    # energy, N(0) differs from N(1e-7) by 7.5e-7.
    sf.add_ionisation(1, 1, 1e-6)
    sf.add_ionisation(8, 8, 1e6)
    sf.override_n_e(1e-3)
    sf.solve(deposition_ev_per_s_per_cm3=1e3)

    n_e_zero = sf.calculate_N_e(0.0)
    # The lowest energy of O VIII is 1e-11 times its ionisation potential, which is 8.71e-9 eV. The first check
    # fails if the lowest energy is 1e-7 eV or more, because N(1e-7) is then equal to N(0).
    assert sf.calculate_N_e(1e-7) != n_e_zero
    assert math.isclose(n_e_zero, sf.calculate_N_e(1e-7), rel_tol=1e-7)
    assert math.isclose(n_e_zero, sf.calculate_N_e(1e-5), rel_tol=1e-5)


def test_n_e_below_emin_with_a_very_small_potential() -> None:
    # The lowest energy of a channel comes from its own ionisation potential I, and not from emax_ev. With
    # 1e-11 emax_ev in place of 1e-11 I, the lowest energy is 1e-8 eV here, which is above emin_ev. N(E) is
    # then equal to N(1e-8 eV) at each energy up to emin_ev, and N(0) is 70 times too small.
    ionpot_ev = 2e-9
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1e-9, emax_ev=1000, npts=1000)
    # the cross section increases linearly from zero at I
    sf.add_ionisation_channel(
        1, 1, 1e6, ionpot_ev, lambda en_ev: 1e-16 * (1.0 - ionpot_ev / np.maximum(en_ev, ionpot_ev))
    )
    sf.override_n_e(1e-10)
    sf.solve(deposition_ev_per_s_per_cm3=1e3)

    # The secondary-electron distribution gives the integral from 2E + I the factor 1 / (1 + (E / J)^2). The
    # other integral and the change of the lower limit are very small, so N(E) / N(0) is equal to this
    # factor. The relative difference is 5e-11.
    J = pynonthermal.collion.get_J(1, 1, ionpot_ev)
    n_e_zero = sf.calculate_N_e(0.0)
    for energy_ev in (1e-10, 5e-10, 1e-9):
        assert math.isclose(sf.calculate_N_e(energy_ev) / n_e_zero, 1 / (1 + (energy_ev / J) ** 2), rel_tol=1e-6)


def test_n_e_at_zero_energy_with_a_square_root_at_the_potential() -> None:
    # A cross section that increases as the square root of E' - I gives a finite limit of N(E) at zero
    # energy. The integrand of the integral from 2E + I is then in proportion to 1 / sqrt(2E) at its lower
    # limit. A fine quadrature gives a limit of 1.0024 times N(0.01 eV). The nodes with a constant ratio of
    # E' - I give this limit (see SUBGRID_NODE_RATIO). With nodes of equal spacing, the trapezoidal rule gave
    # too much in the first interval, and a smaller lowest energy made this error larger. N(0) was then 1.19
    # times N(0.01 eV) with the lowest energy 1e-6 emin_ev, and 18 times with 1e-11 I only.
    ionpot_ev = 13.6
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=300, npts=300)
    sf.add_ionisation_channel(
        8, 1, 1e6, ionpot_ev, lambda en_ev: 1e-16 * np.sqrt(1.0 - ionpot_ev / np.maximum(en_ev, ionpot_ev))
    )
    sf.override_n_e(1e5)
    sf.solve(deposition_ev_per_s_per_cm3=1e3)

    assert math.isclose(sf.calculate_N_e(0.0) / sf.calculate_N_e(0.01), 1.0024, rel_tol=1e-3)
