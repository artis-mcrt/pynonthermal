"""Check the ionisation balance at the limit of the loss function and after a large decrease of a population."""

import math
from unittest import mock

import numpy as np
import pytest

import pynonthermal
import pynonthermal.spencerfano


def _get_dense_hydrogen() -> pynonthermal.SpencerFanoSolver:
    sf = pynonthermal.SpencerFanoSolver(emin_ev=0.1, emax_ev=1000, npts=128)
    sf.add_element(Z=1, n_elem=6.721055158836534e17, recomb_ratecoeffs={2: 1e-12})
    return sf


def test_balance_reduces_a_trial_step_above_the_limit() -> None:
    # The loss function at 0.1 eV is valid below 6.721e16 cm^-3. The solution is at 6.049e16 cm^-3. The
    # first trial step from the provisional populations gave 7.43e16 cm^-3, and solve() raised an error.
    deposition = 1.4919643291051824e23
    sf = _get_dense_hydrogen()
    sf.solve(deposition_ev_per_s_per_cm3=deposition, balance_tol=1e-8)

    # a solve at a lower deposition rate first gives a start that needs no reduced step
    sf_two_solves = _get_dense_hydrogen()
    sf_two_solves.solve(deposition_ev_per_s_per_cm3=1.1243756814216838e23, balance_tol=1e-8)
    sf_two_solves.solve(deposition_ev_per_s_per_cm3=deposition, balance_tol=1e-8)

    # the tolerance allows a small change of the source of the solver
    assert sf.get_n_e() == pytest.approx(6.049e16, rel=1e-3)
    assert math.isclose(sf.get_n_e(), sf_two_solves.get_n_e(), rel_tol=1e-7)
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-12)
    # the populations of the solution give the ionisation rate that is equal to the recombination rate
    n_e = sf.get_n_e()
    assert math.isclose(
        sf.ionpopdict[1, 1] * sf.get_ionisation_ratecoeff(1, 1), sf.ionpopdict[1, 2] * n_e * 1e-12, rel_tol=1e-7
    )


@pytest.mark.parametrize("deposition", [1.94e23, 1.95e23, 1e26])
def test_balance_stops_the_reduced_steps_at_the_limit(deposition: float) -> None:
    # At these deposition rates the solution is above the limit. The reduced steps stop after about 40 steps (see
    # BALANCE_N_E_LIMIT_RTOL), and solve() raises a ValueError.
    sf = _get_dense_hydrogen()
    with pytest.raises(
        ValueError,
        match=(
            r"did not converge in \d+ iterations: the last trial step gave a free electron density at or above"
            r" 6\.7211e\+16 cm\^-3\."
        ),
    ) as excinfo:
        sf.solve(deposition_ev_per_s_per_cm3=deposition)
    # the balance cannot tell a solution above the limit from a solution very near the limit and below it
    assert "The solution can be at the limit or above it, or it can be very near the limit and below it." in str(
        excinfo.value
    )
    assert 35 < sf.balance_iterations < 50
    # the solver has no solution, and a solve at a lower deposition rate then gives one
    sf.solve(deposition_ev_per_s_per_cm3=1.1243756814216838e23, balance_tol=1e-8)
    assert sf.get_n_e() == pytest.approx(5.377e16, rel=1e-3)


def test_balance_near_the_critical_deposition_rate(capsys: pytest.CaptureFixture[str]) -> None:
    # A bisection finds the largest deposition rate that has a solution. Its last steps are a few parts in 1e16
    # apart, so the root of charge neutrality is within rounding of the limit there. Each failed solve gives the
    # error of the balance (see BALANCE_N_E_LIMIT_RTOL).
    n_e_limit = pynonthermal.base._get_n_e_limit(0.1)
    lower, upper = 1e23, 1e24
    errors = []
    while lower < (middle := math.sqrt(lower * upper)) < upper:
        sf = _get_dense_hydrogen()
        try:
            sf.solve(deposition_ev_per_s_per_cm3=middle)
        except ValueError as exc:
            errors.append(str(exc))
            upper = middle
        else:
            assert sf.get_n_e() < n_e_limit
            lower = middle
    assert len(errors) > 20
    assert all("the last trial step gave a free electron density at or above" in error for error in errors)
    # the tolerance allows a small change of the source of the solver
    assert lower == pytest.approx(1.927e23, rel=1e-2)

    # The solution at the largest rate is very near the limit, so the balance needs many reduced steps to find
    # it. A maximum of 30 reduced steps is too small for this solution.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=0.1, emax_ev=1000, npts=128, verbose=True)
    sf.add_element(Z=1, n_elem=6.721055158836534e17, recomb_ratecoeffs={2: 1e-12})
    sf.solve(deposition_ev_per_s_per_cm3=lower)
    n_reduced_steps = sum("The step is " in line for line in capsys.readouterr().out.splitlines())
    assert 30 < n_reduced_steps < sf.balance_iterations
    n_e = sf.get_n_e()
    assert (1.0 - 1e-9) * n_e_limit < n_e < n_e_limit
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-12)
    # the populations of the solution give the ionisation rate that is equal to the recombination rate
    assert math.isclose(
        sf.ionpopdict[1, 1] * sf.get_ionisation_ratecoeff(1, 1), sf.ionpopdict[1, 2] * n_e * 1e-12, rel_tol=1e-6
    )


def test_balance_starts_again_after_a_stop_at_the_limit() -> None:
    # The reduced steps of a failed solve leave the populations at the limit, with no space for a reduced step.
    # The next solve thus starts again from the seed. It finds the solution of this plasma, which is far below
    # the limit.
    deposition = 1.94e23
    sf = _get_dense_hydrogen()
    with pytest.raises(ValueError, match="the last trial step gave a free electron density at or above"):
        sf.solve(deposition_ev_per_s_per_cm3=deposition)
    # the solver has no solution, so it accepts a second element. Neutral helium takes a part of the energy.
    sf.add_element(Z=2, ion_densities={1: 1e18})
    sf.solve(deposition_ev_per_s_per_cm3=deposition, balance_tol=1e-8)

    sf_fresh = _get_dense_hydrogen()
    sf_fresh.add_element(Z=2, ion_densities={1: 1e18})
    sf_fresh.solve(deposition_ev_per_s_per_cm3=deposition, balance_tol=1e-8)
    assert sf_fresh.get_n_e() < 0.9 * pynonthermal.base._get_n_e_limit(0.1)
    assert math.isclose(sf.get_n_e(), sf_fresh.get_n_e(), rel_tol=1e-6)


def test_balance_reports_a_reduced_step_in_the_last_iteration(monkeypatch: pytest.MonkeyPatch) -> None:
    # This plasma has a solution at 0.90 of the limit, and its first iteration takes a reduced step. With one
    # iteration, the error is the RuntimeError of a balance that did not converge. It gives the cause, because a
    # reduced step has no residual.
    monkeypatch.setattr(pynonthermal.spencerfano, "BALANCE_MAXITER", 1)
    sf = _get_dense_hydrogen()
    with pytest.raises(
        RuntimeError,
        match=(
            r"did not converge in 1 iterations: the last iteration took a reduced step below the limit"
            r" 6\.7211e\+16 cm\^-3 of the loss function\."
        ),
    ) as excinfo:
        sf.solve(deposition_ev_per_s_per_cm3=1.4919643291051824e23)
    assert "inf" not in str(excinfo.value)
    assert sf.balance_iterations == 1


def test_verbose_output_gives_each_reduced_step(capsys: pytest.CaptureFixture[str]) -> None:
    # each reduced step is a smaller part of its trial step, so the output gives the part in exponent notation
    sf = pynonthermal.SpencerFanoSolver(emin_ev=0.1, emax_ev=1000, npts=128, verbose=True)
    sf.add_element(Z=1, n_elem=6.721055158836534e17, recomb_ratecoeffs={2: 1e-12})
    with pytest.raises(ValueError, match="the last trial step gave a free electron density at or above"):
        sf.solve(deposition_ev_per_s_per_cm3=1.95e23)
    steps = [
        float(line.split("The step is ")[1].split(" of the trial step")[0])
        for line in capsys.readouterr().out.splitlines()
        if "The step is " in line
    ]
    assert len(steps) == sf.balance_iterations - 1
    assert all(0.0 < step <= 0.5 for step in steps)


# the top stage O II of this short chain takes a part of the ionisation, which is not the subject here
@pytest.mark.filterwarnings("ignore:.*of the ionisation events of the element leave the chain")
def test_balance_fills_the_matrix_again_after_a_large_population_decrease() -> None:
    # The balance adds the change of each population to the matrix. After the decrease of O II from
    # 5.7e7 to 6.9e-13 cm^-3, the residue of the sum was larger than the terms of O II. The heating
    # fraction was then about one half of the correct value, and the energy sum was below 0.9.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=0.1, emax_ev=300, npts=128)
    sf.set_temperature(6000)
    sf.add_element(Z=8, n_elem=1e8, recomb_ratecoeffs={2: 1e-12})
    sf.add_ion_excitation(8, 2, None)
    sf.solve(deposition_ev_per_s_per_cm3=1e6)
    assert sf.ionpopdict[8, 2] > 1e7
    sf.solve(deposition_ev_per_s_per_cm3=1e-35, balance_tol=1e-8)
    assert sf.ionpopdict[8, 2] < 1e-10

    sf_fresh = pynonthermal.SpencerFanoSolver(emin_ev=0.1, emax_ev=300, npts=128)
    sf_fresh.set_temperature(6000)
    sf_fresh.add_element(Z=8, ion_densities={1: sf.ionpopdict[8, 1], 2: sf.ionpopdict[8, 2]})
    sf_fresh.add_ion_excitation(8, 2, None)
    sf_fresh.solve(deposition_ev_per_s_per_cm3=1e-35)

    np.testing.assert_allclose(sf.sfmatrix, sf_fresh.sfmatrix, rtol=1e-9, atol=0.0)
    np.testing.assert_allclose(sf.yvec, sf_fresh.yvec, rtol=1e-9)
    assert math.isclose(sf.get_frac_heating(), sf_fresh.get_frac_heating(), rel_tol=1e-9)
    # the heating fraction was below 0.15 with the residue in the matrix, and it is above 0.2 without it
    assert sf.get_frac_heating() > 0.2
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-12)


# the top stage O II of this short chain takes a part of the ionisation, which is not the subject here
@pytest.mark.filterwarnings("ignore:.*of the ionisation events of the element leave the chain")
def test_balance_adds_a_small_population_change_without_a_new_fill(monkeypatch: pytest.MonkeyPatch) -> None:
    # A change of the deposition rate by a factor of 10 is too small for a new fill of the matrix (see
    # BALANCE_REBUILD_POPULATION_RATIO). The balance thus only adds the changes.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=0.1, emax_ev=300, npts=128)
    sf.add_element(Z=8, n_elem=1e8, recomb_ratecoeffs={2: 1e-12})
    sf.solve(deposition_ev_per_s_per_cm3=1e6)
    rebuilds = []
    rebuild = sf._rebuild_sfmatrix

    def count_rebuild() -> None:
        rebuilds.append(1)
        rebuild()

    monkeypatch.setattr(sf, "_rebuild_sfmatrix", count_rebuild)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)
    assert not rebuilds
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-12)


def test_balance_fills_no_matrix_for_a_stage_without_terms(monkeypatch: pytest.MonkeyPatch) -> None:
    # H II has no ionisation channel and no excitation, so its population has no terms in the matrix. The balance
    # thus fills no matrix when H II decreases from 5.3e7 to 22 cm^-3.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=0.1, emax_ev=1000, npts=128)
    sf.add_element(Z=1, n_elem=1e8, recomb_ratecoeffs={2: 1e-12})
    sf.solve(deposition_ev_per_s_per_cm3=1e6)
    assert sf.ionpopdict[1, 2] > 1e7
    rebuilds = []
    rebuild = sf._rebuild_sfmatrix

    def count_rebuild() -> None:
        rebuilds.append(1)
        rebuild()

    monkeypatch.setattr(sf, "_rebuild_sfmatrix", count_rebuild)
    sf.solve(deposition_ev_per_s_per_cm3=1e-8)
    assert sf.ionpopdict[1, 2] < 1e2
    assert not rebuilds
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-12)


def test_balance_fills_no_matrix_for_a_stage_with_only_inactive_channels(monkeypatch: pytest.MonkeyPatch) -> None:
    # O II has a potential of 35.1 eV, above the emax_ev of 30 eV. Each of its channels has no cross section on
    # the grid, so O II has no terms in the matrix. The balance thus fills no matrix when O II has a large decrease.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=0.1, emax_ev=30, npts=128)
    sf.add_element(Z=8, n_elem=1e8, recomb_ratecoeffs={2: 1e-12})
    assert sf._ionisation_channels[8, 2]
    assert not any(channel.xs_grid.any() for channel in sf._ionisation_channels[8, 2])
    sf.solve(deposition_ev_per_s_per_cm3=1e6)
    n_before = sf.ionpopdict[8, 2]
    rebuilds = []
    rebuild = sf._rebuild_sfmatrix

    def count_rebuild() -> None:
        rebuilds.append(1)
        rebuild()

    monkeypatch.setattr(sf, "_rebuild_sfmatrix", count_rebuild)
    sf.solve(deposition_ev_per_s_per_cm3=1e-12)
    assert sf.ionpopdict[8, 2] < 1e-7 * n_before
    assert not rebuilds
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-12)


# the top stage O III of this short chain takes a part of the ionisation, which is not the subject here
@pytest.mark.filterwarnings("ignore:.*of the ionisation events of the element leave the chain")
def test_heating_only_balance_fills_no_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    # In the heating-only approximation no stage has terms in the matrix, and the matrix is a read-only view of
    # one zero. A large decrease of a population thus starts no fill. The restore of a failed solve also keeps the
    # last solution and writes nothing.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=0.1, emax_ev=300, npts=128, heating_only_approximation=True)
    sf.add_element(Z=8, n_elem=1e8, recomb_ratecoeffs={2: 1e-12, 3: 3e-12})
    sf.solve(deposition_ev_per_s_per_cm3=1e6)
    n_before = sf.ionpopdict[8, 2]
    rebuilds = []
    rebuild = sf._rebuild_sfmatrix

    def count_rebuild() -> None:
        rebuilds.append(1)
        rebuild()

    monkeypatch.setattr(sf, "_rebuild_sfmatrix", count_rebuild)
    sf.solve(deposition_ev_per_s_per_cm3=1e-35, balance_tol=1e-8)
    assert sf.ionpopdict[8, 2] < 1e-7 * n_before
    assert not rebuilds
    populations = dict(sf.ionpopdict)
    yvec = sf.yvec.copy()

    with monkeypatch.context() as patch:
        # two iterations are too few for a solve at 1e6, so the balance raises a RuntimeError
        patch.setattr(pynonthermal.spencerfano, "BALANCE_MAXITER", 2)
        with pytest.raises(RuntimeError, match="did not converge in 2 iterations"):
            sf.solve(deposition_ev_per_s_per_cm3=1e6)
    assert sf.ionpopdict == populations
    np.testing.assert_array_equal(sf.yvec, yvec)
    assert not rebuilds
    assert not sf._sfmatrix_stale
    assert not sf.sfmatrix.any()
    assert not sf.sfmatrix.flags.writeable
    assert math.isclose(sf.get_frac_heating(), 1.0, rel_tol=1e-9)


@pytest.mark.filterwarnings("ignore:.*of the ionisation events of the element leave the chain")
def test_balance_fills_the_matrix_once_for_two_elements(monkeypatch: pytest.MonkeyPatch) -> None:
    # The top stages of two elements have a large decrease in the same iteration (see
    # BALANCE_REBUILD_POPULATION_RATIO). The balance then fills the matrix one time, before _solve_matrix().
    def get_solver() -> pynonthermal.SpencerFanoSolver:
        sf = pynonthermal.SpencerFanoSolver(emin_ev=0.1, emax_ev=300, npts=128)
        sf.add_element(Z=8, n_elem=1e8, recomb_ratecoeffs={2: 1e-12})
        sf.add_element(Z=10, n_elem=1e8, recomb_ratecoeffs={2: 1e-12})
        return sf

    sf = get_solver()
    sf.solve(deposition_ev_per_s_per_cm3=1e6)
    calls = []
    rebuild = sf._rebuild_sfmatrix
    solve_matrix = sf._solve_matrix

    def count_rebuild() -> None:
        calls.append("fill")
        rebuild()

    def count_solve_matrix() -> None:
        calls.append("solve")
        solve_matrix()

    monkeypatch.setattr(sf, "_rebuild_sfmatrix", count_rebuild)
    monkeypatch.setattr(sf, "_solve_matrix", count_solve_matrix)
    sf.solve(deposition_ev_per_s_per_cm3=1e-35, balance_tol=1e-8)
    assert sf.ionpopdict[8, 2] < 1e-10
    assert sf.ionpopdict[10, 2] < 1e-10
    # one fill at most before each _solve_matrix()
    assert "fill" in calls
    assert "fill fill" not in " ".join(calls)

    sf_direct = get_solver()
    sf_direct.solve(deposition_ev_per_s_per_cm3=1e-35, balance_tol=1e-8)
    assert math.isclose(sf.get_frac_heating(), sf_direct.get_frac_heating(), rel_tol=1e-6)
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-12)


# the top stage O II of this short chain takes a part of the ionisation, which is not the subject here
@pytest.mark.filterwarnings("ignore:.*of the ionisation events of the element leave the chain")
def test_balance_fills_the_matrix_after_an_interrupt_of_the_records(monkeypatch: pytest.MonkeyPatch) -> None:
    # For a large decrease, the balance sets the flag _sfmatrix_stale before it changes the records. An interrupt
    # of the record update thus leaves the flag set, and the restore fills the matrix from the records. With the
    # flag after the records, later solves gave a wrong energy sum with no error.
    def get_solver() -> pynonthermal.SpencerFanoSolver:
        sf = pynonthermal.SpencerFanoSolver(emin_ev=0.1, emax_ev=300, npts=128)
        sf.set_temperature(6000)
        sf.add_element(Z=8, n_elem=1e8, recomb_ratecoeffs={2: 1e-12})
        sf.add_ion_excitation(8, 2, None)
        return sf

    sf = get_solver()
    sf.solve(deposition_ev_per_s_per_cm3=1e6)
    matrix = sf.sfmatrix.copy()
    at_population = pynonthermal.spencerfano._ExcitationTemplate.at_population

    def interrupt_at_a_small_population(
        template: pynonthermal.spencerfano._ExcitationTemplate, n_ion: float
    ) -> pynonthermal.ExcitationTransition:
        if n_ion < 1.0:
            raise KeyboardInterrupt
        return at_population(template, n_ion)

    with monkeypatch.context() as patch:
        patch.setattr(pynonthermal.spencerfano._ExcitationTemplate, "at_population", interrupt_at_a_small_population)
        with pytest.raises(KeyboardInterrupt):
            sf.solve(deposition_ev_per_s_per_cm3=1e-35, balance_tol=1e-8)
    assert not sf._sfmatrix_stale
    np.testing.assert_allclose(sf.sfmatrix, matrix, rtol=1e-9, atol=1e-12 * np.abs(matrix).max())

    sf.solve(deposition_ev_per_s_per_cm3=1e6)
    sf_fresh = get_solver()
    sf_fresh.solve(deposition_ev_per_s_per_cm3=1e6)
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-12)
    assert math.isclose(sf.get_frac_heating(), sf_fresh.get_frac_heating(), rel_tol=1e-6)


# the top stage O II of this short chain takes a part of the ionisation, which is not the subject here
@pytest.mark.filterwarnings("ignore:.*of the ionisation events of the element leave the chain")
def test_failed_solve_keeps_the_solution_if_the_fill_of_the_restore_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    # The restore of a failed solve moves O II from about 5.7e7 back to 6.9e-13 cm^-3, so the matrix needs a new
    # fill. The solver keeps its last solution also if a MemoryError stops that fill.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=0.1, emax_ev=300, npts=128)
    sf.add_element(Z=8, n_elem=1e8, recomb_ratecoeffs={2: 1e-12})
    sf.solve(deposition_ev_per_s_per_cm3=1e-35, balance_tol=1e-8)
    assert sf.ionpopdict[8, 2] < 1e-10
    frac_heating = sf.get_frac_heating()
    populations = dict(sf.ionpopdict)

    with monkeypatch.context() as patch:
        # two iterations are too few for a solve at 1e6, so the balance raises a RuntimeError
        patch.setattr(pynonthermal.spencerfano, "BALANCE_MAXITER", 2)
        patch.setattr(sf, "_rebuild_sfmatrix", mock.Mock(side_effect=MemoryError))
        with pytest.raises(MemoryError) as excinfo:
            sf.solve(deposition_ev_per_s_per_cm3=1e6)
    # the MemoryError is from the fill of the restore, and the first error is the cause of the restore
    assert isinstance(excinfo.value.__context__, RuntimeError)
    assert sf.get_frac_heating() == frac_heating
    assert sf.ionpopdict == populations
    assert sf._sfmatrix_stale

    sf.solve(deposition_ev_per_s_per_cm3=1e-35, balance_tol=1e-8)
    assert not sf._sfmatrix_stale
    assert math.isclose(sf.get_frac_heating(), frac_heating, rel_tol=1e-6)


def test_balance_starts_again_after_an_override_above_the_limit() -> None:
    # The populations of a solution with override_n_e() do not have to be charge neutral, and these give 4.6e17
    # cm^-3. That is above the limit, so the next solve with charge neutrality failed in its first iteration.
    deposition = 1.4919643291051824e23
    sf = _get_dense_hydrogen()
    sf.override_n_e(1e16)
    sf.solve(deposition_ev_per_s_per_cm3=deposition)
    assert sf.calculate_free_electron_density() > 1e17
    sf.override_n_e(None)
    sf.solve(deposition_ev_per_s_per_cm3=deposition, balance_tol=1e-8)

    sf_fresh = _get_dense_hydrogen()
    sf_fresh.solve(deposition_ev_per_s_per_cm3=deposition, balance_tol=1e-8)
    assert math.isclose(sf.get_n_e(), sf_fresh.get_n_e(), rel_tol=1e-7)


def _get_oxygen_and_neon() -> pynonthermal.SpencerFanoSolver:
    sf = pynonthermal.SpencerFanoSolver(emin_ev=0.1, emax_ev=300, npts=128)
    sf.add_element(Z=8, n_elem=1e8, recomb_ratecoeffs={2: 1e-12})
    sf.add_element(Z=10, n_elem=1e8, recomb_ratecoeffs={2: 1e-12})
    return sf


@pytest.mark.filterwarnings("ignore:.*of the ionisation events of the element leave the chain")
def test_failed_solve_keeps_the_solution_after_a_second_error_in_the_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    # The restore of a failed solve adds the change of each population to the matrix. If a second interrupt stops
    # that update, the records and the solution return, and the next solve() fills the matrix.
    sf = _get_oxygen_and_neon()
    sf.solve(deposition_ev_per_s_per_cm3=1e6)
    frac_heating = sf.get_frac_heating()
    populations = dict(sf.ionpopdict)
    yvec = sf.yvec.copy()
    restore = sf._restore_solve_state

    with monkeypatch.context() as patch:

        def restore_with_an_interrupt(state: dict[str, object]) -> None:
            # each matrix update of the restore raises
            patch.setattr(
                pynonthermal.spencerfano, "_add_scaled_upper_triangle", mock.Mock(side_effect=KeyboardInterrupt)
            )
            restore(state)

        # two iterations are too few for a solve at 3e5, so the balance raises a RuntimeError
        patch.setattr(pynonthermal.spencerfano, "BALANCE_MAXITER", 2)
        patch.setattr(sf, "_restore_solve_state", restore_with_an_interrupt)
        with pytest.raises(KeyboardInterrupt) as excinfo:
            sf.solve(deposition_ev_per_s_per_cm3=3e5)
    assert isinstance(excinfo.value.__context__, RuntimeError)
    assert sf.get_frac_heating() == frac_heating
    assert sf.ionpopdict == populations
    np.testing.assert_array_equal(sf.yvec, yvec)
    assert sf._sfmatrix_stale

    sf.solve(deposition_ev_per_s_per_cm3=3e5, balance_tol=1e-8)
    assert not sf._sfmatrix_stale
    sf_fresh = _get_oxygen_and_neon()
    sf_fresh.solve(deposition_ev_per_s_per_cm3=3e5, balance_tol=1e-8)
    assert math.isclose(sf.get_frac_heating(), sf_fresh.get_frac_heating(), rel_tol=1e-6)
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-12)


@pytest.mark.filterwarnings("ignore:.*of the ionisation events of the element leave the chain")
def test_failed_solve_fills_the_matrix_if_a_fill_did_not_start(monkeypatch: pytest.MonkeyPatch) -> None:
    # With this ratio, each population update sets the flag _sfmatrix_stale, and the next _solve_matrix() fills the
    # matrix. The interrupt is in the second iteration, after the update of oxygen and before _solve_matrix(). The
    # restore then fills the matrix from the records, so sfmatrix is the matrix of the solution.
    sf = _get_oxygen_and_neon()
    sf.solve(deposition_ev_per_s_per_cm3=1e6)
    matrix = sf.sfmatrix.copy()
    get_ion_fractions_cuts = pynonthermal.spencerfano.get_ion_fractions_cuts
    calls = []

    def interrupt_at_the_fourth_call(cut_coeffs: list[list[float]], n_e: float) -> list[float]:
        calls.append(1)
        if len(calls) == 4:
            raise KeyboardInterrupt
        return get_ion_fractions_cuts(cut_coeffs, n_e)

    monkeypatch.setattr(pynonthermal.spencerfano, "BALANCE_REBUILD_POPULATION_RATIO", 0.999)
    monkeypatch.setattr(pynonthermal.spencerfano, "get_ion_fractions_cuts", interrupt_at_the_fourth_call)
    with pytest.raises(KeyboardInterrupt):
        sf.solve(deposition_ev_per_s_per_cm3=1e2)
    assert len(calls) == 4
    assert not sf._sfmatrix_stale
    np.testing.assert_allclose(sf.sfmatrix, matrix, rtol=1e-9, atol=1e-12 * np.abs(matrix).max())


# the top stage O II of this short chain takes a part of the ionisation, which is not the subject here
@pytest.mark.filterwarnings("ignore:.*of the ionisation events of the element leave the chain")
def test_balance_fills_the_matrix_after_a_decrease_in_small_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    # Each solve decreases O II by a factor of about 30, which is small against BALANCE_REBUILD_POPULATION_RATIO.
    # The sum of the populations of all the changes since the last fill starts the fills. A comparison of each
    # population with only the population before it gives no fill and a wrong energy sum.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=0.1, emax_ev=300, npts=128)
    sf.set_temperature(6000)
    sf.add_element(Z=8, n_elem=1e8, recomb_ratecoeffs={2: 1e-12})
    sf.add_ion_excitation(8, 2, None)
    rebuilds = []
    rebuild = sf._rebuild_sfmatrix

    def count_rebuild() -> None:
        rebuilds.append(1)
        rebuild()

    monkeypatch.setattr(sf, "_rebuild_sfmatrix", count_rebuild)
    for exponent in range(6, -34, -3):
        sf.solve(deposition_ev_per_s_per_cm3=10.0**exponent, balance_tol=1e-8)
    assert sf.ionpopdict[8, 2] < 1e-10
    assert rebuilds
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-9)

    sf_fresh = pynonthermal.SpencerFanoSolver(emin_ev=0.1, emax_ev=300, npts=128)
    sf_fresh.set_temperature(6000)
    sf_fresh.add_element(Z=8, ion_densities={1: sf.ionpopdict[8, 1], 2: sf.ionpopdict[8, 2]})
    sf_fresh.add_ion_excitation(8, 2, None)
    sf_fresh.solve(deposition_ev_per_s_per_cm3=1e-33)
    assert math.isclose(sf.get_frac_heating(), sf_fresh.get_frac_heating(), rel_tol=1e-8)


# the top stage O II of this short chain takes a part of the ionisation, which is not the subject here
@pytest.mark.filterwarnings("ignore:.*of the ionisation events of the element leave the chain")
def test_fill_of_the_matrix_starts_the_population_sums_again(monkeypatch: pytest.MonkeyPatch) -> None:
    # A fill from the records removes the residue of the earlier populations, so the sums start again at the
    # populations of the fill. With the old sums, each later solve at a small O II population fills the matrix.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=0.1, emax_ev=300, npts=128)
    sf.add_element(Z=8, n_elem=1e8, recomb_ratecoeffs={2: 1e-12})
    sf.solve(deposition_ev_per_s_per_cm3=1e6)
    rebuilds = []
    rebuild = sf._rebuild_sfmatrix

    def count_rebuild() -> None:
        rebuilds.append(1)
        rebuild()

    monkeypatch.setattr(sf, "_rebuild_sfmatrix", count_rebuild)
    sf.solve(deposition_ev_per_s_per_cm3=1e-35, balance_tol=1e-8)
    assert len(rebuilds) == 1
    for deposition in (1e-34, 1e-33, 1e-32):
        sf.solve(deposition_ev_per_s_per_cm3=deposition, balance_tol=1e-8)
    assert len(rebuilds) == 1
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-12)
