"""Check the memory of the heating-only approximation and the matrix fill of inactive shells."""

import gc
import math
import tracemalloc
from unittest.mock import Mock

import numpy as np
import pytest

import pynonthermal
from pynonthermal.base import _get_lossvec
from pynonthermal.spencerfano import _ExcitationTemplate
from pynonthermal.spencerfano import LotzApproximationWarning
from pynonthermal.spencerfano import solve_upper_triangular


def test_heating_only_solves_the_diagonal_equation() -> None:
    # the spectrum is that of the triangular solve with a matrix of zeros
    sf = pynonthermal.SpencerFanoSolver(npts=256, emax_ev=1000, heating_only_approximation=True)
    sf.set_temperature(6000)
    sf.add_ionisation(8, 2, 1e8)
    sf.add_ion_excitation(8, 2)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)

    lossvec = _get_lossvec(sf.engrid_mid, sf.get_n_e())
    yvec_triangular = solve_upper_triangular(np.zeros((256, 256)), sf.rhsvec, diag_add=lossvec) * 1e5 / sf.E_init_ev
    np.testing.assert_allclose(sf.yvec, yvec_triangular, rtol=1e-14)
    assert sf.sfmatrix.shape == (256, 256)
    assert not sf.sfmatrix.any()
    assert not sf.sfmatrix.flags.writeable
    # each entry of the view is the same zero, so a write to one entry would change all of them
    with pytest.raises(ValueError, match="cannot set WRITEABLE flag to True"):
        sf.sfmatrix.flags.writeable = True
    # the storage of the matrix depends on the option, so the option stays as it was at construction
    with pytest.raises(AttributeError, match="heating_only_approximation"):
        sf.heating_only_approximation = False  # ty: ignore[invalid-assignment]
    # the channel fractions come from the approximate solution, and each one is above zero
    assert math.isclose(sf.get_frac_heating(), 1.0, rel_tol=1e-9)
    assert sf.get_frac_ionisation_tot() > 0.0
    assert sf.get_frac_excitation_tot() > 0.0


@pytest.mark.parametrize(
    ("bad_input", "bad_value", "exception", "message"),
    [
        ("rhsvec", math.nan, ValueError, "matrix and right-hand side must be finite"),
        ("rhsvec", math.inf, ValueError, "matrix and right-hand side must be finite"),
        ("lossvec", math.nan, ValueError, "diagonal addition must be finite"),
        ("lossvec", 0.0, np.linalg.LinAlgError, "matrix is singular: zero on the diagonal"),
    ],
)
@pytest.mark.parametrize("heating_only_approximation", [False, True])
def test_heating_only_keeps_the_checks_of_the_triangular_solve(
    monkeypatch: pytest.MonkeyPatch,
    heating_only_approximation: bool,
    bad_input: str,
    bad_value: float,
    exception: type[Exception],
    message: str,
) -> None:
    # the division gives the error of the triangular solve for a bad value in the right-hand side or in the
    # loss function. The full solver is the reference. The lowest energy is below each threshold, so the
    # matrix of the full solver has a zero on the diagonal of row 0. A loss function of zero at row 0 then
    # makes the equation singular.
    sf = pynonthermal.SpencerFanoSolver(npts=64, emax_ev=1000, heating_only_approximation=heating_only_approximation)
    sf.add_ionisation(8, 2, 1e8)
    if bad_input == "rhsvec":
        sf.rhsvec[0] = bad_value
    else:
        lossvec = _get_lossvec(sf.engrid_mid, sf.get_n_e())
        lossvec[0] = bad_value
        monkeypatch.setattr(pynonthermal.spencerfano, "_get_lossvec", Mock(return_value=lossvec))
    with pytest.raises(exception, match=message):
        sf.solve(deposition_ev_per_s_per_cm3=1e5)


@pytest.mark.parametrize("shape", [(), (1,), (64, 1), (1, 64)])
@pytest.mark.parametrize("heating_only_approximation", [False, True])
def test_heating_only_rejects_a_wrong_shape_of_the_right_hand_side(
    heating_only_approximation: bool, shape: tuple[int, ...]
) -> None:
    # the division broadcasts a right-hand side of each of these shapes, so it gave a spectrum and no error.
    # The full solver is the reference. Its triangular solve raises an error of numpy for each shape.
    sf = pynonthermal.SpencerFanoSolver(npts=64, emax_ev=1000, heating_only_approximation=heating_only_approximation)
    sf.add_ionisation(8, 2, 1e8)
    sf.rhsvec = np.ones(shape)
    match = "rhsvec has the shape" if heating_only_approximation else None
    with pytest.raises((ValueError, IndexError), match=match):
        sf.solve(deposition_ev_per_s_per_cm3=1e5)


def test_heating_only_needs_linear_storage() -> None:
    # a matrix of 4096 x 4096 values takes 128 mebibytes
    npts = 4096
    # the first solver reads the data files, which the later solvers share
    pynonthermal.SpencerFanoSolver(npts=10).add_ionisation(8, 2, 1e8)
    # a trace that the caller started, for example with PYTHONTRACEMALLOC=1, stays on. The peak is the largest
    # increase of the traced memory in the block below. The collection frees the garbage of earlier tests first.
    # Without it, a collection in the block can free that garbage, and the decrease can hide a new matrix.
    started_trace = not tracemalloc.is_tracing()
    if started_trace:
        tracemalloc.start()
    try:
        gc.collect()
        tracemalloc.reset_peak()
        bytes_before = tracemalloc.get_traced_memory()[0]
        sf = pynonthermal.SpencerFanoSolver(npts=npts, heating_only_approximation=True)
        sf.add_ionisation(8, 2, 1e8)
        sf.solve(deposition_ev_per_s_per_cm3=1e5)
        sf.analyse_ntspectrum()
        peak_bytes = tracemalloc.get_traced_memory()[1] - bytes_before
    finally:
        if started_trace:
            tracemalloc.stop()
    assert peak_bytes < 0.05 * npts * npts * 8
    assert math.isclose(sf.get_frac_heating(), 1.0, rel_tol=1e-9)


def test_heating_only_balance_adds_nothing_to_the_matrix() -> None:
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=3000, npts=300, heating_only_approximation=True)
    sf.add_element(Z=8, n_elem=1e8, recomb_ratecoeffs={2: 1e-12, 3: 3e-12, 4: 5e-12, 5: 1e-11})
    sf.solve(deposition_ev_per_s_per_cm3=1e3)
    sf.solve(deposition_ev_per_s_per_cm3=1e-30)
    assert not sf.sfmatrix.any()
    assert not sf._stage_matrices
    assert math.isclose(sf.get_frac_heating(), 1.0, rel_tol=1e-9)


def test_heating_only_fill_after_an_interrupt_sets_the_records(monkeypatch: pytest.MonkeyPatch) -> None:
    # an interrupt in the balance of a heating-only solver marks the matrix as stale. The next add call fills
    # the matrix again. The matrix is then a view of one zero, and the level populations agree with ionpopdict.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=3000, npts=300, heating_only_approximation=True)
    sf.set_temperature(3000)
    sf.set_atomic_data(use_collstrengths=False)
    sf.add_element(8, 1e8, recomb_ratecoeffs={2: 1e-12, 3: 3e-12, 4: 5e-12}, excitation=True)
    element = sf._balanced_elements[8]
    assert element.excitation_templates
    at_population = _ExcitationTemplate.at_population
    calls = []

    def interrupt_first_call(template: _ExcitationTemplate, n_ion: float) -> object:
        calls.append(n_ion)
        if len(calls) == 1:
            raise KeyboardInterrupt
        return at_population(template, n_ion)

    monkeypatch.setattr(_ExcitationTemplate, "at_population", interrupt_first_call)
    with pytest.raises(KeyboardInterrupt):
        sf.solve(deposition_ev_per_s_per_cm3=1e3)
    monkeypatch.undo()
    assert sf._sfmatrix_stale

    # the fill also replaces a matrix that the caller assigned
    sf.sfmatrix = np.ones((300, 300))
    sf.add_ionisation(1, 1, 1e5)
    assert not sf._sfmatrix_stale
    assert not sf.sfmatrix.flags.writeable
    assert sf.sfmatrix.strides == (0, 0)
    assert not sf.sfmatrix.any()
    for ion_stage, templates in element.excitation_templates.items():
        n_ion = sf.ionpopdict[8, ion_stage]
        for transitionkey, template in templates.items():
            assert sf.excitationlists[8, ion_stage][transitionkey].levelnumberdensity == n_ion * template.popfrac
    sf.solve(deposition_ev_per_s_per_cm3=1e3)
    assert not sf.sfmatrix.flags.writeable
    # the reference has the same calls and no interrupt. A solver with a solution rejects each add call, so
    # the reference calls add_ionisation() before its solve().
    reference = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=3000, npts=300, heating_only_approximation=True)
    reference.set_temperature(3000)
    reference.set_atomic_data(use_collstrengths=False)
    reference.add_element(8, 1e8, recomb_ratecoeffs={2: 1e-12, 3: 3e-12, 4: 5e-12}, excitation=True)
    reference.add_ionisation(1, 1, 1e5)
    reference.solve(deposition_ev_per_s_per_cm3=1e3)
    assert sf.ionpopdict.keys() == reference.ionpopdict.keys()
    np.testing.assert_allclose(
        list(sf.ionpopdict.values()), [reference.ionpopdict[ion] for ion in sf.ionpopdict], rtol=1e-9, atol=0.0
    )
    np.testing.assert_allclose(sf.yvec, reference.yvec, rtol=1e-9, atol=0.0)


def test_inactive_shells_have_no_matrix_fill(monkeypatch: pytest.MonkeyPatch) -> None:
    # 9 of the 27 shells of U II have a potential above the emax_ev of 3000 eV. The cross section of these 9
    # shells is zero at each energy of the grid.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=0.1, emax_ev=3000, npts=1024)
    fills = []
    build_channel_fill = sf._build_channel_fill

    def count_fill(channel: pynonthermal.IonisationChannel) -> object:
        fills.append(channel.key)
        return build_channel_fill(channel)

    monkeypatch.setattr(sf, "_build_channel_fill", count_fill)
    with pytest.warns(LotzApproximationWarning):
        sf.add_ionisation(92, 2, 1e8)
    channels = sf._ionisation_channels[92, 2]
    inactive = [channel for channel in channels if not channel.xs_grid.any()]
    assert len(channels) == 27
    assert len(inactive) == 9
    assert len(fills) == 18
    assert not {channel.key for channel in inactive}.intersection(fills)

    # the fill of an inactive shell has only zeros, so the matrix is the same without it
    for channel in inactive:
        fill = build_channel_fill(channel)
        assert not fill.unit_prefactors.any()
        assert not fill.partial_unit_terms.any()

    sf.solve(deposition_ev_per_s_per_cm3=1e5)
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-9)
    # the records of the inactive shells stay, and the rate of the ion is the sum over the active shells
    ratecoeff_active = sf.deltaen * sum(
        float(np.dot(sf.yvec, channel.xs_grid)) for channel in channels if channel.xs_grid.any()
    )
    assert ratecoeff_active > 0.0
    assert math.isclose(sf.get_ionisation_ratecoeff(92, 2), ratecoeff_active, rel_tol=1e-12)


def test_stage_with_only_inactive_shells_has_no_unit_matrix() -> None:
    # O II has a potential of 35.1 eV, above the emax_ev of 30 eV, so each of its shells is inactive
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=30, npts=100)
    sf.add_element(Z=8, n_elem=1e8, recomb_ratecoeffs={2: 1e-12, 3: 3e-12})
    assert sf._ionisation_channels[8, 2]
    assert not any(channel.xs_grid.any() for channel in sf._ionisation_channels[8, 2])
    with pytest.warns(UserWarning, match="the non-thermal ionisation rate of Z=8 ion_stage 2 is zero"):
        sf.solve(deposition_ev_per_s_per_cm3=1e3)
    assert (8, 1) in sf._stage_matrices
    assert (8, 2) not in sf._stage_matrices
    assert sf.get_ionisation_ratecoeff(8, 2) == 0.0
    assert sf.get_ion_fractions(8)[3] == 0.0
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-9)
