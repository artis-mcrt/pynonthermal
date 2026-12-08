"""Check that the excitations from the level data include the transitions below emin_ev."""

import math
import re

import numpy as np
import polars as pl
import pytest

import pynonthermal
from pynonthermal.constants import K_B

TEMPERATURE = 6000.0
N_ION = 1e8


def _level_table(levels: pl.DataFrame | None = None, transitions: pl.DataFrame | None = None) -> pl.DataFrame:
    # the transition from level 0 to level 1 has 0.5 eV, below the emin_ev of 1 eV of the tests
    if levels is None:
        levels = pl.DataFrame({"levelindex": [0, 1, 2], "energy_ev": [0.0, 0.5, 4.0], "g": [1.0, 3.0, 5.0]})
    if transitions is None:
        transitions = pl.DataFrame(
            {
                "lower": [0, 0, 1],
                "upper": [1, 2, 2],
                "A": [1e6, 1e8, 1e8],
                "collstr": [-1.0, -1.0, -1.0],
                "forbidden": [0, 0, 0],
                "epsilon_trans_ev": [0.5, 4.0, 3.5],
                "lower_g": [1.0, 1.0, 3.0],
                "upper_g": [3.0, 5.0, 5.0],
            }
        )
    return pl.DataFrame(
        {
            "Z": [8],
            "ion_stage": [2],
            "levels": pl.Series([levels], dtype=pl.Object),
            "transitions": pl.Series([transitions], dtype=pl.Object),
        }
    )


def _get_solver() -> pynonthermal.SpencerFanoSolver:
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=100, npts=100)
    sf.override_n_e(1e6)
    return sf


def test_level_data_includes_a_transition_below_emin() -> None:
    # A 100 eV electron can excite a 0.5 eV transition on a grid that starts at 1 eV. add_excitation()
    # accepts the transition, and the level data excluded it.
    sf_levels = _get_solver()
    sf_levels.set_temperature(TEMPERATURE)
    sf_levels.set_atomic_data(adata_polars=_level_table())
    sf_levels.add_ion_excitation(8, 2, n_ion=N_ION)
    transitions = sf_levels.excitationlists[8, 2]
    assert transitions.keys() == {(0, 1), (0, 2), (1, 2)}
    assert transitions[0, 1].epsilon_trans_ev == 0.5
    assert transitions[0, 1].xs_vec.all()

    # the same transitions through add_excitation(). The level populations of local thermodynamic equilibrium
    # (LTE) and the cross sections come from the level table and not from sf_levels. The comparison then also
    # checks the values of the level path.
    table = _level_table()
    levels = table["levels"].item()
    weights = levels["g"].to_numpy() * np.exp(-levels["energy_ev"].to_numpy() / (K_B * TEMPERATURE))
    sf_direct = _get_solver()
    for row in table["transitions"].item().iter_rows(named=True):
        sf_direct.add_excitation(
            8,
            2,
            N_ION * weights[row["lower"]] / weights.sum(),
            pynonthermal.excitation.get_xs_excitation_vector(sf_direct.engrid_mid, row),
            row["epsilon_trans_ev"],
            transitionkey=(row["lower"], row["upper"]),
        )

    sf_levels.solve(deposition_ev_per_s_per_cm3=1e5)
    sf_direct.solve(deposition_ev_per_s_per_cm3=1e5)
    np.testing.assert_allclose(sf_levels.sfmatrix, sf_direct.sfmatrix, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(sf_levels.yvec, sf_direct.yvec, rtol=1e-12)
    assert math.isclose(sf_levels.get_frac_excitation_tot(), sf_direct.get_frac_excitation_tot(), rel_tol=1e-12)
    assert math.isclose(sf_levels.get_frac_heating(), sf_direct.get_frac_heating(), rel_tol=1e-12)
    assert math.isclose(sf_levels.get_frac_sum(), 1.0, rel_tol=1e-12)
    for transitionkey in transitions:
        ratecoeff = sf_levels.get_excitation_ratecoeff(8, 2, transitionkey)
        assert ratecoeff > 0.0
        assert math.isclose(ratecoeff, sf_direct.get_excitation_ratecoeff(8, 2, transitionkey), rel_tol=1e-12)


def test_balanced_level_data_includes_a_transition_below_emin() -> None:
    # The balanced path adds the bands of the level data at the provisional populations, and solve()
    # rescales them. On this grid, deltaen is 0.099 eV, so the band of the 0.5 eV transition has k = 5.
    recomb_ratecoeffs = {3: 1e-12, 4: 1e-11}
    deposition = 1e7
    sf_balanced = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=100, npts=1000)
    sf_balanced.set_temperature(TEMPERATURE)
    sf_balanced.set_atomic_data(adata_polars=_level_table())
    sf_balanced.add_element(8, n_elem=N_ION, recomb_ratecoeffs=recomb_ratecoeffs, excitation=True)
    transitions = sf_balanced.excitationlists[8, 2]
    assert transitions.keys() == {(0, 1), (0, 2), (1, 2)}
    assert transitions[0, 1].epsilon_trans_ev < sf_balanced.engrid[0]
    assert int(transitions[0, 1].epsilon_trans_ev / sf_balanced.deltaen) == 5
    sf_balanced.solve(deposition_ev_per_s_per_cm3=deposition, balance_tol=1e-6)
    populations = {ion_stage: sf_balanced.ionpopdict[8, ion_stage] for ion_stage in (2, 3, 4)}
    # the balance moves the populations away from the provisional ones, so solve() rescales the bands
    assert 0.1 < populations[3] / sum(populations.values()) < 0.9

    # the same plasma with the populations of the balance as fixed populations
    sf_fixed = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=100, npts=1000)
    sf_fixed.set_temperature(TEMPERATURE)
    sf_fixed.set_atomic_data(adata_polars=_level_table())
    for ion_stage, n_ion in populations.items():
        sf_fixed.add_ionisation(8, ion_stage, n_ion)
    sf_fixed.add_ion_excitation(8, 2, n_ion=populations[2])
    sf_fixed.solve(deposition_ev_per_s_per_cm3=deposition)

    assert sf_fixed.excitationlists[8, 2].keys() == transitions.keys()
    np.testing.assert_allclose(
        sf_balanced.sfmatrix, sf_fixed.sfmatrix, rtol=1e-9, atol=1e-12 * np.abs(sf_fixed.sfmatrix).max()
    )
    np.testing.assert_allclose(sf_balanced.yvec, sf_fixed.yvec, rtol=1e-9)
    assert math.isclose(sf_balanced.get_frac_excitation_tot(), sf_fixed.get_frac_excitation_tot(), rel_tol=1e-9)
    assert math.isclose(sf_balanced.get_frac_ionisation_tot(), sf_fixed.get_frac_ionisation_tot(), rel_tol=1e-9)
    assert math.isclose(sf_balanced.get_frac_heating(), sf_fixed.get_frac_heating(), rel_tol=1e-9)
    assert math.isclose(sf_balanced.get_frac_sum(), 1.0, rel_tol=1e-9)
    for transitionkey in transitions:
        ratecoeff = sf_balanced.get_excitation_ratecoeff(8, 2, transitionkey)
        assert ratecoeff > 0.0
        assert math.isclose(ratecoeff, sf_fixed.get_excitation_ratecoeff(8, 2, transitionkey), rel_tol=1e-9)


def test_verbose_output_counts_the_excluded_transitions(capsys: pytest.CaptureFixture[str]) -> None:
    # The count of the transitions above emax_ev uses the expression of the filter. For a Decimal column
    # and an emax_ev of 100.3 eV, a comparison of the Series with the numpy float raised an error.
    # The four counts of the output are different, so that the test finds a count in the wrong position:
    # - 3 transitions are above emax_ev;
    # - 1 transition has an energy of zero;
    # - 4 transitions have an energy above zero and at or below emax_ev;
    # - 2 of those 4 transitions have an A value of zero, and thus a cross section of zero. The solver stores 2.
    levels = pl.DataFrame(
        {
            "levelindex": [0, 1, 2, 3, 4, 5, 6, 7],
            "energy_ev": [0.0, 0.5, 4.0, 200.0, 0.5, 300.0, 400.0, 6.0],
            "g": [1.0, 3.0, 5.0, 7.0, 3.0, 1.0, 1.0, 3.0],
        }
    )
    transitions = pl.DataFrame(
        {
            "lower": [0, 0, 1, 0, 0, 0, 0, 1],
            "upper": [1, 2, 2, 7, 3, 5, 6, 4],
            "A": [1e6, 1e8, 0.0, 0.0, 1e8, 1e8, 1e8, 1e6],
            "collstr": [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
            "forbidden": [0, 0, 0, 0, 0, 0, 0, 0],
            "epsilon_trans_ev": [0.5, 4.0, 3.5, 6.0, 200.0, 300.0, 400.0, 0.0],
            "lower_g": [1.0, 1.0, 3.0, 1.0, 1.0, 1.0, 1.0, 3.0],
            "upper_g": [3.0, 5.0, 5.0, 3.0, 7.0, 1.0, 1.0, 3.0],
        }
    ).with_columns(pl.col("epsilon_trans_ev").cast(pl.Decimal(10, 4)))
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=100.3, npts=100, verbose=True)
    sf.set_temperature(TEMPERATURE)
    sf.set_atomic_data(adata_polars=_level_table(levels, transitions))
    sf.add_ion_excitation(8, 2, n_ion=N_ION)
    assert sf.excitationlists[8, 2].keys() == {(0, 1), (0, 2)}
    output = capsys.readouterr().out
    assert (
        "excluded 3 transition(s) above emax_ev=100.3 eV and 1 with an energy of zero or less for Z=8 ion_stage 2"
        " (4 with an energy above zero and at or below emax_ev)"
    ) in output
    # the count of the included transitions does not include the 2 transitions with a cross section of zero
    assert "including Z=8 ion_stage 2 (O II) excitation with T 6000.0 K (ntransitions 2," in output


@pytest.mark.parametrize(("epsilon_trans_ev", "lower_g"), [(1e-170, 1.0), (1e-160, 1.0), (0.5, 0.0)])
def test_cross_section_without_a_finite_value_raises_a_named_error(epsilon_trans_ev: float, lower_g: float) -> None:
    # The oscillator strength of a permitted transition without a collision strength has the factor
    # 1 / epsilon_trans_ev^2. An energy of 1e-170 eV gave a bare ZeroDivisionError, and 1e-160 eV gave a bare
    # OverflowError. Before the level data kept the transitions below emin_ev, the filter excluded such a row.
    # A lower_g of zero also gave a bare ZeroDivisionError, for each energy.
    levels = pl.DataFrame({"levelindex": [0, 1, 2], "energy_ev": [0.0, epsilon_trans_ev, 4.0], "g": [1.0, 3.0, 5.0]})
    transitions = pl.DataFrame(
        {
            "lower": [0, 0],
            "upper": [2, 1],
            "A": [1e8, 1e8],
            "collstr": [-1.0, -1.0],
            "forbidden": [0, 0],
            "epsilon_trans_ev": [4.0, epsilon_trans_ev],
            "lower_g": [1.0, lower_g],
            "upper_g": [5.0, 3.0],
        }
    )
    sf = _get_solver()
    sf.set_temperature(TEMPERATURE)
    sf.set_atomic_data(adata_polars=_level_table(levels, transitions))
    message = (
        "The cross section of transition (0, 1) of Z=8 ion_stage 2 has no finite value for"
        f" epsilon_trans_ev={epsilon_trans_ev} eV and lower_g={lower_g}."
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        sf.add_ion_excitation(8, 2, n_ion=N_ION)
    # the rejected call leaves the solver unchanged
    assert (8, 2) not in sf.excitationlists
    assert (8, 2) not in sf.ionpopdict


def test_internal_level_data_includes_the_transitions_below_emin() -> None:
    # Fe II at 6000 K has 44 active transitions below 1 eV in the internal database, with the default level
    # limits. Without them, the excitation fraction is 0.26619.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=1000, npts=512)
    sf.set_temperature(TEMPERATURE)
    sf.add_ionisation(26, 2, 1e10)
    sf.add_ion_excitation(26, 2)
    sf.override_n_e(1e7)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)
    epsilons = [transition.epsilon_trans_ev for transition in sf.excitationlists[26, 2].values()]
    assert sum(epsilon < 1.0 for epsilon in epsilons) == 44
    # the tolerance allows a small change of the solver in a different pull request
    assert math.isclose(sf.get_frac_excitation_tot(), 0.2736, abs_tol=2e-4)
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-12)
