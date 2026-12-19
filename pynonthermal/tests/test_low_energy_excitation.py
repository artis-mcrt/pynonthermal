"""Check that the excitations from the level data exclude the transitions below emin_ev, as ARTIS does."""

import math
import re

import numpy as np
import polars as pl
import pytest

import pynonthermal
from pynonthermal.constants import K_B

TEMPERATURE = 6000.0
N_ION = 1e8
# the keys of the default level table with an energy from the emin_ev of 1 eV to emax_ev
KEYS_FROM_EMIN = {(0, 3), (0, 2), (1, 2)}


def _level_table(levels: pl.DataFrame | None = None, transitions: pl.DataFrame | None = None) -> pl.DataFrame:
    # The tests use an emin_ev of 1 eV. The transition (0, 1) has 0.5 eV, which is below emin_ev. The transition
    # (0, 3) has 1 eV, which is exactly emin_ev.
    if levels is None:
        levels = pl.DataFrame(
            {"levelindex": [0, 1, 2, 3], "energy_ev": [0.0, 0.5, 4.0, 1.0], "g": [1.0, 3.0, 5.0, 3.0]}
        )
    if transitions is None:
        transitions = pl.DataFrame(
            {
                "lower": [0, 0, 0, 1],
                "upper": [1, 3, 2, 2],
                "A": [1e6, 1e6, 1e8, 1e8],
                "collstr": [-1.0, -1.0, -1.0, -1.0],
                "forbidden": [0, 0, 0, 0],
                "epsilon_trans_ev": [0.5, 1.0, 4.0, 3.5],
                "lower_g": [1.0, 1.0, 1.0, 3.0],
                "upper_g": [3.0, 3.0, 5.0, 5.0],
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


def test_level_data_excludes_a_transition_below_emin() -> None:
    # ARTIS excludes each transition with an energy below its lower grid limit SF_EMIN (artis-mcrt/artis#459).
    # The level data has the same rule with emin_ev. A transition with an energy of exactly emin_ev stays.
    sf_levels = _get_solver()
    sf_levels.set_temperature(TEMPERATURE)
    sf_levels.set_atomic_data(adata_polars=_level_table())
    sf_levels.add_ion_excitation(8, 2, n_ion=N_ION)
    transitions = sf_levels.excitationlists[8, 2]
    assert transitions.keys() == KEYS_FROM_EMIN
    assert transitions[0, 3].epsilon_trans_ev == sf_levels.engrid[0]

    # the same transitions through add_excitation(). The level populations of local thermodynamic equilibrium
    # (LTE) and the cross sections come from the level table and not from sf_levels. The comparison then also
    # checks the values of the level path.
    table = _level_table()
    levels = table["levels"].item()
    weights = levels["g"].to_numpy() * np.exp(-levels["energy_ev"].to_numpy() / (K_B * TEMPERATURE))
    sf_direct = _get_solver()
    for row in table["transitions"].item().iter_rows(named=True):
        if (row["lower"], row["upper"]) in KEYS_FROM_EMIN:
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


def test_add_excitation_accepts_a_transition_below_emin() -> None:
    # add_excitation() has a different rule from the level data: the user gives the transition, and the
    # solver accepts an energy below emin_ev.
    sf = _get_solver()
    row = _level_table()["transitions"].item().row(0, named=True)
    assert row["epsilon_trans_ev"] < sf.engrid[0]
    sf.add_excitation(
        8,
        2,
        N_ION,
        pynonthermal.excitation.get_xs_excitation_vector(sf.engrid_mid, row),
        row["epsilon_trans_ev"],
        transitionkey=(0, 1),
    )
    assert sf.excitationlists[8, 2].keys() == {(0, 1)}


def test_balanced_level_data_excludes_a_transition_below_emin() -> None:
    # add_element() with an ion balance gives the transitions of the level data on a different path. That path
    # has the same rule.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=100, npts=100)
    sf.set_temperature(TEMPERATURE)
    sf.set_atomic_data(adata_polars=_level_table())
    sf.add_element(8, n_elem=N_ION, recomb_ratecoeffs={3: 1e-12, 4: 1e-11}, excitation=True)
    assert sf.excitationlists[8, 2].keys() == KEYS_FROM_EMIN


def test_verbose_output_counts_the_dropped_transitions(capsys: pytest.CaptureFixture[str]) -> None:
    # The count of the transitions below emin_ev uses an expression, as the filter does. For a Decimal column
    # and an emin_ev of 0.1 eV, a comparison of the Series with the numpy float raised an error.
    # The four counts of the output are different, so that the test finds a count in the wrong position:
    # - 2 transitions are below emin_ev (0.05 eV and 0 eV);
    # - 1 transition is above emax_ev;
    # - 5 transitions have an energy from emin_ev to emax_ev;
    # - 2 of those 5 transitions have an A value of zero, and thus a cross section of zero. The solver stores 3.
    levels = pl.DataFrame(
        {
            "levelindex": [0, 1, 2, 3, 4, 5, 6, 7],
            "energy_ev": [0.0, 0.5, 4.0, 200.0, 0.5, 0.05, 6.0, 2.0],
            "g": [1.0, 3.0, 5.0, 7.0, 3.0, 1.0, 3.0, 3.0],
        }
    )
    transitions = pl.DataFrame(
        {
            "lower": [0, 0, 0, 1, 0, 0, 0, 1],
            "upper": [1, 2, 6, 2, 7, 3, 5, 4],
            "A": [1e6, 1e8, 1e8, 0.0, 0.0, 1e8, 1e6, 1e6],
            "collstr": [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
            "forbidden": [0, 0, 0, 0, 0, 0, 0, 0],
            "epsilon_trans_ev": [0.5, 4.0, 6.0, 3.5, 2.0, 200.0, 0.05, 0.0],
            "lower_g": [1.0, 1.0, 1.0, 3.0, 1.0, 1.0, 1.0, 3.0],
            "upper_g": [3.0, 5.0, 3.0, 5.0, 3.0, 7.0, 1.0, 3.0],
        }
    ).with_columns(pl.col("epsilon_trans_ev").cast(pl.Decimal(10, 4)))
    sf = pynonthermal.SpencerFanoSolver(emin_ev=0.1, emax_ev=100.3, npts=100, verbose=True)
    sf.set_temperature(TEMPERATURE)
    sf.set_atomic_data(adata_polars=_level_table(levels, transitions))
    sf.add_ion_excitation(8, 2, n_ion=N_ION)
    assert sf.excitationlists[8, 2].keys() == {(0, 1), (0, 2), (0, 6)}
    output = capsys.readouterr().out
    assert (
        "dropped 2 transition(s) below emin_ev=0.1 eV and 1 above emax_ev=100.3 eV for Z=8 ion_stage 2"
        " (5 from emin_ev to emax_ev)"
    ) in output
    # the count of the included transitions does not include the 2 transitions with a cross section of zero
    assert "including Z=8 ion_stage 2 (O II) excitation with T 6000.0 K (ntransitions 3," in output


def test_lower_g_of_zero_raises_a_named_error() -> None:
    # The cross section has the factor 1 / lower_g. A lower_g of zero gave a bare ZeroDivisionError, which did
    # not name the transition.
    levels = pl.DataFrame({"levelindex": [0, 1, 2], "energy_ev": [0.0, 2.0, 4.0], "g": [1.0, 3.0, 5.0]})
    transitions = pl.DataFrame(
        {
            "lower": [0, 0],
            "upper": [2, 1],
            "A": [1e8, 1e8],
            "collstr": [-1.0, -1.0],
            "forbidden": [0, 0],
            "epsilon_trans_ev": [4.0, 2.0],
            "lower_g": [1.0, 0.0],
            "upper_g": [5.0, 3.0],
        }
    )
    sf = _get_solver()
    sf.set_temperature(TEMPERATURE)
    sf.set_atomic_data(adata_polars=_level_table(levels, transitions))
    message = (
        "The cross section of transition (0, 1) of Z=8 ion_stage 2 has no finite value for"
        " epsilon_trans_ev=2.0 eV and lower_g=0.0."
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        sf.add_ion_excitation(8, 2, n_ion=N_ION)
    # the rejected call leaves the solver unchanged
    assert (8, 2) not in sf.excitationlists
    assert (8, 2) not in sf.ionpopdict


def test_internal_level_data_excludes_the_transitions_below_emin() -> None:
    # Fe II at 6000 K has 44 active transitions below 1 eV in the internal database, with the default level
    # limits. The solver excludes them on a grid from 1 eV. With them, the excitation fraction is 0.27359.
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=1000, npts=512)
    sf.set_temperature(TEMPERATURE)
    sf.add_ionisation(26, 2, 1e10)
    sf.add_ion_excitation(26, 2)
    sf.override_n_e(1e7)
    sf.solve(deposition_ev_per_s_per_cm3=1e5)
    epsilons = [transition.epsilon_trans_ev for transition in sf.excitationlists[26, 2].values()]
    assert len(epsilons) == 768
    assert min(epsilons) >= sf.engrid[0]
    # The fraction is 0.26619. With the change of the threshold interval in #165, it is 0.26604. The reference
    # value and its tolerance allow the two values.
    assert math.isclose(sf.get_frac_excitation_tot(), 0.2661, abs_tol=2e-4)
    assert math.isclose(sf.get_frac_sum(), 1.0, rel_tol=1e-12)
