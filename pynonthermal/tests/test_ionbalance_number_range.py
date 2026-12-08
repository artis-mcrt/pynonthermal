"""Check the ion balance functions for an argument at a limit of the range of double precision."""

import math
from decimal import Decimal
from fractions import Fraction
from typing import Any

import artistools as at
import numpy as np
import polars as pl
import pytest

import pynonthermal
import pynonthermal.ionbalance
from pynonthermal.constants import K_B


def test_saha_ion_fractions_from_the_level_data_at_a_subnormal_temperature() -> None:
    # Polars multiplies by 1 / T, which is inf for a temperature below about 5.6e-309 K. The ground level has
    # an energy of zero, so its exponent was 0 * inf = nan. Then the function raised an error about a
    # partition function of nan. The weight of a level with an energy of zero is g at each temperature.
    get_fractions = pynonthermal.ionbalance.get_saha_ion_fractions
    for temperature in (5e-324, 1e-320, 1e-310, 5e-309):
        for n_elem, n_e in ((1e10, None), (None, 1e10)):
            assert get_fractions(8, [1, 2, 3], temperature, n_elem=n_elem, n_e=n_e) == {1: 1.0, 2: 0.0, 3: 0.0}
            assert get_fractions(26, [2, 3, 4], temperature, n_elem=n_elem, n_e=n_e) == {2: 1.0, 3: 0.0, 4: 0.0}


def test_lte_boltzmann_weights_do_not_change_at_other_temperatures() -> None:
    # the special case for an energy of zero must not change one bit of a weight at a temperature where the
    # expression worked. SpencerFanoSolver uses the same weights for the level populations.
    adata = at.atomic.get_levels(pynonthermal.DATADIR / "artis_files", quiet=True)
    for row in adata.iter_rows(named=True):
        levels = row["levels"]
        for temperature in (1e-308, 1e-300, 1.0, 100.0, 3000.0, 6000.0, 12345.678, 1e5, 1e7, 1e300):
            weights_expression = (
                levels.select(pl.col("g") * (-pl.col("energy_ev") / K_B / temperature).exp())
                .to_series()
                .to_numpy()
                .astype(np.float64)
            )
            weights = pynonthermal.ionbalance._get_lte_boltzmann_weights(
                levels, temperature, row["Z"], row["ion_stage"]
            )
            assert np.array_equal(weights, weights_expression)

    # a table with a bad level still raises the error
    levels_bad = pl.DataFrame({"g": [1.0, 3.0], "energy_ev": [0.0, math.nan]})
    with pytest.raises(ValueError, match="give no valid LTE populations"):
        pynonthermal.ionbalance._get_lte_boltzmann_weights(levels_bad, 6000.0, 8, 1)
    levels_bad = pl.DataFrame({"g": [-1.0, 3.0], "energy_ev": [0.0, 1.0]})
    with pytest.raises(ValueError, match="give no valid LTE populations"):
        pynonthermal.ionbalance._get_lte_boltzmann_weights(levels_bad, 6000.0, 8, 1)
    levels_bad = pl.DataFrame({"g": [math.nan, 3.0], "energy_ev": [0.0, 1.0]})
    with pytest.raises(ValueError, match="give no valid LTE populations"):
        pynonthermal.ionbalance._get_lte_boltzmann_weights(levels_bad, 6000.0, 8, 1)


def test_saha_ion_fractions_reject_a_partition_function_above_the_range() -> None:
    # float() raises an OverflowError for an int or a Fraction above the range of a float. That error names
    # no argument, so the function gives the error of a partition function that is inf.
    above_the_range: tuple[Any, ...] = (10**400, Fraction(10**400))
    for partfunc in above_the_range:
        with pytest.raises(ValueError, match="the partition function of Z=1 ion_stage 1 must be greater than zero"):
            pynonthermal.ionbalance.get_saha_ion_fractions(1, [1, 2], 6000.0, n_e=1e10, partfuncs={1: partfunc, 2: 1.0})


def test_ion_fractions_reject_an_n_e_outside_the_range() -> None:
    # the functions take the logarithm of n_e. Fraction(1, 10**400) is greater than zero, but it is 0.0 as a
    # float, and math.log() of 0.0 raises an error that names no argument. Decimal("1e400") is finite, but it
    # is inf as a float. Its logarithm is inf, which gave a fraction of 0.0 and no error.
    ionbalance = pynonthermal.ionbalance
    outside_the_range: tuple[Any, ...] = (
        Fraction(1, 10**400),
        Decimal("1e-400"),
        Decimal("1e400"),
        Fraction(10**400),
    )
    for n_e in outside_the_range:
        with pytest.raises(ValueError, match="n_e must be greater than zero and finite as a double precision"):
            ionbalance.get_ion_fractions([1e300], n_e)
        with pytest.raises(ValueError, match="n_e must be greater than zero and finite as a double precision"):
            ionbalance.get_ion_fractions_cuts([[1e300]], n_e)
    # the check of n_e still runs before the check of the coefficients
    with pytest.raises(ValueError, match="n_e must be greater than zero"):
        ionbalance.get_ion_fractions([-1.0], Fraction(1, 10**400))  # ty: ignore[invalid-argument-type]

    # math.log() takes an int above the range of double precision, so 10**400 stays a valid n_e. The ratio
    # of the two stages is 1e300 / 1e400.
    for fractions in (
        ionbalance.get_ion_fractions([1e300], 10**400),
        ionbalance.get_ion_fractions_cuts([[1e300]], 10**400),
    ):
        assert fractions[0] == 1.0
        assert math.isclose(fractions[1], 1e-100, rel_tol=1e-10)
