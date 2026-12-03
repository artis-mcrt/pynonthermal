"""Check N(E) for an excitation or an autoionisation with a threshold between two middle energies of the grid."""

import math

import numpy as np
import numpy.typing as npt
import pytest

import pynonthermal

N_ION = 1e8
DEPOSITION = 1e8
THRESHOLD_EV = 10.0


def _add_channel(sf: pynonthermal.SpencerFanoSolver, xs_vec: npt.NDArray[np.float64], autoionisation: bool) -> None:
    if autoionisation:
        # Na I must keep only 5.1 eV, so the 10 eV threshold gives no warning about the energy of the ion
        sf.add_ionisation_channel(11, 1, N_ION, THRESHOLD_EV, xs_vec, autoionisation=True)
    else:
        sf.add_excitation(1, 1, N_ION, xs_vec, THRESHOLD_EV)


@pytest.mark.parametrize("autoionisation", [False, True])
@pytest.mark.parametrize("npts", [102, 203, 809])
def test_n_e_just_above_a_threshold_agrees_with_the_source(npts: int, autoionisation: bool) -> None:
    # Each electron loses 10 eV at each excitation. The free electron density is low, so the loss to the
    # free electrons is only 0.05 %. An electron at 0.1 eV thus started at 100.1 eV, in the energy range
    # of the source. N(0.1 eV) is then the rate of the source electrons for each eV of that range. With
    # emax_ev at 102 eV, the energy of 100.1 eV is also away from the two ends of that range.
    with pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=102, npts=npts) as sf:
        # a step of the cross section at the threshold
        _add_channel(sf, np.where(sf.engrid_mid >= THRESHOLD_EV, 1e-16, 0.0), autoionisation)
        sf.override_n_e(100.0)
        sf.solve(deposition_ev_per_s_per_cm3=DEPOSITION)

        # the source spreads over ceil(npts / 30) grid intervals
        source_width_ev = math.ceil(npts / 30) * float(sf.deltaen)
        expected = DEPOSITION / sf.E_init_ev / source_width_ev
        # On the grids of 102 and 203 points, 10.1 eV is between the threshold and the next middle energy.
        # An interpolation of y and of the cross section one by one gave 74 and 34 times the expected
        # value there. An interpolation of the product from the zero below the threshold gave 60 % and
        # 70 % of it. On the grid of 809 points, the two middle energies around 10.1 eV are above the threshold.
        assert sf.calculate_N_e(0.1) == pytest.approx(expected, rel=2e-3)


@pytest.mark.parametrize("autoionisation", [False, True])
@pytest.mark.parametrize("xs_start_ev", [THRESHOLD_EV, 11.2])
def test_n_e_interpolates_the_product_above_the_energy_loss(xs_start_ev: float, autoionisation: bool) -> None:
    # The electron of N(1 eV) comes from 11 eV. The two middle energies around it (10.5 eV and 11.5 eV)
    # are above the energy loss of 10 eV, so the product of y and the cross section has a linear
    # interpolation. If the cross section starts at 11.2 eV, its zero at 10.5 eV is a value of the cross
    # section. The rule for the zero below the energy loss gave 2 times the interpolated value there.
    with pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=102, npts=102) as sf:
        xs_vec = np.where(sf.engrid_mid >= xs_start_ev, 1e-15 / sf.engrid_mid, 0.0)
        _add_channel(sf, xs_vec, autoionisation)
        sf.override_n_e(1e8)
        sf.solve(deposition_ev_per_s_per_cm3=DEPOSITION)

        arr_product = sf.yvec * xs_vec
        # The product changes between the two energies, so the test detects a value with no interpolation.
        assert abs(arr_product[10] - arr_product[9]) > 5e-3 * arr_product[10]
        expected = N_ION * float(np.interp(11.0, sf.engrid_mid, arr_product))
        assert sf.calculate_N_e(1.0) == pytest.approx(expected, rel=1e-9)
