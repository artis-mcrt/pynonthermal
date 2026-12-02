"""Check N(E) for an excitation or an autoionisation with a threshold between two middle energies of the grid."""

import numpy as np
import pytest

import pynonthermal


def _get_n_e_below_threshold(npts: int, autoionisation: bool) -> float:
    sf = pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=101, npts=npts)
    # a step of the cross section at the threshold of 10 eV
    xs_vec = np.where(sf.engrid_mid >= 10.0, 1e-16, 0.0)
    if autoionisation:
        # Na I must keep only 5.1 eV, so the 10 eV threshold gives no warning about the energy of the ion
        sf.add_ionisation_channel(11, 1, 1e8, 10.0, xs_vec, autoionisation=True)
    else:
        sf.add_excitation(1, 1, 1e8, xs_vec, 10.0)
    sf.override_n_e(100.0)
    sf.solve(deposition_ev_per_s_per_cm3=1e8)
    return sf.calculate_N_e(0.1)


@pytest.mark.parametrize("autoionisation", [False, True])
def test_n_e_interpolates_the_product_across_a_threshold(autoionisation: bool) -> None:
    # The electron of N(0.1 eV) comes from 10.1 eV, between the middle energies 9.5 eV and 10.5 eV of
    # the 101-point grid. On that grid, y at 9.5 eV is about 300 times larger than y at 10.5 eV. An
    # interpolation of y and of the cross section one by one gave 1.835e7 on the 101-point grid.
    n_e_coarse = _get_n_e_below_threshold(101, autoionisation)
    n_e_fine = _get_n_e_below_threshold(801, autoionisation)
    n_e_finer = _get_n_e_below_threshold(1601, autoionisation)

    # N(0.1 eV) is approximately inversely proportional to the width of the source. The source spreads
    # over ceil(npts / 30) grid intervals, so its width changes with npts. A 9601-point grid gives
    # 3.009e5. The 801-point grid is about 1 % below that value, mostly because its source is wider.
    assert n_e_fine == pytest.approx(3.009e5, rel=0.02)
    # the 801-point grid and the 1601-point grid have the same width of the source (3.375 eV)
    assert n_e_finer == pytest.approx(n_e_fine, rel=2e-3)
    # On the coarse grid, 10.1 eV is between the threshold and the next middle energy, so N(E) is too
    # small. Only this grid has the threshold in the interval of 10.1 eV, so only this grid shows the
    # error of the old interpolation.
    assert 0.4 * n_e_finer < n_e_coarse < n_e_finer
