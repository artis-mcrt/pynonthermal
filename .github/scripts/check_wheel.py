"""Check the data and results of an installed wheel outside the source directory."""  # noqa: INP001

import math

import pynonthermal

sf = pynonthermal.SpencerFanoSolver()
sf.set_temperature(6000.0)
sf.add_element(Z=8, ion_densities={2: 1e8}, excitation=True)
sf.solve(deposition_ev_per_s_per_cm3=1e8)

# A positive excitation fraction shows that the wheel contains the excitation data.
fractions = (sf.get_frac_heating(), sf.get_frac_ionisation_tot(), sf.get_frac_excitation_tot())
assert all(fraction > 0.0 for fraction in fractions)
# The energy sum is one to rounding on each grid, also with an error in the data of one channel. Thus the
# energy sum does not show an error in the data of the wheel. It shows an error of the solver, for example a
# difference between the data of the matrix and the data of the analysis.
frac_sum = sf.get_frac_sum()
assert math.isclose(frac_sum, 1.0, abs_tol=1e-9), f"energy sum {frac_sum!r}"
# The reference excitation fraction is for the default grid of 4096 points. A grid of 200 points gives
# approximately 0.0954, which is outside the tolerance. A grid of 1024 points gives a value within the
# tolerance. Thus the check does not find each change of the grid.
frac_excitation = sf.get_frac_excitation_tot()
assert math.isclose(frac_excitation, 0.093245, rel_tol=1e-3), f"excitation fraction {frac_excitation!r}"

# The chained comparisons also reject nan.
assert 0.0 < sf.get_ionisation_ratecoeff(8, 2) < math.inf
assert all(0.0 <= sf.get_excitation_ratecoeff(8, 2, key) < math.inf for key in sf.excitationlists[(8, 2)])

# The wheel contains the Auger data of the built-in channels.
sf = pynonthermal.SpencerFanoSolver(use_km1993_auger=True)
sf.add_element(Z=26, ion_densities={2: 1e5})
sf.solve(deposition_ev_per_s_per_cm3=1e3)
frac_sum = sf.get_frac_sum()
assert math.isclose(frac_sum, 1.0, abs_tol=1e-9), f"energy sum {frac_sum!r}"
# The reference rate coefficient for two ejected electrons is for the default grid. A grid of 200 points gives
# approximately 1.125e-5 s^-1, which is outside the tolerance.
ratecoeff_two_electrons = sf.get_ionisation_ratecoeff(26, 2, n_ejected=2)
assert math.isclose(ratecoeff_two_electrons, 1.1334e-5, rel_tol=1e-3), f"rate coefficient {ratecoeff_two_electrons!r}"
