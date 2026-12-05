"""Check the data and results of an installed wheel outside the source directory."""  # noqa: INP001

import math

import pynonthermal

sf = pynonthermal.SpencerFanoSolver()
sf.set_temperature(6000.0)
sf.add_element(Z=8, ion_densities={2: 1e8}, excitation=True)
sf.solve(deposition_ev_per_s_per_cm3=1e8)

# A positive excitation fraction shows that the wheel contains the excitation data.
fractions = (sf.get_frac_heating(), sf.get_frac_ionisation_tot(), sf.get_frac_excitation_tot())
assert all(fraction > 0.0 for fraction in fractions), f"fractions {fractions!r}"
# The energy sum is one to rounding on each grid, also with an error in the data of one channel. Thus the
# energy sum does not show an error in the data of the wheel. It shows an error of the solver, for example a
# difference between the data of the matrix and the data of the analysis.
frac_sum = sf.get_frac_sum()
assert math.isclose(frac_sum, 1.0, abs_tol=1e-9), f"energy sum of the oxygen model {frac_sum!r}"
# The reference excitation fraction is for the default grid of 4096 points. A grid of 200 points gives
# approximately 0.0954, which is not in the tolerance. A grid of 1024 points gives a value in the tolerance.
# Thus this check finds only some changes of the grid.
frac_excitation = sf.get_frac_excitation_tot()
assert math.isclose(frac_excitation, 0.093245, rel_tol=1e-3), f"excitation fraction {frac_excitation!r}"

# The chained comparisons also reject nan.
ratecoeff_ionisation = sf.get_ionisation_ratecoeff(8, 2)
assert 0.0 < ratecoeff_ionisation < math.inf, f"ionisation rate coefficient {ratecoeff_ionisation!r}"
# The message gives only the rate coefficients that the check rejects, because the ion has many transitions.
ratecoeffs_excitation = {key: sf.get_excitation_ratecoeff(8, 2, key) for key in sf.excitationlists[(8, 2)]}
rejected = {key: ratecoeff for key, ratecoeff in ratecoeffs_excitation.items() if not 0.0 <= ratecoeff < math.inf}
assert not rejected, f"excitation rate coefficients {rejected!r}"

# The wheel contains the Auger data of the built-in channels.
sf = pynonthermal.SpencerFanoSolver(use_km1993_auger=True)
sf.add_element(Z=26, ion_densities={2: 1e5})
sf.solve(deposition_ev_per_s_per_cm3=1e3)
frac_sum = sf.get_frac_sum()
assert math.isclose(frac_sum, 1.0, abs_tol=1e-9), f"energy sum of the iron model {frac_sum!r}"
# The two reference values are for the default grid. An error in the probabilities of the Auger data changes the
# rate coefficient for two ejected electrons. An error in the energies of the Auger data changes the ionisation
# fraction, and it does not change the rate coefficient.
#
# A grid of 200 points gives approximately 1.125e-5 s^-1 and 0.1950, which are not in the tolerance. A grid of
# 1024 points gives a rate coefficient in the tolerance and an ionisation fraction of approximately 0.1976,
# which is not in the tolerance.
ratecoeff_two_electrons = sf.get_ionisation_ratecoeff(26, 2, n_ejected=2)
assert math.isclose(ratecoeff_two_electrons, 1.1334e-5, rel_tol=1e-3), f"rate coefficient {ratecoeff_two_electrons!r}"
frac_ionisation = sf.get_frac_ionisation_tot()
assert math.isclose(frac_ionisation, 0.19806, rel_tol=1e-3), f"ionisation fraction {frac_ionisation!r}"
