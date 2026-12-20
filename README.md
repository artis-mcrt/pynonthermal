# pynonthermal
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.10673892.svg)](https://doi.org/10.5281/zenodo.10673892)
[![PyPI - Version](https://img.shields.io/pypi/v/pynonthermal)](https://pypi.org/project/pynonthermal)
[![License](https://img.shields.io/github/license/artis-mcrt/pynonthermal)](https://github.com/artis-mcrt/pynonthermal/blob/main/LICENSE)
[![Supported Python versions](https://img.shields.io/pypi/pyversions/pynonthermal)](https://pypi.org/project/pynonthermal/)
[![Build and test](https://github.com/artis-mcrt/pynonthermal/actions/workflows/pytest.yml/badge.svg)](https://github.com/artis-mcrt/pynonthermal/actions/workflows/pytest.yml)

pynonthermal is a Python solver for the Spencer-Fano equation. The equation describes the energy distribution of the non-thermal (fast) electrons that slow down in a plasma. Radioactive decay in supernova ejecta makes high-energy leptons: Compton, photoelectric, and pair-production electrons and positrons. A partially ionised gas takes their energy through three channels:

- Coulomb heating of the free thermal electrons;
- collisional ionisation;
- collisional excitation of bound states.

The solver uses the ion number densities and the deposition rate to calculate the following quantities.

- The **degradation spectrum** y(E) of the non-thermal electrons.
- The **energy fractions** for heating, ionisation, and excitation, with the contribution of each ion to ionisation and excitation.
- The **non-thermal rate coefficients** for ionisation of each ion and excitation of each bound-bound transition. Plasma models use these coefficients outside local thermodynamic equilibrium (non-LTE).

These quantities are important in models of the late-time spectra and light curves of Type Ia and core-collapse supernovae, where non-thermal ionisation can dominate over photoionisation. The solver follows the method of [Kozma and Fransson (1992, ApJ, 390, 602–621, doi:10.1086/171311)](https://ui.adsabs.harvard.edu/abs/1992ApJ...390..602K/abstract) (see [Method background](#method-background) for details and further references). It includes the atomic data that it needs: ionisation cross sections for a wide range of ions, and level and transition data for bound-bound excitation.

## Contents
- [Installation](#installation)
- [Quick start](#quick-start)
- [Usage guide](#usage-guide)
- [Where the ion populations come from](#where-the-ion-populations-come-from)
- [Complete example: pure-oxygen plasma](#complete-example-pure-oxygen-plasma)
- [Units and conventions](#units-and-conventions)
- [Built-in atomic data](#built-in-atomic-data)
- [Method background](#method-background)
- [Cross-section datasets](#cross-section-datasets)
- [Advanced usage: custom cross sections](#advanced-usage-custom-cross-sections)
- [Citing pynonthermal](#citing-pynonthermal)
- [License](#license)

## Installation

The package requires Python 3.13 or later. Install the release with pip.

```sh
python -m pip install pynonthermal
```

For development, install the project with [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/artis-mcrt/pynonthermal.git
cd pynonthermal
uv sync --frozen
uv run --frozen prek install
```

Run the tests from the project directory.

```sh
uv run --frozen pytest
```

## Quick start

Make a solver, add the elements of the gas, solve, then read the results:

<!-- test -->
```python
import pynonthermal

with pynonthermal.SpencerFanoSolver() as sf:
    # O II (ion_stage=2, i.e. charge +1) at a number density of 1e8 cm^-3
    sf.add_element(Z=8, ion_densities={2: 1.0e8})

    sf.solve(deposition_ev_per_s_per_cm3=1.0e8)  # the rate of energy deposition per volume

    print("heating fraction:", sf.get_frac_heating())
    print("ionisation fraction:", sf.get_frac_ionisation_tot())
    print("excitation fraction:", sf.get_frac_excitation_tot())
    print("sum of fractions:", sf.get_frac_sum())
    print("ionisation rate coeff [s^-1]:", sf.get_ionisation_ratecoeff(Z=8, ion_stage=2))
    print(sf.get_ion_results())  # a table of the results with one row for each ion
```

The solver is a builder. Each call adds ions, ionisation channels, or excitations to the matrix, and `solve()`
solves it. The `with` block is optional. It has no effect on the solver, and `sf` stays
available after the block.

The [quickstart notebook](https://github.com/artis-mcrt/pynonthermal/blob/main/quickstart.ipynb) contains a fuller worked example. Binder can run it:
[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/artis-mcrt/pynonthermal/HEAD?filepath=quickstart.ipynb)

## Usage guide

### 1. Make the solver

<!-- test -->
```python
import pynonthermal

sf = pynonthermal.SpencerFanoSolver(emin_ev=0.1, emax_ev=16000.0, npts=4096)
```

- `emin_ev` and `emax_ev` set the first and last points of `sf.engrid` in electronvolts (eV).
  The defaults are 0.1 eV and 16 keV. An electron that falls below `emin_ev` gives its remaining energy to heating.
  Each ionisation potential must be at least `emin_ev`.
  The [oxygen example](#complete-example-pure-oxygen-plasma) uses an upper limit of 3000 eV.

  The Coulomb logarithm must stay positive at `emin_ev`. This limits the free electron density
  to about `7e16` cm^-3 at 0.1 eV and `7e19` cm^-3 at 1 eV.

  The built-in channels of Fe I to Fe XIV hold only their n=3 and n=4 shells.
  If the inner shells of iron are important, add them with `add_ionisation_channel()`.
- `npts`: the number of energy grid points (default `4096`). More points cost memory and time. To check
  `npts`, compare the fractions with those of a finer grid. The sum of the fractions (`get_frac_sum()`)
  is one to rounding on each grid, also on a grid that is too coarse, so it does not show convergence.
  Each grid point `sf.engrid[j]` starts a grid interval of the width `sf.deltaen`. The solver takes the
  loss function and each cross section of the interval at its middle, `sf.engrid_mid[j]`. For a
  direct ionisation, the solver also integrates the cross section from the potential to the next grid point.
- `verbose`: print the setup, each added ionisation channel, and a per-ion, per-shell breakdown.
- `use_ar1985`: use the original Arnaud and Rothenflug (1985, A&AS, 60, 425–457) ionisation cross sections
  (see [Cross-section datasets](#cross-section-datasets)).
- `heating_only_approximation`: leave the excitation and ionisation loss terms out of the matrix and solve
  with the heating loss alone. The rates still follow from that approximate solution, so the fractions do
  not sum to one. The equation is then diagonal, so the solver keeps no matrix: `sf.sfmatrix` is a
  read-only view of one zero. The storage of the matrix depends on the option, so
  `sf.heating_only_approximation` is read-only.
- `lotz_a_cm2_ev2`: the constant of the Lotz formula for the shells without a fitted cross section
  (default `1.33e-14`, the Axelrod value; see [Cross-section datasets](#cross-section-datasets)).
- `use_km1993_auger`: give the built-in channels the Auger data of Kaastra and Mewe (1993, A&AS, 97,
  443–482), as ARTIS does (default `False`; see
  [Auger electrons of the built-in channels](#auger-electrons-of-the-built-in-channels)).
- `max_auger_electrons`: the largest number of Auger electrons of one ionisation with
  `use_km1993_auger` (default `2`, the ARTIS value).

### 2. Set the temperature and the atomic data

<!-- test: continue -->
```python
sf.set_temperature(temperature=6000)  # K, for the LTE populations of the excitation levels
sf.set_atomic_data(use_collstrengths=True, maxnlevelslower=5, maxnlevelsupper=250)
```

The solver has one temperature. Set it before any excitation with LTE level populations; it is not
needed otherwise.

`set_atomic_data()` chooses the level data for the excitations and how to build their cross sections.
`adata_polars` takes your own level/transition table in the format of `artistools.atomic.get_levels()`
with `get_transitions=True` and `derived_transitions_columns=["epsilon_trans_ev", "lower_g", "upper_g"]`;
the other options default to the ARTIS values (collision strengths where available, and transitions from
the lowest 5 levels up to the lowest 250). Without this call the solver uses the internal database with
those defaults.

With `use_collstrengths=False`, the solver excludes forbidden transitions from the level data.
The solver also excludes transitions whose cross section is zero at every energy grid point.
Excluded transitions have no key in `excitationlists`.

### 3. Add the elements

<!-- test: continue -->
```python
sf.add_element(Z=8, n_elem=1.0e10, ion_fractions={1: 0.99, 2: 0.01}, excitation=True)
sf.add_element(Z=26, n_elem=1.0e9, recomb_ratecoeffs={2: 1.0e-11, 3: 1.5e-11, 4: 3.0e-11, 5: 6.0e-11})
```

`add_element()` takes:

- `Z`: the atomic number, and `n_elem`: the number density of the element in cm^-3, summed over its ion
  stages. Every rule needs `n_elem` except `ion_densities`, which gives the densities themselves.
- the population rule: exactly one of `ion_densities`, `ion_fractions`, or `recomb_ratecoeffs` —
  see [the next section](#where-the-ion-populations-come-from).
- `excitation`: also add the bound-bound excitations of every ion stage that has level data, with LTE
  level populations at the temperature of the solver. This option does not change the ionisation
  channels. A stage gets the built-in ionisation cross sections unless `builtin_channels` is `False`
  or its density is exactly zero.
- `builtin_channels`: set it to `False` to leave the built-in ionisation cross sections out and give
  every channel yourself (see [custom cross sections](#advanced-usage-custom-cross-sections)).

To add one ion at a time instead, call `add_ionisation(Z, ion_stage, n_ion)` for the built-in shells of
that ion, and `add_ion_excitation(Z, ion_stage, n_ion)` for its bound-bound excitations with LTE level
populations. Both take `n_ion=None` for an ion whose population the solver already holds.

### 4. Solve

By default, the solver calculates the free electron density from the charges and populations of its ions.
If other elements also supply electrons, give the total free electron density before `solve()`.
The example below includes electrons from outside the oxygen and iron populations.

<!-- test: continue -->
```python
sf.override_n_e(n_e=2.0e9)  # Total free electron density in cm^-3
```

The specified density applies to every population rule. With `recomb_ratecoeffs`, `solve()` finds the
populations at this density. The solver keeps the specified density until you change it.
Call `sf.override_n_e(None)` to use the ion charges again.

If you change the density after a solve, call `solve()` again.
With fixed ion populations, a call with the same density keeps the solution.
With `recomb_ratecoeffs`, a change between a specified density and charge neutrality also requires a new solve.
The `override_n_e` argument of `solve()` is deprecated. The
[iron notebook](https://github.com/artis-mcrt/pynonthermal/blob/main/fe_ionbalance_sn1a.ipynb) shows
what a given density does to a balance.

Call `solve()` with the energy deposition rate per unit volume.

<!-- test: continue -->
```python
sf.solve(deposition_ev_per_s_per_cm3=1.0e8)
```

- `deposition_ev_per_s_per_cm3`: the rate of energy deposition per volume in eV s^-1 cm^-3 (positive and
  finite). With fixed populations the energy *fractions* do not depend on it and the *rate coefficients*
  scale linearly with it; with `recomb_ratecoeffs` the populations depend on it too.
- `balance_tol`: the relative tolerance of the ionisation rate coefficients of an element with
  `recomb_ratecoeffs` (default `1e-4`).

### 5. Read the results

The solver gives the total heating fraction. For ionisation and excitation, it also gives the share of each ion.

<!-- test: continue -->
```python
Z, ion_stage = 8, 2  # O II
sf.get_frac_heating()  # to heating of the thermal electrons
sf.get_frac_ionisation_tot()  # to ionisation, over all ions
sf.get_frac_excitation_tot()  # to excitation, over all ions
sf.get_frac_sum()  # the sum; 1.0 to rounding, also on a grid that is too coarse (see npts above)
sf.get_frac_ionisation_ion(Z, ion_stage)  # one ion's share
sf.get_frac_excitation_ion(Z, ion_stage)
```

Use the same ion to read its population and rate coefficients.

<!-- test: continue -->
```python
sf.get_ion_fractions(Z)  # {ion_stage: fraction of the element}
sf.ionpopdict  # {(Z, ion_stage): number density [cm^-3]}, a read-only view
sf.ionpopdict.copy()  # a dict that you can change or pickle
sf.get_n_e()  # free (thermal) electron density [cm^-3]
sf.get_n_e_nt()  # non-thermal electron density [cm^-3]
sf.get_n_ion_tot()  # total nuclei [cm^-3]
sf.balance_iterations  # iterations that a recomb_ratecoeffs balance took

sf.get_ionisation_ratecoeff(Z, ion_stage)  # [s^-1]
transitionkey = (0, 8)  # From the ground level to the eighth excited level of O II
sf.get_excitation_ratecoeff(Z, ion_stage, transitionkey)  # [s^-1]
sf.excitationlists[(Z, ion_stage)]  # the transitions of that ion, keyed by transition key
sf.get_eff_ionpot(Z, ion_stage)  # effective ionisation potential [eV]
```

`sf.get_ion_results()` gives the per-ion results in one polars DataFrame, with one row for each ion.
The columns are `Z`, `ion_stage`, `n_ion`, `frac_ionisation`, `frac_excitation`,
`ionisation_ratecoeff`, and `eff_ionpot_ev`.

Multiply `get_ionisation_ratecoeff()` by the ion number density for ionisations per second per cm^3, and
`get_excitation_ratecoeff()` by the lower level's population density for excitations per second per cm^3.
For the excitations of `add_element(excitation=True)` and of `add_ion_excitation()` the key is
`(lower_level_index, upper_level_index)`, for example `(0, 8)`.

Each value of `excitationlists[(Z, ion_stage)]` is a `pynonthermal.ExcitationTransition`, which holds
the lower level population `levelnumberdensity` in cm^-3, the cross sections `xs_vec` in cm^2 on
`sf.engrid_mid`, and the transition energy `epsilon_trans_ev` in eV.

The solution itself is `sf.yvec` over `sf.engrid_mid`, both read-only arrays: `sf.yvec[j]` is the solution
at the middle of the grid interval that starts at `sf.engrid[j]`. The grid interval of the last value starts at
`emax_ev`. No electron has an energy above `emax_ev`, so `sf.yvec[-1]` is zero. With `verbose=True` the
solver prints the per-ion and per-shell breakdown as it analyses the solution.

For a plot of your own, three arrays on `sf.engrid_mid` give the share of the deposited energy per unit
electron energy, in eV^-1:

<!-- test: continue -->
```python
sf.get_d_etaheating_by_d_en_vec()  # to heating, without the energy that thermalises below emin_ev
sf.get_d_etaion_by_d_en_vec()  # to ionisation
sf.get_d_etaexcitation_by_d_en_vec()  # to excitation
```

The sum of the ionisation array times `sf.deltaen` is `get_frac_ionisation_tot()`, and the same is
true for excitation. `plot_channels()` draws each array times the energy. The last value of each array is
zero, as `sf.yvec[-1]` is. `plot_yspectrum()` and `plot_channels()` do not plot that value.

### 6. Plot the solution

<!-- test: continue -->
```python
sf.plot_yspectrum()  # degradation spectrum y(E)
sf.plot_channels(xscalelog=True)  # energy going to each channel vs electron energy
sf.plot_spec_channels(outputfilename="channels.pdf")  # both panels in one figure, saved to file
```

Each method shows the figure interactively, or saves it when `outputfilename` is given. The methods
return `None`.

To change a figure before you show or save it, make the figure yourself. Give a Matplotlib `axis` to
`plot_yspectrum()` or `plot_channels()`, or two Axes as `axes` to `plot_spec_channels()`. The method
then draws into your Axes, and it does not show or save the figure:

<!-- test -->
```python
import matplotlib.pyplot as plt
import pynonthermal

with pynonthermal.SpencerFanoSolver() as sf:
    sf.add_element(Z=8, ion_densities={2: 1.0e8})
    sf.solve(deposition_ev_per_s_per_cm3=1.0e8)

    fig, ax = plt.subplots(figsize=(6, 4))
    sf.plot_channels(axis=ax, xscalelog=True)
    ax.set_title("O II at 1e8 cm^-3")
    ax.set_xlim(left=10.0)
    plt.show()  # or fig.savefig("channels.pdf")
```

## Where the ion populations come from

Every `add_element()` call gives exactly one of three rules. A future non-LTE rule will be a fourth
keyword.

### ion_densities

```python
sf.add_element(Z=26, ion_densities={2: 3.0e5, 3: 7.0e5})
```

The number density in cm^-3 of each ion stage, keyed by ion stage. `n_elem` is their sum, so do not
give it as well. This is usually what a plasma code already holds.

### ion_fractions

```python
sf.add_element(Z=26, n_elem=1.0e6, ion_fractions={2: 0.3, 3: 0.7})
```

The same populations as a share of `n_elem`. The fractions must lie between 0 and 1 and sum to one.

### recomb_ratecoeffs

```python
sf.add_element(Z=8, n_elem=1.0e10, recomb_ratecoeffs={2: 3.0e-13, 3: 3.0e-12, 4: 1.0e-11})
```

The recombination rate coefficients in cm^3 s^-1, keyed by the ion stage that recombines. For each
pair of adjacent stages `i` and `i+1` the balance is `n_i Gamma_i = n_{i+1} n_e alpha_{i+1}`, where
`Gamma_i` is the non-thermal ionisation rate coefficient of stage `i` from the Spencer-Fano solution
and `alpha_{i+1}` is the coefficient you give. The chain runs from one below the lowest key to the
highest key, so the example is O I to O IV.

A channel that removes more than one electron (see [Multiple ionisation](#multiple-ionisation)) jumps
over stages. Then the balance holds for each cut between two adjacent stages `j` and `j+1`. At each
cut, the ionisations from all stages `i <= j` that cross the cut equal `n_{j+1} n_e alpha_{j+1}`.
Recombination is always from one stage to the stage below it.

A coefficient outside `1e-16` to `1e-8` cm^3 s^-1 gives a warning
(`RECOMB_RATECOEFF_MIN_WARN` and `RECOMB_RATECOEFF_MAX_WARN`). The published radiative and
dielectronic fits stay inside that range, so a value outside it is nearly always a unit error. A
coefficient in m^3 s^-1 is 1e-6 of the same coefficient in cm^3 s^-1. The solver still uses the value.

The solution depends on the ion densities, so `solve()` iterates. It solves the equation, updates the
densities from the balance and the free electron density from charge neutrality, and repeats until the
ionisation rate coefficients agree to `balance_tol`. Typical cases converge in about 5 to 15 iterations.
A `RuntimeError` reports a balance that did not converge within 100. `sf.balance_iterations` says how
many it took. A `ValueError` reports a balance whose free electron density reached the limit of the
loss function at `emin_ev`.

Points to note:

- The balance includes only non-thermal ionisation and the recombination that you give. It does not
  include thermal collisional ionisation, photoionisation, or charge exchange. The ion fractions
  therefore depend on the deposition rate density, unlike the fixed-population case.
- The chain has no stage above its top stage. These ionisations go above the top stage, and thus
  they leave the chain:
  - each ionisation of the top stage;
  - each ionisation of a built-in channel of a lower stage that removes more electrons than the
    number of stages above that stage in the chain.
- The matrix counts the energy loss of each ionisation that leaves the chain. After such an
  ionisation, the ion is in the top stage. A channel of `add_ionisation_channel()` for a lower stage
  must end in a stage of the chain.
- The solver gives a warning if more than 1 % of the ionisations of the element leave the chain.
  This fraction does not estimate the population above the chain. To remove the warning, extend the
  chain until less than 1 % of the ionisations leave it. The warning gives the stage that the chain
  must reach to hold these ionisations. The new top stage also ionises, so a longer chain can give
  the warning again.
- The free electron density comes from charge neutrality, unless `override_n_e()` gives it.

The functions behind the balance are in `pynonthermal.ionbalance`:

- `get_ion_fractions()` and `solve_charge_neutral_n_e_ratios()` for single ionisation;
- `get_ion_fractions_cuts()` and `solve_charge_neutral_n_e_cuts()` for multiple ionisation;
- the general root find `solve_charge_neutral_n_e()`. It takes any charge density function whose
  value divided by the free electron density decreases with that density.

### The Saha equation as a comparison

The Saha equation is not a population rule. It describes a gas whose ionisation is thermal, and a gas
with non-thermal ionisation is not in local thermodynamic equilibrium. It is still a useful comparison,
so `pynonthermal.ionbalance` gives it as a function of its own:

<!-- test -->
```python
import pynonthermal

fractions = pynonthermal.ionbalance.get_saha_ion_fractions(
    Z=26, ion_stages=[1, 2, 3, 4, 5], temperature=6000.0, n_elem=1.0e6
)
```

This needs no Spencer-Fano solution. For each pair of adjacent stages,
`n_{i+1} n_e / n_i = 2 (U_{i+1} / U_i) (2 pi m_e k_B T / h^2)^(3/2) exp(-chi_i / (k_B T))`, with the
ionisation potentials `chi_i` from the NIST table. `n_elem` gives the charge-neutral free electron
density of that element alone; `n_e` instead fixes it, for the comparison at the density of a
solution. The partition functions `U_i` come from the LTE level populations of the level data; the
built-in data covers He, O, and Fe. For other elements give them as `partfuncs={ion_stage: U, ...}`,
or supply a level table in `adata_polars`. The bare nucleus (`ion_stage = Z + 1`) has a partition
function of 1. `get_saha_factor()` gives one pair's ratio coefficient by itself.

At a low temperature, a ratio coefficient is below the range of double precision, and
`get_saha_factor()` gives 0.0. `get_saha_ion_fractions()` uses the logarithm of each coefficient, so
it gives each fraction that is in the range. For example, with `partfuncs={1: 2.0}`, the coefficient
of hydrogen at 150 K is about 5.75e-439. The ionised fraction at `n_elem=1.0e10` is then 7.58e-225.

The [iron notebook](https://github.com/artis-mcrt/pynonthermal/blob/main/fe_ionbalance_sn1a.ipynb) is a worked example. It gives the ion fractions of iron in the core of a Type Ia supernova at 250 days. The 56Co decay gives the deposition rate. The notebook also compares the result with the Saha equation, and it shows the change from 150 to 400 days.

## Complete example: pure-oxygen plasma

This example compares the energy channels in a pure-oxygen plasma with the lower panel of Figure 2.
The authors label that panel `dη/dE`.
The example uses the same electron fraction (0.01) and upper energy limit (3 keV) with the atomic data in pynonthermal.
The authors define `E₀` as the lowest excitation or ionisation energy. This example sets the lower grid limit to 1 eV.
[C. Kozma and C. Fransson (1992), “Gamma-Ray Deposition and Nonthermal Excitation in Supernovae”, *The Astrophysical Journal*, 390, 602–621, DOI 10.1086/171311](https://doi.org/10.1086/171311)

<!-- test -->
```python
import pynonthermal

n_e = 1e8  # free electron density [cm^-3]
x_e = 1e-2  # ionisation fraction n_OII / (n_OI + n_OII)
n_oxygen = n_e / x_e

with pynonthermal.SpencerFanoSolver(emin_ev=1, emax_ev=3000, npts=4096, verbose=True) as sf:
    sf.set_temperature(temperature=6000)  # Level populations in local thermodynamic equilibrium at 6000 K
    sf.add_element(Z=8, n_elem=n_oxygen, ion_fractions={1: 1 - x_e, 2: x_e}, excitation=True)

    # With fixed ion densities, the deposition rate sets the scale of the rates. The energy fractions stay constant.
    sf.solve(deposition_ev_per_s_per_cm3=2950.49 * n_oxygen)

    sf.plot_channels(xscalelog=True)
```

The plot shows `E dη/dE`, the contribution of each channel per logarithmic energy interval.
The solver uses one scale for all curves and sets the largest peak to one.
The heating curve shows the contribution above `emin_ev`. The total heating fraction also includes energy that thermalises below this limit.
Read the energy fractions with `get_frac_heating()`, `get_frac_ionisation_tot()`, and `get_frac_excitation_tot()`.

![Normalised energy deposition per logarithmic energy interval for a pure-oxygen plasma](https://raw.githubusercontent.com/artis-mcrt/pynonthermal/main/docs/oxygen_channels.svg)

## Units and conventions

- Energies are in eV.
- Number densities are in cm^-3.
- Cross sections are in cm^2.
- `ion_stage = charge + 1` (for example, Fe I has `ion_stage=1`, Fe II has `ion_stage=2`).
- `deposition_ev_per_s_per_cm3` is in eV s^-1 cm^-3.
- `get_ionisation_ratecoeff()` and `get_excitation_ratecoeff()` both return rates in s^-1.
- The `recomb_ratecoeffs` of `add_element()` are in cm^3 s^-1, keyed by the ion stage that recombines.

## Built-in atomic data

The package includes this atomic data:

| Data | Ions | Source |
| --- | --- | --- |
| Ionisation cross sections from fits | all ion stages of H, He, C, N, O, Ne, Na, Mg, Al, Si, S, Ar, Ca, Fe, and Ni; Co I to Co III | Arnaud and Rothenflug (1985, A&AS, 60, 425–457); for Fe, Arnaud and Raymond (1992, ApJ, 398, 394–406, doi:10.1086/171864) |
| Ionisation cross sections from the Lotz formula | every other ion with at least one electron up to Z = 100, and some ions of Z = 101 to 108 | Axelrod (1980, PhD thesis, University of California, Santa Cruz), with the subshell energies of Lotz (1970, J. Opt. Soc. Am., 60, 206–210, doi:10.1364/JOSA.60.000206) |
| Ionisation potentials | the ground states of all ions up to Z = 100, and some ions of Z = 101 to 110 | the NIST Atomic Spectra Database |
| Levels and transitions, for excitation and for the Saha partition functions | He I to He II, O I to O IV, and Fe I to Fe V | the CMFGEN atomic data compilation |

[Cross-section datasets](#cross-section-datasets) gives more information about the ionisation data.
For an ion that has no level data, give the excitations with `add_excitation()`, or give a level
table to `set_atomic_data()`. The error of `add_element(excitation=True)` lists the ions that have
level data.

The package has no data for [excitation autoionisation](#excitation-autoionisation). The level data of
O IV has [levels above the ionisation limit](#levels-above-the-ionisation-limit-in-a-level-table), and
the solver treats the transitions to them as excitation.

## Method background

The numerical solver is similar to the Spencer-Fano implementation in the [ARTIS](https://github.com/artis-mcrt/artis) radiative transfer code ([Shingles et al. (2020, MNRAS, 492, 2029–2043, doi:10.1093/mnras/stz3412)](https://ui.adsabs.harvard.edu/abs/2020MNRAS.492.2029S/abstract)). That code is an independent implementation of [Kozma and Fransson (1992, ApJ, 390, 602–621, doi:10.1086/171311)](https://ui.adsabs.harvard.edu/abs/1992ApJ...390..602K/abstract), based on the electron slowing-down equation of [Spencer and Fano (1954, Phys. Rev., 93, 1172–1181, doi:10.1103/PhysRev.93.1172)](https://ui.adsabs.harvard.edu/abs/1954PhRv...93.1172S/abstract). [CMFGEN](https://sites.pitt.edu/~hillier/web/CMFGEN.htm) uses a similar approach.

The solver discretises the integral form of the Kozma and Fransson degradation equation (their equation 7) on a uniform energy grid as an upper-triangular matrix equation. It solves that equation by back-substitution from the highest energy downward. The `SpencerFanoSolver` class docstring maps each term of the equation to the method that implements it, and the code comments cite the specific Kozma and Fransson equations at each site. The secondary-electron energy distribution follows [Opal, Peterson and Beaty (1971, J. Chem. Phys., 55, 4100–4106, doi:10.1063/1.1676707)](https://ui.adsabs.harvard.edu/abs/1971JChPh..55.4100O/abstract) as Kozma and Fransson applied it. The energy loss rate to the thermal electrons uses their Coulomb-logarithm prescription, after [Schunk and Hays (1971, Planet. Space Sci., 19, 113–117, doi:10.1016/0032-0633(71)90071-7)](https://ui.adsabs.harvard.edu/abs/1971P%26SS...19..113S/abstract).

The internal level and transition data, which `add_ion_excitation()` uses, come from the CMFGEN atomic data compilation (see the source data files for references). The solver computes the excitation cross sections from the tabulated collision strengths ([Li, Hillier and Dessart 2012, MNRAS, 426, 1671–1686, doi:10.1111/j.1365-2966.2012.21198.x, equation 11](https://doi.org/10.1111/j.1365-2966.2012.21198.x)). For a permitted transition without a collision strength, it uses the oscillator strength with the approximation of [van Regemorter (1962, ApJ, 136, 906–915, doi:10.1086/147445)](https://ui.adsabs.harvard.edu/abs/1962ApJ...136..906V/abstract) and the g-bar factor of [Mewe (1972, A&A, 20, 215–221)](https://ui.adsabs.harvard.edu/abs/1972A%26A....20..215M/abstract), as [Shingles et al. (2020, MNRAS, 492, 2029–2043, doi:10.1093/mnras/stz3412)](https://ui.adsabs.harvard.edu/abs/2020MNRAS.492.2029S/abstract) describes in section 2.5.

## Cross-section datasets

The ionisation cross sections of H, He, C, N, O, Ne, Na, Mg, Al, Si, S, Ar, Ca, Fe, and Ni use the shell-resolved analytical fits of [Arnaud and Rothenflug (1985, A&AS, 60, 425–457)](https://ui.adsabs.harvard.edu/abs/1985A%26AS...60..425A/abstract), with the updates to Fe of [Arnaud and Raymond (1992, ApJ, 398, 394–406, doi:10.1086/171864)](https://ui.adsabs.harvard.edu/abs/1992ApJ...398..394A/abstract). The fits of Co have no published source: they lie between the fits of Fe and Ni. For every other element and any other ion without a fit, the solver uses the approximation of [Axelrod (1980, PhD thesis, University of California, Santa Cruz, equation 3.38)](https://ui.adsabs.harvard.edu/abs/1980PhDT.........1A/abstract). That is the high-energy limit of the formula of [Lotz (1967, Z. Phys., 206, 205–211, doi:10.1007/BF01325928)](https://doi.org/10.1007/BF01325928) with relativistic corrections, with the subshell binding energies of [Lotz (1970, J. Opt. Soc. Am., 60, 206–210, doi:10.1364/JOSA.60.000206)](https://doi.org/10.1364/JOSA.60.000206).

`use_ar1985=True` selects the original Arnaud and Rothenflug (1985, A&AS, 60, 425–457) compilation without the Fe updates, for a comparison with older published results.

The Lotz formula has one constant, A in sigma = A q ln(E / P) / (E P). The solver takes it as `lotz_a_cm2_ev2` (in cm^2 eV^2). The default of `1.33e-14` is the value of Axelrod (1980). Lotz (1967, Z. Phys., 206, 205–211) gives `4.5e-14` for most shells, available as `pynonthermal.axelrod.LOTZ_A_CM2_EV2_LOTZ1967`. The fits of Arnaud and Rothenflug (1985) agree with the Lotz value at high energy. The default is therefore a factor of about 3 below both. The solver gives a `pynonthermal.LotzApproximationWarning` when it adds a Lotz channel, so that the ions that depend on this constant are visible. Filter on that class to silence the warning.

### Auger electrons of the built-in channels

By default, each built-in channel removes one electron, and the ion keeps all of the potential of the
subshell. An ionisation of an inner subshell leaves a hole, and the ion then emits Auger electrons.
`use_km1993_auger=True` includes these electrons with the method of ARTIS
([Shingles et al. 2020, MNRAS, 492, 2029–2043, doi:10.1093/mnras/stz3412](https://ui.adsabs.harvard.edu/abs/2020MNRAS.492.2029S/abstract)).
The data come from table 2 of
[Kaastra and Mewe (1993, A&AS, 97, 443–482)](https://ui.adsabs.harvard.edu/abs/1993A%26AS...97..443K/abstract),
which holds the K, L, and M shells (to 3p) of the ions from Be to Zn. `pynonthermal.collion.read_auger_data()`
gives the data of each subshell. The option is off by default, so the results without it do not change.

For each subshell with a fitted cross section and Auger data, the option does these things:

- It adds one electron to the source term for each ionisation (equation 8 of Shingles et al. 2020). The
  electron has the mean total energy of the Auger electrons of the subshell. That mean does not
  include the energy that fluorescence photons remove. It is a mean over all ionisations of the
  subshell, also those that emit no Auger electron.
- It counts only the energy that the ion keeps as ionisation energy. That energy is the potential of the
  subshell less the mean Auger energy. The Auger electron returns the remainder to the plasma, so the
  heating fraction increases.
- It divides the cross section of the subshell between channels with `n_ejected = 1 + a`, with the
  probability of `a` Auger electrons. Thus `get_ionisation_ratecoeff(Z, ion_stage, n_ejected=2)` gives
  the rate coefficient of the ionisations that remove two electrons, and the ionisation balance of
  `add_element()` sends those ions two stages up. The total cross section of the subshell does not change.

`max_auger_electrons` is the largest `a`. The probabilities of the higher numbers go to it. The default
of `2` is the `NT_MAX_AUGER_ELECTRONS` of ARTIS. A shell that uses the Lotz formula has no Auger data.

In an ionisation balance, an ionisation that goes above the top stage of the chain puts its ion in the
top stage, as in ARTIS. The channel keeps its `n_ejected`. Thus the balance does not change the value
that `get_ionisation_ratecoeff()` gives for each `n_ejected`.

<!-- test -->
```python
import pynonthermal

with pynonthermal.SpencerFanoSolver(use_km1993_auger=True) as sf:
    sf.add_element(Z=26, ion_densities={1: 1e3, 2: 5e4, 3: 4e4})
    sf.solve(deposition_ev_per_s_per_cm3=1e3)
    print(f"heating fraction {sf.get_frac_heating():.3f}")
    for n_ejected in (1, 2, 3):
        ratecoeff = sf.get_ionisation_ratecoeff(Z=26, ion_stage=2, n_ejected=n_ejected)
        print(f"Fe II, {n_ejected} electron(s) removed: {ratecoeff:.2e} /s")
```

The solver has one difference from the ARTIS versions before
[artis-mcrt/artis#813](https://github.com/artis-mcrt/artis/pull/813). Those versions give the full source
to each grid energy below the mean Auger energy, so the Auger electron gets the energy of the next grid
point above it. pynonthermal gives a weight to the last of these grid energies, so the electron gets its
true energy and the energy fractions sum to one. With the old ARTIS rule, the energy fractions of an
iron-rich plasma sum to as much as 1.005 on the default grid. ARTIS then sets the heating fraction to one
minus the other two fractions.

The option applies only to the built-in channels. A channel of `add_ionisation_channel()` keeps its own
Auger electrons (see [Multiple ionisation](#multiple-ionisation)). Do not add a custom channel for the
Auger decay of a subshell that has Auger data here. If you do, the solver counts those events two times.
An [excitation autoionisation](#excitation-autoionisation) is a different process, so it has no overlap
with the option.

## Advanced usage: custom cross sections

Give a cross section as a function of an array of energies in eV that returns cross sections in cm^2
(the type `pynonthermal.CrossSectionFunc`). The solver calls it on its own grid, and between the grid
points where it needs to, so the plasma does not depend on the energy grid of the solution. The solver
also accepts an array at every energy of `sf.engrid_mid`, the middle of each grid interval. Then the
plasma is tied to that grid, and the solver can only interpolate between the points.

A custom cross section follows the same path through the solver as a built-in one, so the matrix, the
energy fractions, and the rate coefficients stay consistent.

<!-- test -->
```python
import numpy as np
import pynonthermal

# a tabulated ionisation cross section, for example from a calculation. It is zero at and below
# the threshold of 35 eV.
my_en_ev = np.array([35.0, 50.0, 100.0, 300.0, 1000.0, 16000.0])
my_xs_cm2 = np.array([0.0, 2.0e-18, 4.0e-18, 3.0e-18, 1.5e-18, 2.0e-19])


def my_ionisation_xs(en_ev):
    return np.interp(en_ev, my_en_ev, my_xs_cm2, left=0.0, right=0.0)


def my_excitation_xs(en_ev):
    # zero below the transition energy of 20 eV
    return np.where(en_ev >= 20.0, 1.0e-17 * 20.0 / en_ev, 0.0)


with pynonthermal.SpencerFanoSolver() as sf:
    sf.add_element(Z=8, ion_densities={2: 1.0e8})
    # this keeps the built-in shells and adds one channel; builtin_channels=False replaces them
    sf.add_ionisation_channel(Z=8, ion_stage=2, n_ion=None, ionpot_ev=35.0, xs_vec=my_ionisation_xs, channelkey="mine")
    sf.add_excitation(
        Z=8,
        ion_stage=2,
        levelnumberdensity=None,
        xs_vec=my_excitation_xs,
        epsilon_trans_ev=20.0,
        transitionkey=(0, 3),
        levelpopfrac=0.9,
    )
    sf.solve(deposition_ev_per_s_per_cm3=1.0e8)
    print(f"O II ionisation rate coefficient {sf.get_ionisation_ratecoeff(Z=8, ion_stage=2):.2e} /s")
    print(f"excitation rate coefficient {sf.get_excitation_ratecoeff(Z=8, ion_stage=2, transitionkey=(0, 3)):.2e} /s")
```

`add_ionisation_channel()` takes:

- `Z` and `ion_stage`: the ion that the channel ionises, and `n_ion`: its number density in cm^-3, or
  `None` for an ion whose population the solver already holds.
- `ionpot_ev`: the ionisation potential in eV, or the excitation energy of the autoionising level of an
  autoionisation channel. It must lie between `emin_ev` and `emax_ev`. The cross section of a
  direct-ionisation channel must be zero at and below it. A channel need not be a subshell of the
  built-in table; a total ionisation cross section for the ion works too. A direct ionisation must have
  its potential below `sf.engrid[-2]`, the start of the last interval below `emax_ev`. If not, the solver
  gives a `ValueError`, because the channel has no cross section in that interval, and no electron is
  above `emax_ev`.
- `xs_vec`: the cross section, non-negative and finite.
- `channelkey`: any key that is unique within the ion, for the verbose output.
- `n_ejected`, `level_energy_ev`, `auger_electron_energy_ev`, and `autoionisation`: the options of the
  three sections below, for [multiple ionisation](#multiple-ionisation), a
  [channel from a metastable level](#channels-from-a-metastable-level), and
  [excitation autoionisation](#excitation-autoionisation).

`add_excitation()` takes:

- `Z`, `ion_stage`, and `levelnumberdensity`: the population of the lower level in cm^-3. Give `None`
  instead, with `levelpopfrac` between 0 and 1, for an ion whose population the solver already holds. The
  level population then follows the ion population, whether it is fixed or comes from a balance.
- `epsilon_trans_ev`: the transition energy in eV. It must be positive and no greater than `emax_ev`,
  since no electron the solver represents could otherwise drive the transition. Transitions below
  `emin_ev` are allowed here. For excitations from the level table, `add_element(excitation=True)` excludes
  transitions below `emin_ev`. The solver counts the energy of electrons that thermalise below this limit as heating.
- `xs_vec`, and `transitionkey`: the key to pass to `get_excitation_ratecoeff()`.

A direct ionisation starts at the first grid point above its potential. The grid interval that contains
the potential is active only above the potential, and its column also holds electrons that cannot ionise.
Thus the solver gives the cross section of that active part to the column of the first grid point above
the potential. It integrates the cross section from the potential to that grid point with 16 values.
Thus the matrix has the cross section of that active part on each grid. Above that grid point, each
column has the cross section at the middle of its grid interval. The solver does not find a feature that
is between two of the 16 values, or between two of the middle energies.

`sf.calculate_N_e()` also integrates over a domain just above the ionisation potential that is narrower
than one grid interval. The solver calls a function at these energies, and it interpolates an array. If
that domain is important for your ion, use `npts` to resolve it. Outside the active part, the energy
fractions use only the values at the middles of the grid intervals.
An [autoionisation channel](#excitation-autoionisation) uses only the values on the grid, as
`add_excitation()` does.

The interval of the last column starts at `emax_ev`, and it has no electrons. Thus a transition of
`add_excitation()` with `epsilon_trans_ev` above `sf.engrid_mid[-2]` has no effect, and the solver gives no
error. Such a transition from the level data can have a key in `excitationlists`, with a rate coefficient
of zero. For a primary energy at or above `sf.engrid_mid[-2]`, `sf.calculate_N_e()` uses the cross section
of the grid at `sf.engrid_mid[-2]`, for a function and for an array.

The solver keeps the Lorentzian secondary-electron distribution of [Kozma and Fransson (1992, ApJ, 390, 602–621, doi:10.1086/171311)](https://ui.adsabs.harvard.edu/abs/1992ApJ...390..602K/abstract) (their equation 4),
whose width comes from `pynonthermal.collion.get_J()`. The matrix fill integrates that distribution
analytically, so its shape is not adjustable. An [excitation autoionisation](#excitation-autoionisation)
channel does not use that distribution.

### Multiple ionisation

A channel of `add_ionisation_channel()` can remove more than one electron. Set `n_ejected` to the
number of electrons that one ionisation removes. The ionisation balance of `add_element()` then sends
the ions of that channel from `ion_stage` to `ion_stage + n_ejected`.

The examples below use a made-up cross section with the shape of the Lotz formula. It is zero at and
below its threshold, as a direct-ionisation channel must be. The two examples of the next sections
continue from this one, with the same `lotz_like_xs`, `nist`, and `recomb`.

<!-- test -->
```python
import numpy as np
import pynonthermal


def lotz_like_xs(threshold_ev, scale_cm2):
    def xs(en_ev):
        u = np.maximum(np.asarray(en_ev, dtype=float) / threshold_ev, 1.0)
        return np.where(u > 1.0, scale_cm2 * np.log(u) / u, 0.0)

    return xs


nist = pynonthermal.collion.get_nist_ionisation_energies_ev()
recomb = {2: 3e-13, 3: 1e-12, 4: 3e-12}
with pynonthermal.SpencerFanoSolver() as sf:
    sf.add_element(Z=38, n_elem=1.0e6, recomb_ratecoeffs=recomb)
    # direct double ionisation of Sr I: the threshold is the sum of the two potentials
    ionpot_ev = nist[(38, 1)] + nist[(38, 2)]
    sf.add_ionisation_channel(
        Z=38,
        ion_stage=1,
        n_ion=None,
        ionpot_ev=ionpot_ev,
        xs_vec=lotz_like_xs(threshold_ev=ionpot_ev, scale_cm2=1e-17),
        channelkey="double",
        n_ejected=2,
    )
    sf.solve(deposition_ev_per_s_per_cm3=1.0)
    print(f"double ionisation rate coefficient {sf.get_ionisation_ratecoeff(Z=38, ion_stage=1, n_ejected=2):.2e} /s")
    print(f"Sr III fraction {sf.get_ion_fractions(Z=38)[3]:.3f}")
```

The double ionisation sends Sr I ions straight to Sr III, so the Sr III fraction rises above the value
without the channel.

Give exclusive channels. Do not include the events of a multiple-ionisation channel in a
single-ionisation cross section of the same ion. If you include them, the solver counts those events
two times. The built-in channels all have `n_ejected=1`, unless `use_km1993_auger=True` gives them the
Auger data of [Auger electrons of the built-in channels](#auger-electrons-of-the-built-in-channels).

The energy of the extra electrons comes from energy conservation, so no Auger data is necessary:

- The primary electron loses `ionpot_ev` plus the energy of the first ejected electron. The primary
  electron and the first ejected electron share the energy above `ionpot_ev`, as in a single
  ionisation. The first ejected electron has the Lorentzian distribution (an autoionisation channel is
  the exception, see below).
- By default, the ion keeps the sum of the NIST ground-state potentials from `ion_stage` to
  `ion_stage + n_ejected - 1`. In general, it keeps `ionpot_ev` minus `auger_electron_energy_ev`. The
  ionisation fraction counts only the energy that the ion keeps.
- The solver treats the `n_ejected - 1` extra electrons as Auger electrons. They share the rest of the
  energy equally, and each appears at that one energy, with the source term of equation 8 of Shingles
  et al. (2020, MNRAS, 492, 2029–2043, doi:10.1093/mnras/stz3412). An Auger electron at or below
  `emin_ev` counts as heating.

Two cases are typical:

- Inner-shell ionisation followed by Auger decay: set `ionpot_ev` to the potential of the shell. The
  extra electrons can then have hundreds of eV. This value ignores fluorescence and excited final
  states, so it is an upper limit.
- Direct multiple ionisation: set `ionpot_ev` to the sum of the potentials. There is no Auger decay,
  and the extra electrons appear with zero energy.

The solver compares `ionpot_ev` with the sum of the potentials, less 1 %
(`pynonthermal.collion.MULTIPLE_IONPOT_REL_TOL`). Inside that tolerance, the extra electrons get no
energy, and the ion keeps all of `ionpot_ev`. Below it, the solver gives a `UserWarning` and does the
same. Give `auger_electron_energy_ev` to replace the value from energy conservation, for example a
calculated Auger electron energy. If the value leaves the ion less than the sum of the potentials, less
the same 1 %, the solver gives a `UserWarning` and uses the value. So thresholds from other atomic data,
for example calculated level energies, can differ from NIST. The value is also necessary for an ion that
the NIST data does not have.

### Channels from a metastable level

A channel can start from a metastable level of the ion. Give `level_energy_ev`, the energy of the level
above the ground state. It must be less than the ionisation potential of the ion. The threshold
`ionpot_ev` is then lower than for the ground state. For a multiple ionisation or an autoionisation, the
ion must keep the sum of the NIST potentials less `level_energy_ev`, and the default
`auger_electron_energy_ev` increases by `level_energy_ev`. A single direct ionisation has no such check.
`n_ion` stays the population of the whole ion, as for every channel. The channel rate uses that
population. Scale the cross section by the population fraction of the level.

<!-- test: continue -->
```python
level_energy_ev = 1.8  # a metastable level of Sr I, 1.8 eV above the ground state
level_popfrac = 0.2  # the fraction of the Sr I ions in that level
with pynonthermal.SpencerFanoSolver() as sf:
    sf.add_element(Z=38, n_elem=1.0e6, recomb_ratecoeffs=recomb)
    # double ionisation from the level: the threshold is the ground-state sum less the level energy
    ionpot_ev = nist[(38, 1)] + nist[(38, 2)] - level_energy_ev
    double_xs = lotz_like_xs(threshold_ev=ionpot_ev, scale_cm2=1e-17)
    sf.add_ionisation_channel(
        Z=38,
        ion_stage=1,
        n_ion=None,
        ionpot_ev=ionpot_ev,
        xs_vec=lambda en_ev: level_popfrac * double_xs(en_ev=en_ev),
        channelkey="double_meta",
        n_ejected=2,
        level_energy_ev=level_energy_ev,
    )
    sf.solve(deposition_ev_per_s_per_cm3=1.0)
    print(f"double ionisation rate coefficient {sf.get_ionisation_ratecoeff(Z=38, ion_stage=1, n_ejected=2):.2e} /s")
```

Without `level_energy_ev`, the same call gives a `UserWarning`, because the threshold is below the sum
of the ground-state potentials, and the Auger electron gets zero energy.

### Excitation autoionisation

An excitation autoionisation (EAI) is an excitation to a level above the ionisation limit, which then
autoionises. Such a channel does not give the Lorentzian distribution of secondary electrons. The primary
electron loses exactly the excitation energy, as in `add_excitation()`, and the ion emits an Auger
electron of one energy. Set `autoionisation=True`. Set `ionpot_ev` to the excitation energy of the
autoionising level. The solver sets the cross section below that energy to zero, as
`add_excitation()` does, and it keeps the value at that energy.

pynonthermal has no built-in EAI data. The built-in channels use only the direct-ionisation formula of
each shell (see [Cross-section datasets](#cross-section-datasets)). For an ion with important EAI, add an
autoionisation channel.

EAI and the option `use_km1993_auger` are for different events, so you can use them together:

- In an EAI, the primary electron moves an inner electron to a bound level. The primary electron
  loses the excitation energy, and no electron has the Lorentzian distribution.
- With `use_km1993_auger`, the primary electron removes an inner electron in a direct ionisation.
  The hole then decays. The data of the option are for a hole, so they do not apply to an
  autoionising level of an EAI.

The two treatments also give the energy of the Auger electrons differently. An autoionisation channel
gives each of its `n_ejected` electrons the same share of `auger_electron_energy_ev`, which comes from
energy conservation by default. A built-in channel with the option has one electron with the mean total
Auger energy of the table, for each value of `n_ejected`.

A level above the ionisation limit can also decay by the emission of a photon. Then the ion stays in
the same ion stage. Thus the cross section of the autoionisation channel is the excitation cross
section times the probability of autoionisation. Give the remainder to `add_excitation()`, with
`epsilon_trans_ev` equal to `ionpot_ev`.

<!-- test: continue -->
```python
autoionisation_probability = 0.8  # the probability that the level autoionises, not a measured value
with pynonthermal.SpencerFanoSolver() as sf:
    sf.add_element(Z=38, n_elem=1.0e6, recomb_ratecoeffs=recomb)
    # an excitation cross section of a level of Sr I at 20 eV, which is 14.3 eV above the ionisation
    # limit. Unlike a direct-ionisation cross section, it is not zero at the threshold.
    excitation_xs = np.where(sf.engrid_mid >= 20.0, 1.0e-16 * 20.0 / sf.engrid_mid, 0.0)
    # the Auger electron gets the 14.3 eV, and the ion keeps the 5.7 eV ionisation potential
    sf.add_ionisation_channel(
        Z=38,
        ion_stage=1,
        n_ion=None,
        ionpot_ev=20.0,
        xs_vec=autoionisation_probability * excitation_xs,
        channelkey="eai",
        autoionisation=True,
    )
    # the level emits a photon in the other cases, so these events are an excitation
    sf.add_excitation(
        Z=38,
        ion_stage=1,
        levelnumberdensity=None,
        xs_vec=(1.0 - autoionisation_probability) * excitation_xs,
        epsilon_trans_ev=20.0,
        transitionkey="eai_level_radiative",
        levelpopfrac=1.0,
    )
    sf.solve(deposition_ev_per_s_per_cm3=1.0)
    print(
        f"Sr I ionisation rate coefficient {sf.get_ionisation_ratecoeff(Z=38, ion_stage=1):.2e} /s (built-in shells + eai)"
    )
    print(f"Sr I ionisation fraction {sf.get_frac_ionisation_ion(Z=38, ion_stage=1):.4f}")
```

The example sets `levelpopfrac=1.0`, because the channel and the excitation both start from the ground
state. The channel uses the population of the whole ion, as every channel does.

A direct channel with the same threshold would count all 20 eV as ionisation energy. Its ejected
electron would have the Lorentzian distribution. The autoionisation channel counts only the 5.7 eV that
the ion keeps as ionisation energy. The Auger electron returns the other 14.3 eV to the plasma.

The energy rules follow those of a multiple ionisation:

- All `n_ejected` electrons appear at the energy `auger_electron_energy_ev / n_ejected`, with the source
  term of the Auger electrons in equation 8 of Shingles et al. (2020, MNRAS, 492, 2029–2043,
  doi:10.1093/mnras/stz3412). By default, `auger_electron_energy_ev` is `ionpot_ev` plus
  `level_energy_ev` minus the sum of the NIST potentials from `ion_stage` to `ion_stage + n_ejected - 1`.
  That is the energy of the level above the ionisation limit. Give a value to replace the default. An
  electron at or below `emin_ev` counts as heating.
- The ion keeps `ionpot_ev` minus `auger_electron_energy_ev`, and the ionisation fraction counts only that
  energy.
- The rate coefficient and the ionisation balance count the channel as an ionisation of `n_ejected`
  electrons. `get_ionisation_ratecoeff()` includes it in the total of the ion.

Give an exclusive cross section. Each event of an autoionisation channel must be absent from these
other inputs of the same ion:

- a direct-ionisation channel;
- an `add_excitation()` transition, other than the part that emits a photon;
- the excitations of a level table, from `add_element(excitation=True)` or `add_ion_excitation()`.

Many autoionising levels can share one channel with the sum of their cross sections, or a few channels
with binned excitation energies. The excitation energy of a shared channel must be the lowest one of its
levels, because the cross section must be zero below it. The default Auger electron energy then comes
from that lowest level.

### Levels above the ionisation limit in a level table

A level table can have levels above the ionisation limit. The solver treats each transition to such a
level as an excitation, and it does not compare the level energies with the ionisation potential. With
`verbose=True`, the solver prints the number of these transitions for each ion. The built-in level data
of O IV has such levels, and the default cutoffs of `set_atomic_data()` include transitions to some of
them.

To treat these levels as EAI, give `set_atomic_data()` a level table without the transitions to them.
Then add their cross sections with `add_ionisation_channel(autoionisation=True)` and `add_excitation()`,
as above. The `maxnlevelsupper` cutoff applies to all ions, so it does not remove these levels for one
ion only.

## Citing pynonthermal

If you use pynonthermal, please cite it with the Zenodo DOI [10.5281/zenodo.10673892](https://doi.org/10.5281/zenodo.10673892). This DOI always resolves to the newest version. Please also consider a citation of the papers that describe the method: [Kozma and Fransson (1992, ApJ, 390, 602–621, doi:10.1086/171311)](https://ui.adsabs.harvard.edu/abs/1992ApJ...390..602K/abstract) and [Shingles et al. (2020, MNRAS, 492, 2029–2043, doi:10.1093/mnras/stz3412)](https://ui.adsabs.harvard.edu/abs/2020MNRAS.492.2029S/abstract).

Give the version of pynonthermal that you used. `pynonthermal.__version__` holds it, and the solver
prints it with `verbose=True`. [CITATION.cff](https://github.com/artis-mcrt/pynonthermal/blob/main/CITATION.cff) gives these references in the Citation File
Format, and GitHub shows them under "Cite this repository".

## License

Distributed under the MIT license. See [LICENSE](LICENSE) for details.
