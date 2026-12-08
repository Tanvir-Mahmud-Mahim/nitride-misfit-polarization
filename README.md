# Misfit-line charge and polarization at relaxed nitride interfaces

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)

This repository holds the code, the inputs and the derived data for the paper
**"Relaxed nitride interfaces measure the charge of misfit dislocations,
not the polarization reference"** by T. M. Mahim, R. Rahad,
A. S. M. Mohsin, T. Hasan and M. M. Rahman. The paper itself is not in
this repository.

- Repository: https://github.com/Tanvir-Mahmud-Mahim/nitride-misfit-polarization
- Archived on Zenodo: all versions at https://doi.org/10.5281/zenodo.24297966 (this release is version 1.24.0)
- Companion work (the GaN/AlN hole gas): T. M. Mahim, A. S. M. Mohsin and
  M. M. Rahman, Phys. Rev. B 114, L291304 (2026),
  https://doi.org/10.1103/zn44-nmx8; code at
  https://doi.org/10.5281/zenodo.21791358

No experiment was done for this work. Every experimental number is a
published value, and each is listed with its source in `data/`.

## 1. The idea in one minute

Nitride crystals such as GaN, AlN and AlGaN are electrically polarized. Where
two of them meet, the difference in polarization leaves a sheet of fixed
charge, and that charge pulls in the electrons (or holes) that make
transistors work. Computing it needs a reference crystal, and two references
are in use. They agree when the top layer is stretched to fit the layer below
(a coherent interface). They disagree when the top layer has partly relaxed,
and the disagreement can be larger than 10^13 charges per cm^2
(Wang et al., Appl. Phys. Lett. 124, 263502 (2024)).

A layer relaxes by inserting (or removing) extra rows of atoms, which end at
the interface as lines called misfit dislocations. This work shows that the
two references differ only in the charge they silently assume for those
lines: one assumes each line end is a plain cut through the crystal (a large
charge), the other assumes the lines are neutral. The real charge depends on
how the broken bonds at the line are filled. Electron counting says they are
nearly neutral. Published AlGaN/GaN data (Shen et al. 2000, with the
relaxation measured) show lines carrying about a third of the bare-end
charge, with an error of about 60 percent, and a second, independent series
(Hiroki et al. 2002) loses more electrons on relaxation than neutral lines
could remove. The mobility of the relaxed samples points the same way once each line is
treated exactly as a barrier for the electrons rather than in the Born
approximation (`scripts/run_line_exact.py`): no line can scatter more than a
wall that reflects every electron, bare ends would make the lines almost such
walls, and the 77 K mobility would then fall to 770 to 860 cm^2/Vs instead of
the measured 1108 to 1226, whatever the directions of the lines. The Born
treatment (`scripts/run_line_network_check.py`) overestimates the scattering of
strong lines and made the result depend on the line directions. Screening worked
out without linearizing, so that strong lines empty a strip of the electron sheet,
and the thermal spread of electron energies change these limits little
(`scripts/run_line_nonlinear.py`). Treated exactly, a line that attracts electrons
scatters far less than one that repels them, so in a compressed layer, where bound
charge attracts and trapped electrons repel, the mobility can tell the two apart.
Each dislocation also strains the GaN around it: the strain shifts the conduction
band and polarizes the crystal unevenly. The strain is worked out for hexagonal
GaN (Stroh's method, `src/nmp/stroh.py`, measured elastic constants) and for each
kind of misfit dislocation reported in nitrides (`scripts/run_line_aniso.py`). How
far strain moves the conduction band itself (published values are for the band
gap) was computed with DFT (`scripts/dft_defpot.py`): -1.9 eV per unit strain
along c (-1.0 to -2.9 eV, from where the interface of the polar superlattice is
placed; within 0.04 eV for layers four cells thick) and -3.6 eV in the plane (both signs of strain,
layers four cells thick; -3.1 eV allowing for thicker layers and denser k meshes,
`scripts/dft_defpot_best.py`; one sign with two-cell layers gave -4.9 eV). In relaxed AlGaN/GaN the dislocations are often of
the a + c kind (Floro et al. 2004): their Burgers vector has, besides the
in-plane part that relieves the misfit, a part c along the c axis, which adds no
bare-end charge but strains the GaN strongly. Without any charge these lines
would already limit the 77 K mobility of the relaxed Shen sample to about
3100 cm^2/Vs (pure edge lines about 149000). Much of this strain scattering comes
from within a nanometer of the line, where elasticity is only approximate: cores
spread along the interface over 0.3 or 1 nm (a Lorentzian, as in a Peierls-Nabarro
core) raise it to 5200 or 16000 cm^2/Vs; a Peierls-Nabarro estimate of the core
half-width gives 0.07 to 0.17 nm for the basal and pyramidal glide planes
(`scripts/run_core_width.py`), so 1 nm is generous. Either way the kind of dislocation can
matter more for the mobility of relaxed layers than its charge. Over these cores
the charge of a + c lines is at most 0.45 of the bare-end charge (most likely 0.06
to 0.28; 0.06 to 0.16 for point-like cores), consistent with the estimate from the
electron density. Over all kinds of line (pure edge, split, 60 and 30 degree basal)
the mobility gives 0.06 to 0.60, at most 0.69, and bare ends stay excluded for every
kind and core.
The strain of the GaN under the barriers does not enter: Shen et al. define the relaxation from
the measured lattice constants of both layers, which fixes the misfit the dislocations take up
(`scripts/run_gan_strain.py`; version 1.24.0 had wrongly counted it from the mismatch to a compressed
GaN). What does enter is where the barrier relaxed. The doped Shen barrier holds free electrons from
about 10 nm above the interface, which screen everything above, so the 2DEG feels only the relaxation
next to the interface, while X-ray maps give the average (`scripts/run_depth_profile.py`). With 0.6
instead of 0.78 next to the interface the estimate is 0.58 +- 0.27; with full relaxation there it is
0.13 +- 0.15. Neutral lines leave 16 percent too many electrons even then; bare ends need the barrier
next to the interface relaxed by only 0.44, and the mobility allows them only below 0.48. Misfit dislocations at the
interface relax every height equally (the extra half planes they end run through the whole barrier), so
the two agree when they do the relaxing; Si-driven bending of threading dislocations would push the other
way, and the screening holds with donors 20 to 60 meV deep (`python3 scripts/run_depth_profile.py donors`).
An undoped barrier (Hiroki series) follows the average relaxation instead. Grazing-incidence X-rays on the
relaxed Shen sample (Tan et al., J. Alloys Compd. 397, 231 (2005)) found its top more relaxed than
the rest. Cracks, which usually come first in tensile AlGaN on GaN, open least at the interface; to bring the
relaxation there down to what bare ends need they would have to lie at most 1.5 to 2.2 um apart
(`scripts/run_crack_spacing.py`), easy to see in a microscope. If a share phi of the relaxation came from
cracks, the mobility still excludes bare ends up to phi = 0.39
(`scripts/run_crack_share.py`). The other scattering of the relaxed sample is not measured, but some of it
cannot be avoided: acoustic phonons and the barrier's donors alone limit its 77 K mobility to about 37000
cm^2/Vs. For bare ends to reach 90 percent of the measured 1108, all other scattering would have to be 8 to 9
times weaker than in the strained samples; charged defects scatter more at lower density, and interface
roughness, which weakens most, weakens at most 4.4 times, leaving bare ends at most 970
(`scripts/run_mobility_floor.py`). The Hall densities used as electron densities hold within a few percent:
mirror-like reflection by the line networks gives a Hall factor of 0.993 to 0.997, and a second subband
(8 to 13 percent of the electrons in the model, as Shubnikov-de Haas data on same-recipe samples suggest)
lowers Hall densities by at most 6 percent; together they raise the estimate by at most 0.07 of the bare-end
charge (`scripts/run_hall_check.py`). If the line charge sits on core sites filled at random, the extra scattering
lowers the estimate by at most 0.02 (`scripts/run_line_discrete.py`). The shear
piezoelectric constant e15 that the strain needs was computed with DFT
(`scripts/dft_e15.py`): -0.31 C/m^2 (GaN) and -0.37 C/m^2 (AlN), whose ratio to
the computed shear stiffness matches measured shear coefficients. Under a
compressed film the size of the mobility drop still tells bound charge from
trapped electrons.

The measured charge may be bound to the line cores or carried by electrons
trapped on them. In a layer under tension (AlGaN on GaN) both are negative and
cannot be told apart. In a layer under compression (GaN on AlN) the bound part
changes sign and the trapped part does not, so measuring how the interface
charge of GaN on AlN changes as the GaN relaxes separates the two. The code
gives the expected rates for each case (`scripts/run_prediction.py`). The
test can be made at the same kind of interface as the Shen data: an AlGaN
barrier on a GaN channel thin enough to keep the lattice of AlN is compressed,
as in the series of Elwaradi et al. (2023). In that series the drop of the
mobility is larger than even fully reflecting lines could cause, so it says
nothing about the line charge.

A simpler form of the test needs no polarization constant at all. Every
contribution from polarization, the piezoelectric response and the charge bound
to the cores, changes sign with the mismatch; electrons trapped on the cores do
not. Divide the charge change of a stretched and of a compressed layer of the
same alloy by 2 R |eps_c| and add the two: polarization cancels and only the
trapped charge remains (`scripts/run_prediction.py`, key `odd_even_Al0.30`).

How many electrons could the lines trap? Trapped electrons repel each other, so a
line takes electrons only while its empty states, raised by those already there,
stay below the Fermi level. Next to the electron sheet of the relaxed Shen
sample each trapped electron per nm raises the states by 0.9 to 1.2 eV (linear
screening and the simpler picture of a line that empties a 13 nm strip agree
within 1 percent), so trapping the whole estimated charge needs empty states 0.8
to 1.0 eV below the Fermi level. A gate test follows: if the charge is trapped,
at most 6 to 9 percent of the electrons a gate adds go onto the lines, so the
Hall density follows the gate more slowly than the charge from capacitance;
bound charge gives no such deficit. This share is an upper limit for any spread
of the trap levels in energy (dq/dE = 1/(u + 1/g) <= 1/u; 5 to 9 percent for
spreads up to 0.4 eV), so a deficit shows trapped electrons, while its absence
would not exclude levels that are all full (`scripts/run_trapped_limit.py`).

Relaxations read from densities depend on the line charge. Mondal et al. (Appl.
Phys. Lett. 127, 243505 (2025)) read the relaxation of AlN barriers of 3 to 18
nm on GaN from their 2DEG densities with the layered-hexagonal recipe and no
dislocation term, which is Eq. (2) of the paper with bare ends (their Fig. 4(c)
slope, 7.7e13 cm^-2 per unit relaxation, equals our bare-end slope). The same
densities need 2.1 to 2.2 times more relaxation with neutral lines and 1.6 to
1.7 times more with the Shen charge; X-ray maps of such a series would measure
the line charge (`scripts/run_mondal_relaxation.py`,
`data/mondal2025_fig4b_read.json`).

## 2. What is in this repository

| Path | What it is |
|---|---|
| `src/nmp/polarization.py` | Bound charge of coherent and relaxed interfaces; misfit-line density and charge limits |
| `src/nmp/sp1d.py` | One-dimensional Schroedinger-Poisson solver (quantum 2DEG, classical electrons elsewhere, Fermi-level pinning) |
| `src/nmp/stroh.py` | Strain field of a straight dislocation of any Burgers vector in a hexagonal crystal (Stroh's method), in real space and Fourier transformed along the interface |
| `src/nmp/lines.py` | Scattering of a 2D gas by charged lines in the interface (same kernel as the PRB paper) |
| `src/nmp/materials.py` | Material parameters, each with its published source |
| `src/nmp/qe.py` | Small driver for Quantum ESPRESSO `pw.x` |
| `scripts/dft_relax_bulk.py` | Relaxed AlN and GaN structures (PBEsol) |
| `scripts/dft_polarization.py` | Berry-phase spontaneous polarization, zinc-blende check, piezoelectric and elastic ratios |
| `scripts/dft_slab.py` | Field inside electron-counting slabs, and the dielectric constant from perturbation theory |
| `scripts/dft_slab_thick.py` | Repeats the electron-counting slab test for thicker slabs (eight formula units) and reproduces the four-unit value in a fresh run |
| `scripts/run_elastic_check.py` | How much the line charge moves if C13/C33 changes by 10 percent (the HSE set of Dreyer et al. has no elastic constants, so the PBEsol ratio is used with it) |
| `scripts/run_r_alloy_check.py` | Shift of the Shen relaxation for an Al-content error of 0.01, and change of the bare-end charge from x = 0.22 to 0.3 |
| `scripts/run_shen.py` | Analysis of the AlGaN/GaN series of Shen et al. (2000): line charge from density and from mobility, with sensitivity tests |
| `scripts/run_shen_uncertainty.py` | Joint fit of the calibration and the line charge with error bars, using [labplan](https://doi.org/10.5281/zenodo.22826765) |
| `scripts/run_shen_300K.py` | Tests whether one parallel channel explains the extra 300 K electrons of the Shen series |
| `scripts/run_shen_parallel77.py` | The same channel kept at 77 K: a channel with one mobility at both temperatures fits poorly; one whose mobility falls on cooling fits as well and raises the line charge to at most 0.59 of the bare-end value |
| `scripts/run_shen_rsigma.py` | Error bar of the line charge for relaxation errors of 0, 0.05 and 0.10 (needs labplan) |
| `scripts/run_shen_t75.py` | Lower limit on the line charge from the t = 75 nm Shen sample alone, assuming it is relaxed no more than the t = 100 nm one |
| `scripts/run_shen_donors.py` | Tests the assumption of fully ionized barrier donors in the Shen series (trial donor depths of 20 and 60 meV at 77 K) |
| `scripts/run_hiroki_95nm.py` | Repeats the x = 0.25 Hiroki analysis with the 95 nm thickness quoted in their text instead of the 90 nm plotted |
| `scripts/run_hiroki.py`, `scripts/run_hiroki_map.py` | The independent series of Hiroki et al. (2002): relaxation each line charge needs, and the line charge allowed by their X-ray map |
| `scripts/run_elwaradi.py` | The series of Elwaradi et al. (2023): AlGaN/GaN/AlN on bulk AlN with measured relaxation; the barrier on the 20 nm channel relaxed under compression (misfit lines of the opposite sign); density and mobility tests |
| `scripts/run_jiang.py` | The Shubnikov-de Haas series of Jiang et al. (2001), same design as Shen et al., used as a control |
| `scripts/run_line_exact.py` | Line scattering beyond the Born approximation: each line as a barrier, exact reflection by transfer matrices, random and straight networks; the mobility that bare ends would give and the line charge the mobility allows, for the Shen and Elwaradi samples |
| `scripts/run_line_nonlinear.py` | The exact line scattering with nonlinear (Thomas-Fermi) screening, which empties a strip around strong lines, and with the thermal spread of electron energies; lines that repel and lines that attract electrons |
| `scripts/dft_e15.py` | Shear piezoelectric constant e15 (proper, relaxed ions) and shear stiffness C44 of GaN and AlN from Berry-phase DFT, with symmetry checks and a comparison of d15 = e15/C44 with measured values (about 1 hour on two cores) |
| `scripts/run_line_strain.py` | The strain field of each misfit dislocation (deformation potential and piezoelectric charge, isotropic elasticity) added to its charge in the exact line scattering; checks of the strain transforms and of the piezoelectric potential; mobility limits for the Shen sample over the uncertain constants, and the compressed-film test |
| `scripts/dft_defpot.py` | Absolute deformation potentials of the GaN conduction band (and valence band) from strained/unstrained superlattices and bulk cells (Van de Walle and Martin method), about 2 hours on two cores; options NX, NZ (layer thickness), KXX (k mesh), XBOTH (both signs along x) and CHEAP (30 Ry, for convergence runs) |
| `scripts/dft_defpot_best.py` | Combines the convergence runs into the in-plane value used (both signs, layers up to four cells), with its range |
| `scripts/run_line_aniso.py` | The same with the strain of hexagonal GaN, for each kind of misfit dislocation (pure edge, a + c, split a + c with a stacking fault, 60 and 30 degree basal), and with a direction-dependent dielectric constant; checks against the isotropic field, the Burgers circuit, equilibrium, the closed-form stress of an orthotropic crystal and an FFT |
| `scripts/run_gan_strain.py` | Shows that a compressed GaN under the Shen barriers leaves the estimate unchanged, given how Shen et al. define the relaxation (about 3 minutes per case) |
| `scripts/run_depth_profile.py` | Which part of the barrier the 2DEG feels: free electrons in the doped Shen barrier screen all but the first ~10 nm; refits with the relaxation next to the interface 0.6 to 1; the relaxation bare ends and neutral lines need; with the argument `undoped`, an undoped barrier follows the average relaxation |
| `scripts/run_crack_share.py` | What if part of the measured relaxation came from cracks: the density estimate scales as 1/(1 - phi), and the largest crack share for which the mobility still excludes bare ends |
| `scripts/run_crack_spacing.py` | How closely spaced cracks would have to be to lower the relaxation next to the interface to given values (channel-crack mechanics) |
| `scripts/run_mobility_floor.py` | Scattering the relaxed Shen sample cannot avoid (acoustic phonons, barrier donors, alloy disorder) from the model's electron profile, and how much cleaner than the strained samples it would have to be for bare ends; interface roughness as the mechanism that weakens most at lower density |
| `scripts/run_hall_check.py` | Whether Hall densities are true densities: Hall factor of mirror-reflecting misfit-line networks (Boltzmann equation in a weak magnetic field), the 77 K energy spread, and second-subband electrons from the model, and the resulting shift of the estimate |
| `scripts/run_core_width.py` | Peierls-Nabarro estimate of how wide the dislocation cores are (basal and pyramidal glide planes of GaN) |
| `scripts/run_line_discrete.py` | Upper limit on the extra scattering if the line charge sits on core sites filled at random, and its effect on the mobility estimate |
| `scripts/run_line_network_check.py` | Mobility limits for a straight three-direction misfit network, and for mixed networks with part of the line length in random directions (`--mix`): exact solution of the Boltzmann equation on the Fermi circle, checked against the random-line kernel |
| `scripts/run_shen_spacer.py`, `scripts/run_shen_spacer_local.py` | The spacer series of Shen et al. (their Fig. 3), a supporting check |
| `scripts/run_second_order_check.py` | Size of the second-order terms (exact area dilution, second-order piezoelectricity of Pal et al., Phys. Rev. B 84, 085211 (2011)) |
| `scripts/run_hole_gas.py` | Hole gases at relaxing GaN/AlN: the interface charge that holds the holes at a given relaxation, for each line charge |
| `scripts/run_mondal_relaxation.py` | The AlN/GaN series of Mondal et al. (2025): the relaxation their densities need for each line charge, a check that their recipe is the bare-end case, and the precision an X-ray measurement would give |
| `scripts/run_trapped_limit.py` | How many electrons a misfit line can trap next to the electron sheet (repulsion of trapped electrons, screened by the sheet; checked against an emptied-strip picture), and the share of gate-induced electrons that would go onto the lines |
| `scripts/run_prediction.py` | The relaxed AlGaN/GaN interface, and the change of interface charge with relaxation for bound and for trapped line charge (GaN on AlN, AlN on GaN, AlGaN on GaN) |
| `scripts/wordcount.py` | Length of the Letter by the APS rules |
| `scripts/run_prb_link.py` | What the line charge would mean for the GaN/AlN hole gas of the PRB paper, for randomly oriented lines (kept for reference; no longer used in the paper) |
| `scripts/run_kp_shen_crosscheck.py` | Repeats the main 77 K Shen analysis with the separately written electron solver and interface-charge code of [kpenvelope](https://doi.org/10.5281/zenodo.24889734) 0.41.0 |
| `scripts/run_plan_series.py` | Plans a new thickness series with labplan: the error bar of the line charge for several designs and sample scatters |
| `scripts/run_plan_rejection.py` | The chance that such a series rules out bare ends or neutral lines (labplan noncentral chi-squared, checked against SciPy and against labplan's own fit) |
| `scripts/run_kp_check.py` | Recomputes the hole gas of the PRB paper with [kpenvelope](https://doi.org/10.5281/zenodo.22015269), an independent six-band solver |
| `scripts/make_numbers.py` | Writes every number used in the paper into `paper/numbers.tex` |
| `scripts/figures.py` | The three figures of the Letter (Fig. 1: a sketch of one misfit dislocation and the line charge allowed by each test) and Fig. S1 (Fig. S2, the hole-gas link, is still drawn but no longer used), 1000 dpi, Times-metric font |
| `data/` | Digitized data and copied published values, each with its source |
| `dft/pseudo/` | Pseudopotentials and the `ld1.x` inputs that generate them |
| `dft/dft_runs.tar.gz` | Every DFT input and output file (`tar xzf dft/dft_runs.tar.gz -C dft` restores `dft/runs/`; wave functions and charge densities are not kept) |
| `results/` | All computed results as JSON |
| `tests/` | Automatic checks (`pytest`) |

## 3. Installation

Python 3.10 or newer:

```
pip install -r requirements.txt
pytest -q
```

The DFT part needs Quantum ESPRESSO 6.7 (`pw.x`, `ph.x`, `pp.x`,
`average.x`, `ld1.x`) and MPI. On Ubuntu 24.04 the packaged `pw.x` 6.7 aborts
with a false buffer-overflow report; `dft/snprintf_shim.c` is a small library,
loaded with `LD_PRELOAD`, that avoids it (build instructions in the file).
The pseudopotentials can be regenerated with `ld1.x < dft/pseudo/ld1_X.in`.

## 4. Reproducing the paper

```
bash scripts/run_all_dft.sh        # about 12 hours on two cores (the GaN slab alone takes about 4)
python3 scripts/dft_slab_thick.py AlN:4 AlN:8   # slab thickness check, about 50 minutes on two cores
python3 scripts/run_shen.py        # about 1 hour
python3 scripts/run_shen_uncertainty.py   # about 1 hour (needs labplan)
python3 scripts/run_shen_uncertainty.py hse   # the same with the HSE constants, about 15 minutes
python3 scripts/run_shen_300K.py   # a few minutes
python3 scripts/run_hiroki.py      # about 30 minutes
python3 scripts/run_hiroki_map.py
python3 scripts/run_elwaradi.py    # about 2 hours (python3 scripts/run_elwaradi.py quick: one case)
python3 scripts/run_jiang.py       # about 10 minutes
python3 scripts/run_shen_spacer.py  # about 20 minutes
python3 scripts/run_shen_spacer_local.py   # about 20 minutes
python3 scripts/run_line_network_check.py && python3 scripts/run_line_network_check.py --shen
python3 scripts/run_line_network_check.py --mix   # about 30 minutes
python3 scripts/run_line_exact.py   # about 10 minutes
python3 scripts/run_line_nonlinear.py   # about 8 minutes
python3 scripts/dft_e15.py   # about 1 hour (Quantum ESPRESSO)
python3 scripts/run_line_strain.py   # about 15 minutes
python3 scripts/dft_defpot.py   # about 2 hours (Quantum ESPRESSO)
# convergence runs (about 11 hours on two cores), then the value used
NX=3 ONLY=xx python3 scripts/dft_defpot.py   # production settings, three-cell layers
CHEAP=1 ONLY=zz python3 scripts/dft_defpot.py
CHEAP=1 NZ=4 ONLY=zz python3 scripts/dft_defpot.py
CHEAP=1 ONLY=xx KXX=1,2,3 python3 scripts/dft_defpot.py
CHEAP=1 ONLY=xx KXX=2,3,4 python3 scripts/dft_defpot.py
CHEAP=1 ONLY=xx KXX=1,2,3 XBOTH=1 python3 scripts/dft_defpot.py
CHEAP=1 ONLY=xx KXX=1,2,3 NX=4 python3 scripts/dft_defpot.py
CHEAP=1 ONLY=xx KXX=1,2,3 NX=4 XBOTH=1 python3 scripts/dft_defpot.py
python3 scripts/dft_defpot_best.py
python3 scripts/run_line_aniso.py   # about 90 minutes
python3 scripts/run_core_width.py
python3 scripts/run_crack_share.py
python3 scripts/run_crack_spacing.py
python3 scripts/run_mobility_floor.py   # about 1 minute
python3 scripts/run_hall_check.py   # under a minute
python3 scripts/run_gan_strain.py   # about 12 minutes
python3 scripts/run_depth_profile.py   # about 15 minutes
python3 scripts/run_depth_profile.py undoped
python3 scripts/run_depth_profile.py donors
python3 scripts/run_line_discrete.py
python3 scripts/run_shen_donors.py   # about 10 minutes
python3 scripts/run_shen_t75.py   # about 15 minutes
python3 scripts/run_shen_rsigma.py   # about 10 minutes (needs labplan)
python3 scripts/run_elastic_check.py
python3 scripts/run_r_alloy_check.py
python3 scripts/run_hiroki_95nm.py   # about 10 minutes
python3 scripts/run_second_order_check.py
python3 scripts/run_prediction.py
python3 scripts/run_trapped_limit.py
python3 scripts/run_mondal_relaxation.py
python3 scripts/run_hole_gas.py
python3 scripts/run_prb_link.py
python3 scripts/run_kp_check.py    # about 10 minutes (needs kpenvelope)
python3 scripts/run_kp_shen_crosscheck.py   # about 1 minute (needs kpenvelope)
python3 scripts/run_plan_series.py   # about 15 minutes (needs labplan)
python3 scripts/run_plan_rejection.py   # about 40 minutes (needs labplan >= 0.8)
python3 scripts/run_shen_parallel77.py   # about 25 minutes
python3 scripts/make_numbers.py
python3 scripts/figures.py
```

All results are already in `results/`, so `make_numbers.py` and
`figures.py` run in seconds without redoing anything. `labplan` and
`kpenvelope` are installed with `pip install labplan kpenvelope` (versions
0.10.0 and 0.41.0 were used; with 0.6.0 and 0.38.0 every earlier result is the
same to the last digit). `scripts/make_numbers.py` writes `paper/numbers.tex`
and `paper/supp_tables.tex` (the numbers and tables quoted in the paper), and
`scripts/figures.py` writes `figures/`; Fig. 2 needs the slab potential
profiles, so unpack `dft/dft_runs.tar.gz` first.

## 5. Where the numbers come from

- Shen, Someya and Arakawa, Appl. Phys. Lett. 76, 2746 (2000),
  https://doi.org/10.1063/1.126463: the AlGaN/GaN densities and mobilities,
  read from their Fig. 2 (`data/shen2000_fig2_digitized.json`, with the
  method), and the structure, doping and relaxation from their text. Their
  Fig. 3, the spacer series, is in `data/shen2000_fig3_digitized.json`.
- Hiroki, Maeda and Kobayashi, J. Cryst. Growth 237-239, 956 (2002),
  https://doi.org/10.1016/S0022-0248(01)02020-6: densities of AlGaN/GaN
  barriers of increasing thickness (Figs. 2 and 3) and the X-ray map of
  Fig. 4 (`data/hiroki2002_digitized.json`, with the method).
- Elwaradi et al., J. Appl. Phys. 133, 145705 (2023),
  https://doi.org/10.1063/5.0147048: relaxation, density and mobility of
  their Tables I and II (`data/elwaradi2023_tables.json`, copied without
  change from the author version in HAL, hal-04086494).
- Jiang et al., Appl. Phys. Lett. 79, 374 (2001),
  https://doi.org/10.1063/1.1386620: subband densities and quantum mobilities
  of their Table I (`data/jiang2001_table1.json`, copied without change).
- Dreyer et al., Phys. Rev. X 6, 021038 (2016),
  https://doi.org/10.1103/PhysRevX.6.021038: hybrid-functional constants used
  as a sensitivity test (`data/dreyer2016_constants.json`).
- Vurgaftman and Meyer, J. Appl. Phys. 94, 3675 (2003),
  https://doi.org/10.1063/1.1600519, and Ambacher et al., J. Appl. Phys. 87,
  334 (2000), https://doi.org/10.1063/1.371866: lattice constants, band gaps,
  masses, dielectric constants and band offset (`src/nmp/materials.py`).
- Floro et al., J. Appl. Phys. 96, 7087 (2004),
  https://doi.org/10.1063/1.1812361: shape of the misfit network in
  AlGaN/GaN (long straight lines along three directions), used for the
  network mobility check.
- Pal et al., Phys. Rev. B 84, 085211 (2011),
  https://doi.org/10.1103/PhysRevB.84.085211: second-order piezoelectric
  coefficients of their Table I (in `scripts/run_second_order_check.py`).
- Mahim, Mohsin and Rahman, Phys. Rev. B 114, L291304 (2026): the line
  scattering fitted to the GaN/AlN hole gas (`data/prb2026_misfit_fit.json`,
  copied from its archived results), and its self-consistent hole
  distribution (`data/prb2026_well_profile.json`).

## 6. How to cite

Please cite the paper; the code is archived on Zenodo (see `CITATION.cff`).

## 7. License and contact

Apache License 2.0 (see `LICENSE`). Copyright 2026 Tanvir M. Mahim.
Contact: Tanvir M. Mahim, BRAC University, tanvir.mahim@bracu.ac.bd.
