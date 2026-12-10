# Changelog

## 1.32.1 (2026-12)

Author list updated. The README now lists the authors of the paper as T. M. Mahim, R. Rahad,
A. S. M. Mohsin and M. M. Rahman. No change to code, data or results.

## 1.32.0 (2026-12)

Two closing checks and clearer wording.

- Temperature and polarization. The 300 K analysis assumes the polarization does not change with
  temperature. Measured pyroelectric coefficients are a few uC/(m^2 K) (about 3 for AlN on SiC, Gavrilov et al.,
  Tech. Phys. Lett. 44, 709 (2018)); even a 10 uC/(m^2 K) difference between AlN and GaN would change the
  Al0.22Ga0.78N/GaN interface charge between 300 and 77 K by only 3e11 cm^-2, a twelfth of the smallest density
  change in the Hall data (3.9e12). The extra 300 K electrons therefore need a parallel channel, as assumed.
  New numbers PyroMax, PyroObsLo, PyroRatio in scripts/make_numbers.py; new test.
- The undoped Hiroki barriers feel the average relaxation, so their bound on the line charge (0.16 to 0.97 of
  the bare-end charge at the edge of the X-ray map) holds wherever the barrier relaxed. The Letter now says so.
- Letter and Supplemental Material: several captions and sentences shortened for clarity.
- Tests: 61.

## 1.31.0 (2026-12)

Are the Hall densities true densities?

- New `scripts/run_hall_check.py` (results in `results/hall_check.json`). The density estimate takes the
  Hall densities of Shen et al. as electron densities. Three effects could bias them, and each is now computed:
  - Misfit lines reflect electrons like mirrors, so their scattering depends on direction. The Boltzmann
    equation on the Fermi circle (as in `run_line_network_check.py`) with a weak magnetic field, fully
    reflecting lines in three equal, three unequal or two families, and the strained samples' other
    scattering gives a Hall factor of 0.993 to 0.997 (exactly 1 for one family and for isotropic scattering,
    both checked; 0.979 to 0.994 with lines alone).
  - The 77 K energy spread with full reflection (rate growing with speed) adds 0.004.
  - A second subband: the model puts 8 (relaxed) to 13 percent (strained) of the electrons there, roughly as
    the Shubnikov-de Haas data of Jiang et al. (APL 79, 374 (2001); same recipe) show (15 to 16 percent at
    1.1 to 1.2e13 cm^-2, none resolved at 1.0e13). With a second-subband mobility 0.3 to 1 times the first
    (their quantum mobilities differ by 0.3 to 1.1 times), Hall densities fall 0 to 6 percent below the totals.
  - Together, with the strained samples calibrating the model, the estimate rises by 0 to 0.07 of the bare-end
    charge, well within its error of 0.20.
- Letter: one clause on this next to the estimate; the sentence on trapped electrons shortened.
  Supplemental Material: new paragraph in Sec. S11; a few sentences shortened.
- New numbers HallFacLo, HallFacHi, HallThermal, SubRel, SubStrLo, SubStrHi, SubBiasMax, HallShiftLo, HallShiftHi.
- Tests: 60.

## 1.30.0 (2026-12)

The other scattering of the relaxed Shen sample, bounded from physics.

- New `scripts/run_mobility_floor.py` (results in `results/mobility_floor.json`). For each Shen sample the
  model is solved at the measured 77 K density, and the electron profile and the donors not screened by the
  barrier's own electrons are used to compute the scattering every sample must have: acoustic phonons
  (deformation potential 8.3 eV, piezoelectric coupling left out) and the barrier's donors limit the relaxed
  sample to about 37000 cm^2/Vs; alloy disorder (0.5 to 1 eV) changes this little. Check: the same floor lies far
  above the strained samples' measured 2711 to 3019, and its acoustic part agrees with the Fang-Howard
  formula (new test).
- For bare ends to reach 90 percent of the 1108 measured, all scattering beyond this floor would have to be 8 to
  9 times weaker in the relaxed sample than in its strained siblings. Charged defects scatter more at lower
  density; interface roughness weakens most, by at most 4.4 times (correlation lengths 0.5 to 5 nm, field of
  the electrons alone, which makes the drop as large as it can be), and alloy disorder 2.4 to 3.4 times. Even if
  all of it were roughness, bare ends would allow at most 970 cm^2/Vs, 13 percent below the value measured,
  just beyond the spread of similar samples. The mobility argument against bare ends thus no longer rests on
  the unmeasured background alone, though its margin stays modest.
- Letter: the mobility paragraph states this; several sentences shortened for clarity. Supplemental
  Material: new paragraph in Sec. S10; script and file names moved out of the text (the README lists the
  script behind each result); a wrong figure reference in the Hiroki section corrected (Fig. 3(b), not 3(c)).
- New numbers FloorMuK, FloorBareHi, CleanLo, CleanHi, RoughDropMax, BareBestMu, BareBestBelow.
- Tests: 59.

## 1.29.0 (2026-12)

Wording and one caution.

- Fig. 3(d): the curve for the Shen charge held in the dislocation cores is labeled "Shen, bound" (was
  "Shen, fixed"), matching the text, which speaks of bound charge and trapped electrons.
- How finely the mobility can be read: nominally similar samples of the Shen series differ by up to about
  10 percent at 77 K (the four strained samples span 2711 to 3019 cm^2/Vs, and the thinner 75 nm sample has
  1016 against 1108 for the 100 nm one), so mobility differences smaller than that carry no weight. New
  number MuSeventyFive in scripts/make_numbers.py; the Supplemental Material says this next to the
  bare-end mobility.
- Letter: a few sentences reworded for clarity (the strain term of the H recipe, the difference found by
  Wang et al., the abstract's last claim).

## 1.28.0 (2026-12)

How much the mobility argument leans on the other scattering of the relaxed sample.

- Fully reflecting bare-end lines by themselves, with no other scattering at all, hold the 77 K mobility of
  the relaxed Shen sample to 530 to 1070 cm^2/Vs over the kinds of dislocation, at or below the 1108 to
  1226 measured. So bare ends leave almost no room for the other scattering that keeps the strained samples
  at 2710 to 3020. That other scattering depends on the electron density and on how far the donors are:
  strained samples of the spacer series with 10 to 30 nm spacers and 0.80 to 0.89 x 10^13 cm^-2 reach 3990
  to 4510 (data/shen2000_fig3_digitized.json); for the relaxed sample it is not measured. The Letter and
  Supplemental Material now say this plainly (new numbers LinesBareLo/Hi, StrainedMuLo/Hi, SpacerMuLo/Hi,
  SpacerNLo/Hi in scripts/make_numbers.py).
- Text: a few method details moved out of the Letter or shortened (pseudopotential library, the graphene
  analogy of sign-dependent scattering, the PBE gap comparison) to keep 6 and 10 pages.

## 1.27.0 (2026-12)

How closely cracks would have to be spaced to change the conclusion.

- Tensile AlGaN on c-plane GaN usually cracks before misfit dislocations form (Hearne et al. 2000; Almeter
  et al., J. Appl. Phys. 139, 085302 (2026)). A crack running down to the interface opens most at the top
  and not at all at its tip, so cracks relax the barrier next to the interface, which the 2DEG feels, least.
- `scripts/run_crack_spacing.py` (new, `results/crack_spacing.json`): with the channel-crack result for a
  film and substrate of equal stiffness, parallel cracks a distance H apart in a film of thickness h relieve
  2 (1 + nu) l tanh(H / 2l) / H of the mismatch, l = 1.98 h (Xia and Hutchinson, J. Mech. Phys. Solids 48,
  1107 (2000); its isolated-crack limit agrees with Z = 1.976 of Mei, Pang and Huang, Int. J. Fract. 148,
  331 (2008)). For the 103 nm Shen barrier, lowering the relaxation next to the interface to the 0.44 that
  bare ends need takes cracks at most 1.5 um apart (one direction) to 2.2 um (three directions); the
  mobility limit for bare ends (0.48) takes 1.7 to 2.5 um, and 0.6 takes 2.9 to 4.3 um. The dislocation
  share of the relaxation lowers the stress and the openings, so these are upper limits. Cracks so close
  would be plain in an optical or force-microscope image of the sample.
- Letter: the paragraph on where the barrier relaxed now ends with this test; two sentences shortened
  (the trap-repulsion value is kept in the Supplemental Material). Supplemental Material: the limitations
  are shortened and the crack item gives the spacings.
- Tests: 58.

## 1.26.0 (2026-12)

Where the Shen barrier relaxed, narrowed down.

- Interface dislocations relax every height equally. The in-plane lattice spacing averaged along any line
  parallel to the interface follows from the extra half planes that line crosses; the half planes ended
  by misfit dislocations at the interface run through the whole barrier, so the relaxation next to the
  interface, which the 2DEG feels, equals the X-ray average whenever they do the relaxing. A new test
  checks this with the Volterra field of a periodic row of edge dislocations (the average in-plane strain
  is the same at every height on each side and jumps by b/p across the row).
- Si-driven bending of threading dislocations, reported at Si levels seven or more times those of the
  Shen barriers (Cantu et al., J. Appl. Phys. 97, 103534 (2005); Bansal et al., Appl. Phys. Lett. 114,
  142101 (2019)), generates tension that grows with height; in the stretched Shen barrier it would leave the
  relaxation next to the interface at or above the average, not below. Cracks remain the way the relaxation
  next to the interface could fall below the X-ray value.
- `scripts/run_depth_profile.py donors` (new part 6, in `results/depth_profile.json`): with donors 20 or
  60 meV deep, partly filled at 77 K, the barrier still screens from 5 to 8 nm above the interface, and
  relaxation more than 23 nm up moves the 2DEG density under 1 percent as much as below.
- Letter and Supplemental Material: the paragraph on where the barrier relaxed now gives the half-plane
  argument, the frozen-donor check and the Si-bending literature; the limitation names the unmeasured
  relaxation next to the interface. Some sentences shortened to keep 6 and 10 pages.
- Tests: 57.

## 1.25.0 (2026-12)

A correction to 1.24.0, and which part of the barrier the electrons feel. Both follow from reading the
full texts of Shen et al., Appl. Phys. Lett. 76, 2746 (2000), and Tan et al., J. Alloys Compd. 397,
231 (2005), a later X-ray study of the relaxed Shen sample.

- Correction. Shen et al. define the relaxation from the measured in-plane lattice constants of both
  layers, R = (a_AlGaN - a_GaN) / (a0_AlGaN - a0_GaN). The misfit the dislocations take up,
  a_GaN - a_AlGaN = R (a0_GaN - a0_AlGaN), and the change of barrier strain therefore do not depend on
  a compression of the GaN underneath. Version 1.24.0 assumed R was counted from the mismatch to the
  compressed GaN, which raised the estimate to 0.59 +- 0.26 at -0.125 percent; that does not apply.
  `scripts/run_gan_strain.py` now refits with Shen's definition (the estimate moves by under 1e-7 for
  -0.125 and -0.2 percent) and keeps the old assumption as one labeled case; the HSE run and
  `results/gan_strain_hse.json` are dropped. The Letter is back to one estimate, 0.32 +- 0.20.
- `scripts/run_depth_profile.py` (new, `results/depth_profile.json`). In the relaxed Shen sample the doped
  barrier holds free electrons from 8 to 14 nm above the interface. They screen everything above, so
  relaxation more than 23 nm up moves the 2DEG density 0.2 percent as much as the same change below: the
  density measures the relaxation next to the interface, the X-ray map the average. They agree when
  dislocations at the interface do the relaxing. Grazing-incidence X-rays (Tan et al.) found the top of
  the barrier more relaxed than deeper layers, whose signal mixes with the GaN. Refits with the
  relaxation next to the interface 0.6, 0.9 and 1.0 give 0.58 +- 0.27, 0.20 +- 0.17 and 0.13 +- 0.15 of
  the bare-end charge. Neutral lines leave 0.75 x 10^13 cm^-2 even with full relaxation there (0.645
  measured, 16 percent and twice the scatter of the strained samples); bare ends need 0.44, and the
  mobility, with line length proportional to that relaxation, allows them only below 0.48. An undoped
  85 nm barrier instead follows the thickness average of the relaxation (within 3 percent for profiles
  rising from 0.1 to 0.9), so the Hiroki series is not affected.
- Data: `data/shen2000_fig2_digitized.json` records Shen's definition of R and the 77 K density and
  mobility that Tan et al. quote for the relaxed sample (6.5e12 cm^-2, about 1147 cm^2/Vs), within 1 and
  4 percent of the digitized values; a test checks this.
- Letter: one estimate again; a paragraph on where the barrier relaxed; the abstract and conclusion say
  that bare ends fit only if the barrier relaxed far less next to the interface than on average; the
  Hiroki paragraph notes that undoped barriers follow the average relaxation. Fig. 1(b) no longer shows
  the compressed-GaN point. Supplemental Material: Shen's definition of R, the cross-check with Tan et
  al., a paragraph on the GaN strain and the depth profile, limitation (vi) rewritten, Tan et al. added to
  the table of data sets; some sentences shortened to keep 10 pages.
- Tests: the GaN-strain test now checks the invariance; new tests for the depth profile and the Tan
  cross-check (55 tests).

## 1.24.0 (2026-12)

The strain of the GaN under the Shen barriers, a sensitivity not tested before.

- `scripts/run_gan_strain.py` (new, `results/gan_strain.json`, `results/gan_strain_hse.json`): GaN grown
  on sapphire can stay slightly compressed after cooling; MOCVD GaN films on sapphire held about 0.6 GPa
  of biaxial compression in Kisielowski et al., Phys. Rev. B 54, 17745 (1996), a strain of about
  -0.125 percent with the measured elastic constants. A compression e_s shrinks the mismatch the barrier
  relieves, so both the piezoelectric change of the relaxed sample and the dislocation length scale with
  it. Refitting the Shen densities (fit B, phi_B = 0.5 eV) gives 0.32 +- 0.20 of the bare-end charge for
  unstrained GaN, 0.52 +- 0.25 (-0.1 percent), 0.59 +- 0.26 (-0.125 percent; 0.49 +- 0.27 with the HSE
  constants) and 0.84 +- 0.32 (-0.2 percent); bare ends then lie 3.4, 1.9, 1.6 and 0.5 standard
  deviations away. For the mobility the compression shortens the lines by 0.19 per 0.1 percent, so the
  mobility still excludes bare ends for compressions up to about 0.2 percent.
- Letter: the density estimate is quoted for unstrained and compressed GaN (abstract, estimate,
  conclusion); the fully relaxed Al0.3Ga0.7N/GaN charge with the compressed-GaN estimate is -0.1 to +0.6
  x 10^13 cm^-2 (near zero only with the HSE constants); Fig. 1(b) shows the compressed-GaN estimate as an
  open circle; the AlN example no longer quotes a value with the estimated charge. Some sentences and
  captions shortened to stay within 6 pages.
- Supplemental Material: crack share and GaN strain in one limitation; two minor references (Stengel,
  Li et al.) removed to stay within 10 pages.
- `tests/test_review_checks.py`: test of the GaN-strain refit.

## 1.23.0 (2026-12)

What if part of the measured relaxation came from cracks?

- `scripts/run_crack_share.py` (new, `results/crack_share.json`): stretched AlGaN on GaN can crack
  before misfit dislocations form; the dislocations then give most of the relaxation (Hearne et al.,
  Appl. Phys. Lett. 76, 1534 (2000)). X-ray maps measure the average relaxation, cracks included. If a
  share phi of it came from cracks, the dislocation length is L_A (1 - phi), so the density estimate of
  the charge per length scales as 1/(1 - phi) (0.40 +- 0.25 of the bare-end charge at phi = 0.2, bare ends
  2.4 standard deviations away; 1.9 at phi = 0.3), and every line-scattering rate scales as (1 - phi).
  The mobility excludes bare ends up to phi = 0.39 (0.47 and 0.70 for 60 and 30 degree basal lines);
  beyond that the dislocations could not cause the measured drop at all.
- Letter and Supplemental Material: the crack share named as a caveat with its size; caveats on Al
  gathered near the lines and defects left by glide kept in the Supplemental Material; a tangential
  reference on boron nitride removed; some sentences shortened.
- `tests/test_review_checks.py`: test of the crack-share scaling.

## 1.22.0 (2026-12)

How wide the dislocation cores are likely to be, and plainer wording.

- `scripts/run_core_width.py` (new, `results/core_width.json`): Peierls-Nabarro half-widths d/2 to
  d/(2(1 - nu)) (Hirth and Lothe, Theory of Dislocations, 1982) for the glide planes of the misfit
  dislocations reported in nitrides, basal (0001) and pyramidal {1-101} and {11-22}, with the Voigt
  Poisson ratio of the measured elastic constants (nu = 0.26): 0.07 to 0.17 nm. The 0.3 nm mobility case
  therefore covers compact cores and the 1 nm case is generous; the quoted ranges are unchanged
  (0 to 1 nm cores). Plane spacings are checked against the reciprocal lattice.
- Letter: two colons removed from the mobility paragraphs; the core-width estimate is quoted.
- Supplemental Material: the core-width estimate; some sentences shortened to stay within 10 pages.
- `tests/test_review_checks.py`: test of the core-width estimate.

## 1.21.0 (2026-12)

How much of the strain scattering of each dislocation comes from near its core, and the in-plane
deformation potential with both signs of strain in four-cell layers. Bare ends stay excluded; the
mobility estimate of the line charge becomes broader.

- `scripts/run_line_aniso.py`: option `core` spreads each dislocation along the interface over a
  half-width zeta (a Lorentzian, as in a Peierls-Nabarro core; every Fourier component of strain and
  line charge is multiplied by exp(-|q| zeta)). New cases with cores of 0.3 and 1 nm (a + c, pure edge;
  60 and 30 degree basal with 1 nm), and 2 nm as a check. The strain of a + c lines without charge then
  limits the Shen 77 K mobility to 5200 (0.3 nm) and 16000 cm^2/Vs (1 nm) instead of 3100: much of it
  comes from within a nanometer of the line. Over cores of 0 to 1 nm the charge of a + c lines is 0.06 to
  0.28 of the bare-end charge (at most 0.45; point-like cores 0.06 to 0.16, at most 0.32), all kinds 0.06
  to 0.60 (at most 0.69); 2 nm cores give 0.39 to 0.41 (at most 0.59). Bare ends give 450 to 790 cm^2/Vs
  against 1108 measured for every kind and core. The compressed-film test holds and sharpens with 1 nm
  cores (neutral 2030, bound charge 12000, trapped electrons 1070 cm^2/Vs).
- `scripts/dft_defpot.py` / `scripts/dft_defpot_best.py`: both signs of in-plane strain with four-cell
  layers give a_ct = -3.6 eV, within 0.05 eV of the estimate from two-cell layers (which assumed the
  thickness change to be odd in the strain); the range is -3.1 to -3.6 eV. All mobility cases use -3.6 eV.
- `tests/test_review_checks.py`: the core spreading is checked against a direct Lorentzian convolution
  of the Stroh field; strain-only mobility rises with the core width; the four-cell both-sign value is
  checked against the two-cell estimate.
- Letter and Supplemental Material: plainer wording of the mobility paragraphs; the core width is named
  as what keeps the mobility estimate broad.

## 1.20.0 (2026-12)

Convergence of the conduction-band deformation potentials, and the mobility results with the converged
in-plane value. The conclusions do not change.

- `scripts/dft_defpot.py`: options KXX (k mesh of the in-plane superlattice), XBOTH (both signs of
  in-plane strain) and CHEAP (30 Ry and coarser k meshes; runs in `dft/runs/defpot_cheap`, results in
  `results/dft_defpot_convergence.json`). The self-consistency threshold stays 1e-8 Ry in every mode.
- Along c: layers four cells thick and the coarser settings change a_cz by at most 0.04 eV
  (-1.95 production, -1.92 and -1.91 at 30 Ry with three- and four-cell layers).
- In the plane: the cutoff matters little (0.02 eV), the k mesh more ((1,1,2) is 0.8 eV off; (1,2,3)
  to (2,3,4) moves a_ct by 0.16 eV), the second-order part of one sign of strain is 0.3 eV, and the
  line-up still moves with the thickness of the layers (-4.9, -4.3, -4.0 eV for two, three and four
  cells, one sign). `scripts/dft_defpot_best.py` (new, `results/dft_defpot_best.json`) combines them:
  a_ct = -3.7 eV (-3.2 to -4.0).
- `scripts/run_line_aniso.py`: a_ct = -3.7 eV is the baseline, with the ends of its range as cases
  (they replace the "thicker layers" cases); the band-gap-corrected set becomes (-3.56, -4.46).
  New values: a + c lines without charge limit the mobility to about 3100 cm^2/Vs (2500 to 4800 over
  the cases; pure edge about 149000); a + c lines carry 0.06 to 0.16 of the bare-end charge (at most
  0.32), all kinds 0.06 to 0.49 (at most 0.56); bare ends still give 450 to 790 cm^2/Vs against 1108
  measured. Under a compressed film neutral a + c lines give 1120, bound charge (0.64 e/nm) 2300,
  trapped electrons (0.84 e/nm) 1070.
- `scripts/run_line_discrete.py` rerun: separate charges still lower the estimate by at most 0.02.
- `tests/test_review_checks.py`: the deformation-potential test checks the convergence runs.

## 1.19.0 (2026-12)

Convergence check of the in-plane deformation potential, two more mobility cases, and two cautions.
The quoted ranges do not change.

- `scripts/dft_defpot.py`: options NX and NZ for thicker layers. With layers of three cells instead of
  two, a_ct = -4.3 eV instead of -4.9 eV (the fit residuals and the fields stay below 1 meV and 0.2 meV/A);
  both values are now used. Each layer's averaging is also checked against the mean over its central fifth.
- `scripts/run_line_aniso.py`: cases with a_ct from the thicker layers (a + c lines 0.09 to 0.10 of the
  bare-end charge, strict 0.28; pure edge 0.37 to 0.38). The ranges over all cases are unchanged:
  a + c lines 0.04 to 0.15 (at most 0.32), all kinds 0.04 to 0.50 (at most 0.57); bare ends excluded.
- Letter and Supplemental Material: the split of a strain gradient into a band shift and a field depends
  on a reference (Stengel, arXiv:1510.02711); a coherent interface between two strain states, as in the
  superlattices, fixes it. Alloy atoms gathered near dislocations (Mouti et al., PRB 83, 195309 (2011))
  would only add scattering, so the mobility bound stays a bound. With no charge, a + c lines limit the
  mobility to about 2900 cm^2/Vs and pure edge lines to about 131000 cm^2/Vs: in relaxed layers the kind
  of dislocation, more than its charge, sets the mobility (a testable prediction).
- `tests/test_review_checks.py`: the deformation-potential test includes the thicker layers.

## 1.18.0 (2026-12)

The deformation potentials of the GaN conduction band from DFT. Published values are for the band gap
and include the valence band; the electrons feel the conduction band alone. With the computed values
the strain of the a + c misfit dislocations of AlGaN/GaN explains much of the mobility drop of the relaxed
Shen sample, so the mobility bounds their charge instead of fixing it. Density results do not change.

- `scripts/dft_defpot.py` (new, `results/dft_defpot.json`, runs in `dft/runs/defpot`): superlattices of
  GaN strained by +-2 percent and unstrained GaN (Van de Walle and Martin, PRB 39, 1871 (1989)) align
  the average electrostatic potential; bulk cells give the band edge against it. In-plane (no field):
  a_ct = -4.9 eV (2 cells per layer; averaging only the central fifth of each layer changes it by 0.07 eV). Along c (the layers carry opposite fields from the
  piezoelectric change): a_cz = -1.9 eV with the interface midway between cation planes, -1.0 to -2.9 eV
  for a quarter bilayer either side. Check: the gap moves by -10.5 eV per unit strain along c, against
  -10.3 eV from PBE in Yan et al. (2014).
- `scripts/run_line_aniso.py`: these deformation potentials are the baseline; the ends of the a_cz range
  and a set with the hybrid-functional gap correction put on the conduction band (-3.6, -5.7 eV) are
  cases; -8 eV for both (earlier baseline), band-gap values and none are kept as checks. a + c lines alone
  (no charge) limit the 77 K mobility to 2300 to 4300 cm^2/Vs; their charge is at most 0.32 of the
  bare-end charge (estimate 0.04 to 0.15). Pure edge 0.37 to 0.40, split a + c 0.20 to 0.21, 60 and 30
  degree basal 0.39 to 0.40 and 0.49 to 0.50; over all kinds 0.04 to 0.50 (strict at most 0.57). Bare ends
  give 450 to 790 cm^2/Vs against 1108 measured for every kind. Compressed film: neutral a + c lines 1110,
  bound charge 0.64 e/nm 2000, trapped 0.84 e/nm 1070 cm^2/Vs (pure edge: 7720, 79000, 1070).
- `scripts/make_release.sh`: potential cube files left out of the DFT archive.
- `tests/test_review_checks.py`: test of the deformation potentials; 49 tests.

## 1.17.0 (2026-12)

The strain of each dislocation in hexagonal elasticity, for each kind of misfit dislocation reported in
nitrides, and a limit on lines made of separate charges. Earlier numbers do not change; the mobility
estimate of the line charge is now given per kind of dislocation, as a fraction of the bare-end charge.

- `src/nmp/stroh.py` (new): straight dislocation of any Burgers vector in a hexagonal crystal (Stroh's
  method), strains in real space and Fourier transformed along the interface.
- `scripts/run_line_aniso.py` (new, `results/line_aniso.json`): measured elastic constants of GaN
  (Polian et al. 1996); pure edge lines, a + c lines (Floro et al. 2004; the sign of the c part does not
  matter, as the two signs give mirror-image lines), a + c lines split into halves 2.4 nm apart with a
  stacking fault (Smalc-Koziorowska et al. 2023), 60 and 30 degree basal lines (Yang et al. 2025);
  dielectric constants 9.5 and 10.4 as one case. A screw part does not act on the electrons (checked).
  The Shen mobility drop gives 0.21 to 0.31 of the bare-end charge for a + c lines, 0.21 to 0.55 over
  all kinds, strict bound at most 0.64; bare ends give 450 to 790 cm^2/Vs against 1108 measured. Without
  any deformation potential the a + c strain alone would nearly explain the drop (0.05 to 0.06; kept as
  a test, not in the quoted range). Compressed film with a + c lines: neutral 1390, bound charge
  0.64 e/nm 7400, trapped 0.84 e/nm 1070 cm^2/Vs. Checks: isotropic limit 1e-5, Burgers circuit,
  equilibrium, closed-form glide-plane stress of an orthotropic crystal to 1e-15, FFT 5e-4, potential from
  the charge itself 3e-5, screw potential 1e-12 of the edge one.
- `scripts/run_line_discrete.py` (new, `results/line_discrete.json`): core sites 0.32 or 0.55 nm apart
  filled at random scatter as extra point charges (Born), limiting the mobility to at least
  14000 cm^2/Vs near the estimated charge and lowering the estimate by at most 0.02.
- Fig. 1(b) on an axis of the fraction of the bare-end charge, with the range over the kinds of line.
- Supplemental tables: the Born mobility rows of the relaxed-sample table and three near-duplicate rows of
  the sensitivity table removed (they change Lambda by at most 0.01; stated in the caption).
- `tests/test_review_checks.py`: tests of the anisotropic field and of the new results; 48 tests.

## 1.16.0 (2026-12)

The shear piezoelectric constant from DFT. Earlier numbers do not change except the mobility
estimate with the strain, which no longer depends on an unknown e15.

- `scripts/dft_e15.py` (new, `results/dft_e15.json`, runs in `dft/runs/e15_*`): symmetric shear
  eps_xz = +-0.005 of the relaxed wurtzite cell with the ions relaxed; Berry phases along all three
  reciprocal directions; the proper e15 from the change of the reduced phases mapped with the unstrained
  cell; C44 from the stress. GaN e15 = -0.31 C/m^2, C44 = 92 GPa; AlN e15 = -0.37 C/m^2, C44 = 111 GPa.
  Checks: the phases along a2 and c do not change (symmetry), the two strains give opposite changes,
  and d15 = e15/C44 = 3.3 pm/V (GaN) and 3.3 pm/V (AlN) against the measured 3.1 +- 0.2 and 3.6 +- 0.2
  (Muensit, Goldys and Guy, Appl. Phys. Lett. 75, 3965 (1999)).
- `scripts/run_line_strain.py`: e15 from DFT (baseline) or from the measured d15 times our C44,
  instead of the bracket +-0.45 C/m^2. The mobility drop gives |Lambda| = 0.87 to 1.21 e/nm (0.33 to
  0.46 of the bare-end charge; strict bound 1.24 to 1.63) over HSE constants, nu = 0.3, band-gap
  deformation potentials or none; bare ends still give 770 to 790 cm^2/Vs against 1108 measured. Under
  a compressed film neutral lines give about 2520 cm^2/Vs, bound positive charge of 0.64 e/nm or more
  above 4e5, trapped electrons 1070. Rows marked "check" (e15 = 0 and e15 of opposite sign) are kept
  as sensitivity tests and are not part of the quoted range.
- `tests/test_review_checks.py`: test of the DFT shear constant; 46 tests.
- Letter: abstract shortened to 147 words.

## 1.15.0 (2026-12)

The strain field of each dislocation. Earlier numbers do not change; the mobility estimate of the
line charge now includes the strain.

- `scripts/run_line_strain.py` (new, `results/line_strain.json`): a pure edge misfit dislocation at the
  interface (isotropic elasticity, nu from C13/C33, infinite medium) strains the GaN below it. The
  strain shifts the conduction band (a_cz eps_zz + a_ct eps_xx, -8 eV each as in Jena and Mishra,
  Appl. Phys. Lett. 80, 64 (2002)) and polarizes the crystal (e31, e33, e15); the charge -div P adds up
  far away to the relaxation term of Eq. (2) but is uneven near the line. Both potentials, averaged over
  the electron profile, are added to the line charge, screened nonlinearly and used in the exact
  reflection. Checks: analytic strain transforms against a numerical FFT (6e-4), the piezoelectric
  potential from -div P directly against the integrated-by-parts form (4e-5), a line charge written as
  a step in P_z (5e-6), and the core charge formula against a direct integration.
- Shen relaxed sample, 77 K: the strain alone limits the mobility to 7e3 to 1.5e5 cm^2/Vs, but under a
  stretched film it attracts electrons and partly cancels the line charge, so the mobility drop gives
  |Lambda| = 0.72 to 1.24 e/nm (0.27 to 0.47 of the bare-end charge; strict bound 0.97 to 1.65) over
  HSE constants, nu = 0.3, band-gap deformation potentials (Yan et al., Phys. Rev. B 90, 125118
  (2014)) or none, and e15 = -0.45 to +0.45 C/m^2, whose unsettled sign sets most of the spread.
  Without the strain it was 0.52 to 0.66. Bare ends still give 770 to 790 cm^2/Vs against 1108 measured.
- Compressed film: the strain repels electrons; neutral lines give about 4270 cm^2/Vs with the Shen
  line density, bound (positive) charge of 0.64 e/nm or more cancels the strain (above 2e5), trapped
  electrons add to it (1070 at 0.84 e/nm), so the third test of the Letter survives with the strain.
- `scripts/figures.py`: Fig. 1(b) shows the mobility range and limit with the strain; Fig. S1 smaller.
- `tests/test_review_checks.py`: test of the strain field; 45 tests.

## 1.14.0 (2026-12)

Nonlinear screening, thermal spread and the sign of the line. No earlier number changes.

- `scripts/run_line_nonlinear.py` (new, `results/line_nonlinear.json`): the electron density near a
  line follows the local Fermi level (Thomas-Fermi, Fermi-Dirac at the sample temperature) instead of
  linear screening, so strong lines empty a strip of the sheet (about 31 nm for bare ends in the Shen
  sample); the potential is solved self-consistently with the Fang-Howard form factors on a periodic
  grid, and the transport time is averaged over the thermal spread of energies. Checks: the linear
  limit equals the potential of `run_line_exact.py` (9e-5), weak lines equal the linear result, the
  displaced electrons cancel the line exactly, and the vectorized transfer-matrix reflection matches
  the exact result for sech^2 wells and barriers (6e-5) and the scalar routine (3e-15).
- Shen, 77 K: the mobility drop gives |Lambda| = 0.53 to 0.66 e/nm (at most 0.02 from the linear
  result), all scattering 0.80 to 0.89 (was 0.85 to 0.99); bare ends give 770 to 850 cm^2/Vs with the
  strained samples' scattering against 1108 to 1226 measured.
- Sign of the line: with the Shen sheet and line density, lines that attract electrons limit the
  mobility at least 140 times less than lines that repel them (0.3 to 1.3 e/nm). The Shen lines repel;
  the compressed Elwaradi barriers have attracting bound lines, which barely scatter. In a compressed
  layer bound charge attracts and trapped electrons repel, so the mobility is a third test of trapped
  against bound charge (Letter and Sec. S10).
- `scripts/figures.py`: Fig. S1 with the labels written next to the lines.
- `tests/test_review_checks.py`: test of the nonlinear screening and the sign; 44 tests.

## 1.13.1 (2026-12)

- `scripts/figures.py`: Fig. 1(b) without ticks along the top edge, which ran through the labels
  there. No number changes.

## 1.13.0 (2026-12)

Line scattering beyond the Born approximation. This changes the mobility results; the density
results do not change.

- `scripts/run_line_exact.py` (new, `results/line_exact.json`): for an electron a straight misfit line
  is a barrier across its path, which it crosses or is reflected from. The transport rate written
  with the reflection probability reproduces the Born kernel of `src/nmp/lines.py` to 3e-7 when the
  Born reflection is used; the exact reflection comes from the same screened potential by transfer
  matrices (checked against the square barrier and, for weak potentials, against Born within 1
  percent), and for straight or mixed networks the Boltzmann equation is solved with it. No line can
  scatter more than a wall that reflects every electron, (8 / 3 pi) v_F L_A for random lines.
- Shen relaxed sample, 77 K: the exact rate is 2.3 times the Born rate at 0.5 e/nm and saturates above
  about 1.25 e/nm; Born overestimates bare ends fourfold. Bare ends would give 1070 to 1190 cm^2/Vs
  from the lines alone and 770 to 860 with the scattering of the strained samples, against 1108 to
  1226 measured; the mobility drop gives |Lambda| = 0.52 to 0.66 e/nm, at most 0.85 to 0.99, for
  random, straight or mixed lines alike (the Born result depended strongly on the line directions).
- Elwaradi, 300 K: even fully reflecting lines cannot lower the mobility from 460 to 310 cm^2/Vs
  (they give 370 to 390), so this series no longer constrains the line charge through its mobility.
  The earlier statement that its mobility disfavors bare ends in compressed layers is withdrawn.
- `scripts/figures.py`: Fig. 1(b) shows the Shen sample only (density estimate, mobility range,
  largest allowed by the mobility, all exact).
- `scripts/make_numbers.py`: new numbers; tables label the Born bounds and use r for the relaxation.
- `tests/test_review_checks.py`: test of the exact line scattering; 43 tests.

## 1.12.0 (2026-12)

The two remaining limitations narrowed, with the upgraded labplan 0.10.0 and kpenvelope 0.41.0.
No earlier number changes: every result recomputed with the new versions equals the old one to the
last stored digit (only the version strings in the result files change).

- `scripts/run_shen_parallel77.py` (new, `results/shen_parallel77.json`): could the parallel channel
  behind the extra 300 K electrons of the Shen series also conduct at 77 K? One sheet density and one
  mobility at both temperatures (as for a degenerate GaN/sapphire interface layer, Look and Molnar,
  Appl. Phys. Lett. 70, 3377 (1997)) fits poorly (rms 0.17 against 0.07 for a channel frozen out at
  77 K). A fixed density whose mobility falls on cooling to 100 to 450 cm^2/Vs fits as well as the
  frozen channel; removing it from the 77 K data and redoing the full analysis gives |Lambda| = 0.38
  to 0.59 of the bare-end charge (0.32 without it), still below bare ends.
- `scripts/run_plan_rejection.py` (new, `results/plan_rejection.json`): the chance that a planned
  series rules out bare ends or neutral lines if the Shen value holds (chi-squared test at the 1
  percent level): bare ends 57 percent for the Shen design, 70 for four strained plus four relaxed
  samples, 93 for eight plus eight; neutral lines 7 to 14 percent, 79 with half the scatter. The
  noncentrality comes from a direct one-parameter minimisation; labplan.rejection_chance (where its
  own fit converges) and SciPy's noncentral chi-squared agree with it.
- `tests/test_review_checks.py`: three new tests, among them the two-channel Hall split of
  `run_shen.py` against `kpenvelope.disorder.two_band_hall_ratio` (agreement 1e-9); 42 tests.
- `requirements.txt`, README and citation: labplan 0.10.0 and kpenvelope 0.41.0 with their version DOIs.

## 1.11.0 (2026-12)

The gate test is an upper limit; simpler figure labels. No earlier number changes.

- `scripts/run_trapped_limit.py`: trap levels spread in energy. For any spread, the trapped charge
  responds to the Fermi level by dq/dE = 1/(u + 1/g) <= 1/u, so the share of gate-induced electrons
  that goes onto the lines (6 to 9 percent for one sharp level) is an upper limit; Gaussian spreads
  up to 0.4 eV give 5 to 9 percent, and levels that are all full give none. New fields
  `spread_levels` and summary entries in `results/trapped_limit.json`.
- `scripts/make_numbers.py`: GateShareSpreadLo.
- `scripts/figures.py`: plainer labels (Fig. 2 axes and slab charges, Fig. 3(b) Al content in
  percent, Fig. 3(d) "Shen, fixed" and "Shen, trapped").
- `scripts/wordcount.py`: accepts figures included at their drawn size.
- `tests/test_review_checks.py`: new test that the gate share falls as the levels spread; 39 tests.
- README: author list of the paper.

## 1.10.0 (2026-12)

Figures only; no number changes.

- `scripts/figures.py`: Fig. 1(b) rows spaced so that the labels of the two bar shades sit in the
  empty band between the bar rows instead of on the bars; Fig. 3(a) symbols for neutral and
  electron-counting lines placed side by side (they overlapped) and the grey band labelled
  "critical thickness"; Fig. 3(c) dashed critical-thickness line stopped below the key and its
  label put on one line.
- README and citation: new paper title.

## 1.9.0 (2026-12)

The AlN/GaN series of Mondal et al. (2025), and figures redrawn at print size. No earlier result
changes.

- `data/mondal2025_fig4b_read.json` (new): the relaxation r_app that Mondal et al. (Appl. Phys.
  Lett. 127, 243505 (2025)) read from their AlN/GaN densities with the layered-hexagonal recipe
  (their Fig. 4(b), marker centres found by colour in the embedded image: 0.14, 0.20, 0.24, 0.24,
  0.30, 0.43 at 3, 4, 6, 8, 12, 18 nm), and five readings of their Fig. 4(c).
- `scripts/run_mondal_relaxation.py` (new, output `results/mondal_relaxation.json`): their recipe is
  Eq. (2) with bare ends (their piezoelectric charge falls by 7.68e13 cm^-2 per unit relaxation,
  our bare-end slope is 7.73e13 with the HSE constants). The same densities need 2.1 to 2.2 times
  more relaxation with neutral lines, 1.6 to 1.7 with the Shen charge and 2.3 with electron
  counting; the 18 nm barrier, read as 0.43 relaxed, needs 0.92 to 0.93 with neutral lines, or 0.29,
  0.46 to 0.50 and 0.62 to 0.63 (bare, Shen, neutral) with the 3 nm value removed as an offset.
  An X-ray relaxation to +-0.05 would fix the bound fraction f to +-0.04 to 0.17.
- `scripts/figures.py`: Fig. 3 is now 2 x 2 with the new panel (c); Fig. 2 is drawn at its printed
  width; every label is at least 6.5 pt at print size and label clashes were removed.
- `scripts/make_numbers.py`: numbers of the new analysis.
- `tests/test_review_checks.py`: two new tests; 38 tests pass.

## 1.8.0 (2026-12)

New estimate of how much charge trapped electrons can supply, and simpler figures. No earlier
result changes.

- `scripts/run_trapped_limit.py` (new, output `results/trapped_limit.json`): trapped electrons
  on a misfit line repel each other, so the line fills only while its empty states stay below
  the Fermi level (Read's picture). Next to the electron sheet of the relaxed Shen sample one
  trapped electron per nm raises the states by 0.90 to 1.23 eV (core radius 0.15 to 0.5 nm;
  Thomas-Fermi screening with Fang-Howard form factors, as for the mobility limits). A line that
  simply empties a q/n_s = 13 nm strip gives 0.90 to 1.24 eV, within 1 percent. Trapping the
  estimated 0.84 e/nm needs states 0.75 to 1.03 eV below the Fermi level (0.27 to 1.69 within
  one standard deviation). A gate moves the Fermi level by 32 meV per 1e12 cm^-2, so 6 to 9
  percent of gate-added electrons would go onto the lines if the charge is trapped.
- `scripts/figures.py`: Fig. 1 is now one column (a sketch of one misfit dislocation, and the
  line charge allowed by the density and by the mobility); Fig. 3 is one row of three panels
  (its old panel b is now Fig. 1b).
- `scripts/make_numbers.py`: numbers of the trapping estimate.
- `tests/test_review_checks.py`: the two screening pictures agree; 36 tests pass.

## 1.7.0 (2026-12)

Answers to reviewer questions on the Letter. No earlier result changes.

- `scripts/run_elastic_check.py` (new, output `results/elastic_check.json`):
  the HSE constant set of Dreyer et al. has no elastic constants, so every
  analysis with it uses the PBEsol C13/C33. Because the interface charge is
  fitted to the strained samples, a change d of the ratio moves the fitted line
  charge by b e33 d. A 10 percent change gives 0.048 (PBEsol) and 0.058 e/nm
  (HSE), about a tenth of the error bar.
- `scripts/run_r_alloy_check.py` (new, output `results/r_alloy_check.json`):
  an error of 0.01 in the Al content moves the Shen relaxation from 0.78 to
  0.75 to 0.82 at fixed in-plane lattice constant (basis of the assumed error
  of 0.05); the bare-end charge P_H b changes by at most 0.2 percent from
  x = 0.22 to 0.3 (the Shen fraction is carried over to Al0.3Ga0.7N).
- `scripts/dft_slab_thick.py` (new, output `results/dft_slab_thick.json`):
  repeats the electron-counting slab test in a separate run tree. The
  four-formula-unit AlN slab reproduces the stored value (-0.0885 C/m2), and
  an eight-unit AlN slab gives -0.0948 C/m2, within 0.0001 C/m2 of the six-unit
  value (P_ZB = -0.0956 C/m2); the eight-unit slab is still insulating (gap
  2.0 eV). GaN was not repeated at eight units (its four-to-six change equals
  that of AlN, and the run would take many hours). The computed fields, gaps and
  face charges are in `results/dft_slab_thick.json`; the run directories are not
  part of the repository (the script regenerates them).
- `tests/test_review_checks.py` (new): the elastic-ratio shift is absorbed
  exactly by the line charge; the relaxation shift and the alloy transfer; the
  slab thickness check. All 35 tests pass.
- `scripts/make_numbers.py`: writes the new numbers (SlabEightAlN,
  ElasticdLam, RxErr, BareChangePct and related).
- `scripts/figures.py`: Fig. 1 says "estimated" instead of "measured" for the
  line charge from the Shen density (the line charge is inferred with a model,
  not measured directly). No number changes.

## 1.6.4 (2026-11)

- `scripts/figures.py`: Fig. 1 now shows the mobility limit for randomly
  oriented lines as the largest value over all model inputs (1.35 e/nm), the
  conservative choice that matches the Letter text, instead of the baseline
  value (1.28 e/nm). The panel (b) box and the bar in panel (a) change
  accordingly. No other figure and no computed number changes.

## 1.6.3 (2026-11)

- `scripts/wordcount.py`: works when the manuscript has no acknowledgments
  section (the text is then counted up to the bibliography). The counting rules
  are unchanged. No result changes.

## 1.6.2 (2026-11)

- `scripts/figures.py`: the legend of Fig. 3(a) moved to the empty lower-left
  corner. In its old place its circle marker sat next to the data and could be
  read as a seventh sample (the Shen series has six). No number changes.

## 1.6.1 (2026-11)

- `scripts/make_numbers.py`: the full Hiroki table (every surface barrier and
  both treatments of the room-temperature excess) is no longer written into
  the Supplemental Material tables (flag `PRINT_HIROKI_TABLE`, default off),
  because the Supplemental Material was shortened; the numbers are unchanged
  and remain in `results/hiroki_analysis.json`. No result changes.

## 1.6.0 (2026-11)

- New `scripts/run_kp_shen_crosscheck.py`: the main 77 K analysis of the Shen
  series repeated with kpenvelope 0.38.0 (doi:10.5281/zenodo.24526888), whose
  electron solver and interface-charge code were written separately (fewer
  than one in twenty of the longer code lines are shared; the script reports
  the count). Line charge -0.83 (PBEsol) and -0.56 e/nm (HSE), equal to this
  repository's values within 0.001 e/nm; predicted densities within 0.01
  percent. kpenvelope's line-scattering kernel and its list of constraints on
  Lambda were taken over from this work and are not used as checks.
- New `scripts/run_plan_series.py`: a plan, made with labplan, of how well a new
  thickness series would fix the line charge. The Shen design gives back the
  error bar of the actual fit (0.53 e/nm). With the scatter of the Shen samples
  (about 9 percent) four strained and four relaxed samples give 0.44 e/nm and
  twice as many 0.31 e/nm; with the scatter halved or cut to a third the
  larger series gives 0.15 or 0.11 e/nm.
- `scripts/make_numbers.py`: the new numbers, with checks that the cross-check
  agrees and that the plan reproduces the fit.
- New test in `tests/test_new_analyses.py`: the two solvers give the same density
  for a relaxed Shen sample.
- `requirements.txt` and `CITATION.cff`: kpenvelope 0.38.0. `scripts/run_kp_check.py`
  gives the same results with 0.38.0 as with 0.16.0 (`results/kp_check.json`
  differs only in the version string).

## 1.5.3 (2026-11)

- `scripts/make_numbers.py`: positive forms of the AlN-on-GaN example
  (`WangBulkAbs`, `WangFitAbs`) for clearer wording in the paper, and the
  relative error of the line charge for relaxation errors of 0.05 and 0.10
  (`RsigFivePct`, `RsigTenPct`, about 60 and 70 percent). No result changes.

## 1.5.2 (2026-11)

- New `scripts/run_shen_rsigma.py`: the joint fit (fit B of
  `run_shen_uncertainty.py`, phi_B = 0.5 eV) with relaxation errors of 0,
  0.05 and 0.10. It reproduces the stored results for 0.05. The error bar of
  Lambda is 0.51, 0.53 and 0.59 e/nm; the fraction of the bare-end charge
  0.32 +- 0.19, 0.20 and 0.22 (PBEsol) and 0.22 +- 0.20, 0.20 and 0.23 (HSE).
- `scripts/make_numbers.py`: the new numbers.

## 1.5.1 (2026-11)

- `scripts/run_line_network_check.py --mix`: mixed misfit networks, a
  fraction of the line length in random directions (120 directions, which
  reproduce the random-line kernel within 0.1 percent) and the rest straight
  along three directions, solved exactly. With a tenth of the length in
  random directions the strict mobility limit falls to 1.8 to 2.2 e/nm (Shen,
  77 K) and 2.0 to 2.2 e/nm (Elwaradi), below the bare-end values; bare ends
  pass it only if more than 97 percent (Shen) or 98 percent (Elwaradi,
  R = 0.20) of the line length is straight. New test in
  `tests/test_line_network.py`.
- New `scripts/run_shen_donors.py`: barrier donors 20 or 60 meV deep instead
  of fully ionized. At 77 K the line charge becomes -0.79 to -0.89 e/nm with
  either barrier mobility (baseline -0.83).
- `scripts/run_shen.py`: optional donor depth `ED` (default None, fully
  ionized; results unchanged).
- `src/nmp/sp1d.py`: numerically stable form of the ionized-donor fraction
  (same formula; only used when a donor depth is given).
- New `scripts/run_shen_t75.py`: if the t = 75 nm Shen sample is relaxed no
  more than the t = 100 nm one (R <= 0.78), its 77 K density needs
  |Lambda| >= 0.1 to 1.0 e/nm over 16 cases (surface barrier, barrier
  mobility, constants); with its density raised by the rms scatter of the
  strained samples the limit falls to 0 to 0.4 e/nm. A weak, supporting check.
- New `scripts/run_hiroki_95nm.py`: the thickest x = 0.25 Hiroki sample at
  95 nm (text) instead of 90 nm (figure) changes the relaxation needed by at
  most 0.01.
- `scripts/make_numbers.py`: the new numbers; the straight-network strict
  limit range is now for 77 K only (2.6 to 3.3 e/nm).
- `scripts/figures.py`: wording of Figs. 1 and 3 (Hiroki loss "too large for
  neutral lines alone", hole gases need "more strongly charged lines",
  "parallel layer", "Shen charge"), and the label of Fig. 3(a) moved off the
  data.

## 1.5.0 (2026-11)

- New `scripts/run_hole_gas.py`: hole gases at relaxing GaN/AlN interfaces.
  From the GaN-on-AlN case of `scripts/run_prediction.py`, it gives the
  interface charge that holds the holes at full relaxation and at r = 0.75
  (0.6 percent of the 2.41 percent mismatch left, the value reported for the
  200 nm GaN of Cao et al., Appl. Phys. Lett. 128, 033504 (2026)), and the
  relaxation at which bare ends turn that charge positive (0.62 with the HSE
  constants). Sheet charges only, not hole densities.
- `scripts/make_numbers.py`: the hole-gas numbers.
- New test `tests/test_hole_gas.py`.
- `scripts/figures.py`: Fig. 1(b) "hole gases" box (relaxed AlGaN/GaN and
  GaN/AlN); Fig. S1 adds the line for dislocations charged as in the Shen
  samples.
- `scripts/make_numbers.py`: the 300 K mobility check with the parallel
  channel removed (2DEG mobility 233 cm^2/Vs, limit 2.8 e/nm), now reported.

## 1.4.0 (2026-11)

- New `scripts/run_line_network_check.py`: the line-scattering kernel treats
  misfit lines as randomly oriented. Misfit lines in AlGaN/GaN are long,
  straight and run along three directions (Floro et al., J. Appl. Phys. 96,
  7087 (2004)). The script solves the linearized Boltzmann equation on the
  Fermi circle exactly for one, three or many line directions. With 24
  directions it reproduces the kernel within 4 percent; with three directions
  the transport time is 5.6 to 10.8 times longer. The strict mobility limit of
  the relaxed Shen sample rises from 1.28 to 2.6 to 3.4 e/nm, the estimate
  with the strained samples as background to 1.7 to 2.4 e/nm, and the
  Elwaradi limits to 2.5 to 2.8 (strict) and 1.3 to 1.4 e/nm (estimate). The
  mobility therefore disfavors bare ends (2.65 e/nm) but no longer excludes
  them on its own. The line charge from the density is unchanged.
- New `scripts/run_shen_spacer.py`, `scripts/run_shen_spacer_local.py` and
  `data/shen2000_fig3_digitized.json`: the spacer series of Shen et al.
  (their Fig. 3). The model does not reproduce its strained samples (24
  percent rms), so it is a supporting check only.
- New `scripts/run_second_order_check.py`: second-order terms change the
  bare-end term by at most 5.4 percent (exact area dilution) and 1.2 percent
  (second-order piezoelectricity).
- `scripts/make_numbers.py`, `scripts/figures.py`: new numbers; Fig. 1 shows
  the mobility limits for random and straight lines. The GaN/AlN hole-gas
  table and Fig. S2 are no longer used in the Supplemental Material, because
  the conversion they rest on assumes randomly oriented lines
  (`scripts/run_prb_link.py` and its results are kept for reference).
- New tests for the network solver (`tests/test_line_network.py`).

## 1.3.1 (2026-11)

- `scripts/figures.py`: new overview figure (Fig. 1). Panel (a) draws the
  relaxed sample of Shen et al. as they report it, with its misfit network,
  and the charge per length of one misfit dislocation in each case; panel (b)
  lists the evidence, the findings and the consequences. Every number is read
  from `paper/numbers.tex` and cross-checked against the results and data
  files, and the script stops if any text leaves its box or overlaps other
  text. Run `scripts/make_numbers.py` first.
- The former Fig. 1(b), AlN on relaxed GaN, is now Fig. S1; the hole-gas
  figure is now Fig. S2. Figs. 2 and 3 are slightly shorter; Fig. 3(a) says
  "electron density".

## 1.3.0 (2026-11)

- `scripts/run_prediction.py`: splits the charge change on relaxation, per unit
  2R|eps|, into a part odd in the sign of the mismatch (piezoelectric response
  and bound core charge) and a part even in it (electrons trapped on the
  cores). For Al0.3Ga0.7N stretched on GaN and compressed on a GaN channel held
  at the lattice of AlN, the even part is zero for any bound charge and -q/b
  for trapped charge q; the sum of the two needs no polarization constant.
  Also gives the error of q and of Lambda for a given error of the measured
  interface charge.
- One more test (the sum rule).
- Figure text and table captions reworded.

## 1.2.0 (2026-11)

- New `scripts/run_elwaradi.py` and `data/elwaradi2023_tables.json`: a second
  series with measured relaxation (Elwaradi et al., J. Appl. Phys. 133,
  145705 (2023)), in which the AlGaN barrier on a 20 nm GaN channel relaxed
  under compression. Full AlN/GaN/AlN-spacer/AlGaN/GaN stack with electrons
  and holes, 72 calibrated variants; mobility bound and estimate for the
  barrier lines.
- `scripts/run_prediction.py`: new case, Al0.3Ga0.7N on a GaN channel held at
  the lattice of AlN (the bound-versus-trapped test at the same kind of
  interface as the Shen data). Fig. 3(d) now shows this case.
- One more test (interface charge of the stack against Eq. 2).

## 1.1.0 (2026-11)

- New `scripts/run_prediction.py`: the change of the interface charge with
  relaxation for bare-end, neutral, bound and trapped line charge, for GaN on
  AlN, AlN on GaN and AlGaN on GaN, with the PBEsol and HSE constants; the
  charge of fully relaxed Al0.3Ga0.7N/GaN, compared with Ye et al., Nat.
  Commun. 16, 3863 (2025); the line-charge fraction at which that charge
  changes sign.
- New `scripts/run_jiang.py` and `data/jiang2001_table1.json`: the
  Shubnikov-de Haas series of Jiang et al. (2001) as a control.
- `scripts/run_shen_uncertainty.py hse`: the joint fit with error bars using
  the HSE constants.
- `scripts/wordcount.py`: Letter length by the APS rules.
- Fig. 3(d) of the Letter now shows the bound-versus-trapped prediction; the
  hole-gas relaxation curve moved to Fig. S1.
- Two tests of the prediction (Eq. 2 slopes; agreement with Ye et al.).

## 1.0.0 (2026-11)

First public version, accompanying the paper "The charge of misfit
dislocations decides the polarization charge at relaxed nitride interfaces"
(T. M. Mahim, submitted).

- Berry-phase polarization constants of AlN and GaN (PBEsol), zinc-blende
  reference check, piezoelectric constants with relaxed ions, C13/C33.
- Electron-counting slab test of the face charge.
- Exact first-order decomposition of the bound charge at relaxed interfaces
  into coherent, proper-piezoelectric and misfit-line parts, with tests.
- Schroedinger-Poisson analysis of the AlGaN/GaN series of Shen et al. (2000),
  line charge from density and mobility, sensitivity tests.
- Joint fit of the calibration and the line charge with error bars (labplan),
  including the uncertainty of the measured relaxation.
- Test of a common parallel channel as the origin of the extra 300 K
  electrons of the Shen series, and the 300 K analysis with it removed.
- Analysis of the independent AlGaN/GaN series of Hiroki et al. (2002): the
  relaxation each line charge needs, and the line charge allowed by the
  relaxation read from their X-ray map.
- Electron-counting slabs of four and six formula units for both AlN and GaN.
- Link to the GaN/AlN hole gas of Mahim, Mohsin and Rahman, Phys. Rev. B 114,
  L291304 (2026), with an independent recomputation of its hole gas by
  kpenvelope.
