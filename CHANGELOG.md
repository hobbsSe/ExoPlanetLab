# Changelog

Notable changes to ExoPlanetLab.

## 1.2.0 (2026-12-04)

Fits of several companions with relative astrometry and radial velocities.

### Changed
- Fits of two or more companions with relative astrometry give different
  results from 1.1: the host's reflex due to inner companions is now in the
  model by default (`relast_reflex`, below). `relast_reflex = 0` reproduces
  1.1. Fits of one companion are unchanged.
- The "FROZEN CHAIN" warning now needs both a low acceptance fraction (< 5 %)
  and a failed autocorrelation check. A run with low acceptance that passes
  the check gets a one-line note instead. When the autocorrelation times
  cannot be estimated reliably, their raw values are listed per parameter,
  so the ones that limit the run are visible.

### Added
- Relative astrometry of more than one companion: the position of an outer
  companion relative to its host now includes the host's reflex due to the
  companions inside its orbit (hierarchical orbits; `orbit.inner_reflex_vec`).
  Before, each companion's relative orbit ignored the other companions. For
  beta Pic the reflex due to c is ~0.7 mas, several times the errors of the
  GRAVITY positions of b. Setting `relast_reflex` (default 1; 0 gives the
  1.1 model). Exact for any number of companions in the Jacobi hierarchy
  (tested with three). The total mass from an outer companion's relative
  orbit includes the companions inside it; `summary.txt` says so. User
  guide, Eq. (relast_reflex).
- Setting `start_orbits` (a CSV file, one row P, e, T0, A, B, F, G per
  companion): start a fixed-N fit from given orbits instead of the peels and
  the ranked starts, for companions known from radial velocities or imaging
  better than from the epoch astrometry alone (as for beta Pic b and c).
- `rv_coupled` for more than one companion: the first companion's K stands
  for the parallax as before, and every other |K| follows from its own
  astrometric orbit and that parallax. Only the sign of those K parameters
  is used (the node); the posterior samples carry the implied values. Before,
  the option stopped with more than one companion. User guide,
  Sect. (rv_coupled). Tested against the mass function of a two-companion
  hierarchy (`orbit.coupled_k_matrix`).
- Settings `hip_frame_sigma` and `hip_spin_sigma`: the widths of the priors
  on the Hipparcos-Gaia frame offset (default 0.6 mas) and spin (default
  0.25 mas/yr); 0 fixes a term at zero. Over the 26 years between the
  missions the spin can take up part of a long-period companion's signal,
  so its prior affects the companion's mass. User guide, Sect. (hipparcos).

## 1.1.1 (2026-12-03)

Fixes of the three issues reported on GitHub, and of a new incompatibility.

### Fixed
- `gaiasupdate` 1.x (released after 1.1.0) changed the internals the residual
  step uses, so a fresh installation could not read DR4 epoch astrometry.
  The dependency is now `gaiasupdate>=0.1.2,<1.0`.
- `sigma_inst` (noise of simulated data) and `ti_max` (bound of the
  Thiele-Innes prior) are now settings; before, `EXOPLANETLAB_SIGMA_INST` and
  `EXOPLANETLAB_TI_MAX` were echoed by `epl.py` but had no effect (issue #1).
  `epl.py` now marks an `EXOPLANETLAB_*` variable of the environment that the
  code does not read as "NOT A SETTING, ignored" and warns. Walker start
  values beyond a prior bound are now moved just inside it
  (`solver_emcee.clip_inside`), so a tight `ti_max` no longer stops the run
  with "zero spread".
- Figures no longer fail when a `matplotlibrc` sets `text.usetex`: the plot
  text uses mathtext instead of Unicode symbols, and LaTeX rendering is
  switched off for the lab's figures (issue #2).
- The signal screen could hang with no CPU use on macOS with numpy from pip
  or uv (issue #3). Such numpy uses Apple's Accelerate, whose threads do not
  survive `fork`: a worker forked after the main process has used it
  crashes (reproduced: exit code -11), and `multiprocessing.Pool` then waits
  for ever. Accelerate is now kept single-threaded
  (`VECLIB_MAXIMUM_THREADS=1`, set before numpy is loaded). As a safety net,
  each run tests a forked worker at start-up and uses one process if it
  fails (`fork_check`), and the screen's pools have a time limit
  (`pool_timeout`, 600 s) after which the work continues in one process.

### Added
- Exercises 2 and 6 of the guide give commands (`--set sigma_inst=...`,
  `--set ti_max=...`); troubleshooting entries for a hang and for LaTeX
  errors.

## 1.1.0 (2026-12-03)

Gaia DR4 epoch astrometry from the Gaia Archive.

### Added
- Gaia DR4 epoch astrometry from the Gaia Archive: with
  `source_mode = "gaia_dr4"` and no `dr4_file`, the file of the source is
  downloaded (DataLink, `EPOCH_ASTROMETRY`, Gaia DR4) and cached
  (`dr4_cache`, default `~/.cache/exoplanetlab/dr4`); later runs need no
  network. `gaia_dr4_epoch.fetch_epoch_astrometry`, `read_epoch_votable`
  (Archive and pre-release layouts), `REQUIRED_COLUMNS`. A failed download
  is tried three times in all; a file without a needed column is refused.
- `Tools/fetch_dr4.py` and `gaia_dr4_epoch.fetch_epoch_astrometry_many`:
  download many sources into the cache, 100 per request (`--chunk`),
  skipping cached ones; a source that fails does not stop the others.
- `const.GAIA_RELEASE` (`'gaiadr4'`) selects the Archive schema of the
  catalogue queries; `'gaiadr3'` gives the queries of 1.0.0.
- Tests: `tests/test_dr4_fetch.py`, `tests/test_crossmatch.py`
  (`EXOPLANETLAB_NETWORK_TESTS=1` adds a real download).

### Changed
- `SOURCE_MODE = 'gaia_dr4'` no longer requires `dr4_file`.
- `hipparcos.gaia_crossmatch` queries DR4: the radial velocity comes from the
  DR4 `gaia_source`, and the HIP number from the DR3 Hipparcos cross-match via
  `gaiadr4.dr3_neighbourhood` (DR4 has no Hipparcos cross-match). This route
  is not yet verified on a real Hipparcos star; give `hip_id` (and `hip_rv`)
  to bypass it.
- `generate_sources.query_gaia_source` queries DR4 by default (argument
  `release`) and returns the `solution_type` of each orbital solution.

### Checked
- For all 12 pre-release sources the DR4 epoch astrometry gives exactly the
  pre-release residuals, errors and projections; a Gaia BH3 fit with the same seed gives identical
  posterior samples in the modes `gaia_dr4` and `gaia_dr4_prerelease`.

## 1.0.0 (2026-11-10)

First public release.

### Added
- `epl.py`: run from a configuration file (TOML) and/or the command line;
  setting names are checked. Example configurations in `examples/`.
- Settings `rv_file`, `m_star_msun`, `parallax_mas`, `m_star_sigma`,
  `parallax_sigma` (previously edited in `ExoPlanetLab.py`).
- `pyproject.toml` (dependencies), `README.md`, `CITATION.cff`. The README
  describes the reference runs (`Tools/jobs_reference.txt`) and their
  results: the simulated two-planet system with every sampler, with run
  times, and the three DR4 pre-release sources with published orbits;
  and the injection tests (detection, calibration, false detections).
- Upper limits on undetected companions against period, without sampling
  (`limits.py`, `Tools/upper_limits.py`); `Tools/scaling_benchmark.py`.
- Ranked starting candidates: for one orbit from the screen's detections and
  the distinct peaks of its first periodogram; for two or more orbits from a
  beam search over periodogram peaks (`start_search`). `seed_rank` starts from
  the k-th candidate; `stop_after_start` prints them and stops.
- Acceleration (7- and 9-parameter) and scan-angle harmonic models, alone and
  inside an orbit fit (`astro_accel`, `astro_harm`); linear RV trend
  (`rv_trend`).
- Evidence ladder for the number of companions (`evidence`, `n_fit`), with a
  bridge-sampling estimate and a stability test; evidence on the normalised
  prior from the nested samplers.
- Robust (Student-t score) signal screen (`screen_robust`).
- Relative (imaging) astrometry of a resolved companion (`relast_mode`,
  `relast_file`), with a fitted imaging jitter (`relast_jitter`, on by default
  for data from a file) and the companion's mass for a given flux ratio
  (`relast_flux_ratio`); `make_injection_jobs.py --relast`.
- RV amplitude tied to the astrometric orbit for a dark companion
  (`rv_coupled`); `Tools/coupled_k.py` gives the same from an existing fit by
  importance sampling. With K free the inclination comes from the
  astrometric orbit alone. For a nearly face-on orbit that bounds it only
  from above, so the mass from K and i follows the orientation prior. The
  coupling lets the radial velocities fix the inclination as well. For
  HD 114762 the mass is 133 (+124/−46) M_Jup with K free, against a published
  225 ± 14; with `rv_coupled` the fit gives i ≈ 3.5° and about 240 M_Jup.
- Diagnostics of the DR4 residuals (`Tools/noise_diagnostics.py`); experimental
  error factors per gate (`astro_gate_f`).
- Checks used in the paper: coverage of the upper limits on injected companions
  (`Tools/limits_coverage.py`); chi2/dof of the orbit fits and within transits
  (`Tools/excess_noise_chi2.py`); chi2 of published orbits held fixed, with and
  without the projection (`Tools/published_orbit_chi2.py`); the effect of the
  pseudo-colour prior on the projection (`Tools/projection_prior_check.py`).
- `Tools/coupled_k.py --name` reads runs with other names (e.g. `EVRV-{tag}-N1`).
- Reversible-jump solvers: the autocorrelation time of the cold chain at the
  most probable number of planets is measured and printed with the effective
  number of samples and the sampling error of a reported median. Three
  estimates are given: per walker, from the scatter of the walker means, and
  for all walkers together. The walkers are not independent, and only the
  third gives the error of a reported value: on the two-planet reference case
  it is about 400 steps against 115 per walker (measured on a chain of 40,000
  steps), which means about 1000 effective samples of the standard 400,000
  and an error of 0.04 sigma on a median; the chain of 40,000 steps gives
  0.02 sigma. `T0` is folded to one orbital cycle before the measurement.
  `EXOPLANETLAB_RJ_SAVE_CHAIN=<file.npy>` saves the chain used.
- Run seed and `run_info.json` for every run; unit tests and a CI workflow.
- `Tools/rerun.py`: repeat a run from the `run_info.json` in its `Results/`
  folder, with the recorded settings and seed, in a fresh process without the
  settings of the calling shell. `--set KEY=VALUE` changes a setting
  (`KEY=` removes it), `--tag` names the new folder, `--dry-run` prints the
  command. A run that used one core gets one BLAS thread again. It notes when
  the git commit or a package version differs from the recorded one, or when
  the original run did not finish.
- `sim_n`: simulate only the first one or two planets of the simulated system.
- `priors.py`: the priors of the orbital elements as a module, with tests.

### Changed
- `run_info.json` is written when a run starts and again when it ends, with a
  `finished` field, so a run that stopped can also be repeated.
- Settings that cannot work together now stop the run before its `Results/`
  folder is created: a simulated source with external RVs but no `rv_file`, a
  missing RV file, an unknown or unsupported `orient_prior`, nested-sampler
  evidence with relative astrometry, and an invalid `orbit_separation`. The
  message for `orient_prior = "isotropic"` names the solvers that support it
  (`emcee` and `nessai`, and `dynesty` with `evidence`).
- Source modes: `gaia_dr4` reads Gaia DR4 epoch astrometry for a source from a
  DR4 epoch-astrometry file (`dr4_file`, required) in the format of the
  pre-release export; `gaia_dr4_prerelease` is the same with the pre-release
  export. The two modes share everything else (projection, Student-t default,
  injections, Hipparcos, orbit-corrected single-star terms).
- Removed the `gaia` mode. Gaia DR3 published no epoch astrometry, so it could
  only simulate data from a DR3 orbital solution; its astrometric error term
  (sigma_astro) went with it. An unknown `source_mode` now stops at once.
- `campbell_elements` and `orbit.omega_from_ti` return a consistent
  (omega, Omega) pair with Omega in [0, 180) deg.
- Default store of the tempered sampler capped at 2 GB per run
  (`pt_store_max_gb`, was 8).
- Reversible-jump solvers, default weights of the in-model moves: the
  differential-evolution move, accepted 0.04-0.05 of the time, has weight
  0.10 (was 0.45 in `rjmcmc`, 0.30 in `rjflow`); the KDE and flow moves have
  0.65. `rjmcmc` takes 30 min on the reference case, from 26.

### Fixed
- Reversible-jump solvers (`rjmcmc`, `rjflow`): the cold-chain in-model
  acceptance on the two-planet reference case was 0.02. It is now 0.36
  (`rjmcmc`) and 0.39 (`rjflow`). The causes, in order of effect:
  - The KDE and flow moves drew one planet from its own distribution while
    the other planets stayed fixed. The planets are correlated in the joint
    posterior (coefficients up to 0.96), so the region allowed for one planet
    given the other is 3% of the volume of its own distribution, and 2% of
    the proposals were accepted. Each planet is now drawn given the others
    (`_SourceConditioner`; `EXOPLANETLAB_RJ_CONDITIONAL=0` restores the old
    moves). KDE move 0.02 to 0.46, flow move 0.01 to 0.53.
  - The flow was trained for 800 epochs on 2000 samples and learned the
    individual samples. Training now stops when the loss on a held-out fifth
    stops improving (`EXOPLANETLAB_RJ_FLOW_PATIENCE`, 40 epochs), and the
    linear correlations are removed before training. Training time per flow
    went from 70 s to about 2 s.
  - The Gaussian move capped the condition number of its covariance in raw
    units, used one covariance for all planets and one step factor for all
    temperatures. It now has a covariance per planet and a step factor per
    temperature, and draws through the correlation matrix (0.00 to 0.21).
  - The KDE bandwidth factor was 0.25; it is now Scott's rule
    (`EXOPLANETLAB_RJ_KDE_BW`).
  - The flow's standardisation added an absolute 1e-8 to every spread.
- Reversible-jump solvers: the parameter tables, the corner plots, the saved
  samples and the best fit were taken from the emcee warm-up at the known
  number of planets, because the chain of the reversible-jump stage used to
  stand still. They are now taken from that chain when its cold-chain
  in-model acceptance is at least 0.05, and the output says which was used
  (`EXOPLANETLAB_RJ_REPORT` = `chain` or `warmup` forces one). On the
  reference case the two agree to a small fraction of the intervals.
- Reversible-jump solvers: warm-start samples far below the best
  ln-probability (walkers in a secondary maximum) are not passed on to the
  proposals.
- Reversible-jump solvers: the best-fit period was converted from its
  logarithm twice, because the best-fit vector was a view of the sample array
  that is converted in place. This affected the plots that use the best fit
  of the reversible-jump stage, extra planets beyond the warm start, and runs
  without the warm start; the reported tables were not affected.
- `solver_rjmcmc.py`, `solver_rjflow.py`: print the cold-chain acceptance of
  each in-model move and the step factor of each temperature.
