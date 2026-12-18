# An application of simulation-based inference: real-time inference for neutron-star mergers with DINGO-BNS

Course project on

> M. Dax et al., "Real-time inference for binary neutron star mergers using machine learning",
> *Nature* **639**, 49-53 (2025). https://doi.org/10.1038/s41586-025-08593-z

The paper (DINGO-BNS) infers all parameters of a binary neutron star merger from
gravitational-wave data in about one second, using neural posterior estimation.
This repository rebuilds the **core steps of that method at small scale**, checks
them against an exact classical sampler, and tries one variation: replacing the
normalizing flow by a diffusion model.

**This is not a reproduction of the paper's numbers.** The physics is heavily
simplified so that everything trains on a CPU in about an hour. See
"What is and is not reproduced" below.

The project report (PDF and LaTeX source) is in [`paper/`](paper/).

## The steps that are implemented

| step | paper | here |
|---|---|---|
| 1. Heterodyning | divide out the leading-order chirp phase using a rough chirp mass | `npe.preprocess` |
| 2. Multibanding | average neighbouring frequency bins where the signal is smooth | `design_bands.py`, `npe.py` |
| 3. Prior conditioning | one network for many narrow chirp-mass priors, plus a sweep to find the right one | `npe.simulate_batch`, `infer.chirp_mass_scan` |
| 4. Frequency masking | zero the frequencies that have not arrived yet (pre-merger inference) | `npe.preprocess` |
| 5. Network | embedding network + conditional normalizing flow | `npe.NPE` |
| 6. Importance sampling | reweight network samples with the exact likelihood; gives the evidence | `infer.importance_sample` |

## What is and is not reproduced

| | paper | this repository |
|---|---|---|
| detectors | 3 (LIGO Hanford, LIGO Livingston, Virgo) | 1 |
| noise | measured detector noise spectra | white Gaussian noise |
| waveform | precessing spins and tides | leading-order inspiral phase (to 1PN), Newtonian amplitude |
| parameters | 17 | 6: chirp mass, mass ratio, distance, cos(inclination), phase, time |
| data | hundreds of seconds, about 20 Hz to above 1 kHz | 32 s, 40 to 128 Hz, 2,817 frequency bins |
| compression | about 100x | 4.3x (2,817 to 657 bins) |
| training | 3e7 simulations, 5 to 7 days on one H100 GPU | 7.7e6 simulations, about 75 min on 2 CPU threads |
| importance-sampling efficiency | 31 to 63 % on average | 1 to 2 % |

With one detector there is no sky map, and the sign of cos(inclination) cannot
be determined, so the posterior has two mirror-image modes.

## Results of the shipped run

Demo event: a simulated GW170817-like signal with signal-to-noise ratio 35.

| check | result |
|---|---|
| speed | 10,000 posterior samples in 0.9 s; chirp-mass sweep in 0.6 s |
| exactness | ln Bayes factor 562.06 +- 0.02 (400,000 importance samples) against 562.01 and 561.81 (+- 0.09) from two nested-sampling runs |
| calibration | P-P test on 200 simulated events passes (combined KS p = 0.64) |
| heterodyning | median importance-sampling efficiency 2.1 % with heterodyning, 0.02 % without |
| pre-merger | chirp-mass uncertainty shrinks about 4x from 20 s to 2 s before merger |

Flow against diffusion against flow matching, same simulator and same 7.7e6 simulations:

| | flow | diffusion (EDM) | flow matching |
|---|---|---|---|
| validation -log q (64 ODE steps) | -0.42 | -0.38 | -0.29 |
| median importance-sampling efficiency, 80 events | 1.8 % | 1.7 % | 1.3 % |
| demo event efficiency | 1.0 % | 0.3 % | 0.3 % |
| demo event ln Bayes factor | 562.10 +- 0.07 | 561.96 +- 0.13 | 561.96 +- 0.12 |
| P-P test, combined KS p | 0.64 | 0.12 | 0.41 |
| 10,000 samples, 4 CPU threads | 0.7 s | 3.3 s | 2.6 s |
| 10,000 samples with densities | 0.8 s | 41 s | 41 s |

Accuracy is close to a tie; the flow is far cheaper once densities are needed for
importance sampling. Caveats: one training run per model, so differences of a few
tenths of a percent are not significant, and the diffusion density depends mildly
on the number of ODE steps (-0.49 at 32 steps, -0.38 at 64).

## Layout

```
code/       all scripts, the trained models (model_*.pt), training logs
figures/    all figures (PDF and PNG)
data/       a small sample of simulated data, and in data/results/ the posterior
            samples and summary numbers behind every figure and table (see data/README.md)
paper/      the project report: PDF and its LaTeX source (compile main.tex with pdfLaTeX + biber)
```

Scripts use paths relative to `code/`, so run them from inside that folder.

## Install

```
pip install -r requirements.txt
```

Python 3.10 or newer. No GPU is needed.

## Quick start with the shipped models

```
cd code
python make_example_data.py      # writes data/example_simulations.npz
python quickstart.py             # analyses the demo event in well under a minute
python make_figs.py              # redraws the main figures from data/results/
```

## Reproduce everything from scratch

```
cd code
python design_bands.py                                   # multibanding bands -> band_widths.npy

# normalizing-flow networks: with heterodyning ("het") and without ("raw")
NTHREADS=2 python train.py het 9000
NTHREADS=2 python train.py raw 9000
RESUME=31 LR=4e-4 python train.py het 6000              # second round, lower learning rate
RESUME=31 LR=4e-4 python train.py raw 6000

python evaluate.py demo                                  # demo event: network, importance sampling, nested sampling
python demo_more_is.py                                   # 400,000 importance samples for the demo event
python dyn2.py                                           # second nested-sampling run, different sampler
python collect_dynesty.py                                # combine the two nested-sampling runs
python evaluate.py population premerger                  # 200 simulated events, pre-merger study

# diffusion and flow-matching variants
python train_diff.py edm 15000
python train_diff.py fm 15000
for k in nsf edm fm; do python evaluate_diff.py demo $k; python evaluate_diff.py pop $k; done
python compare_nll.py

# figures and the numbers quoted in the report
python fig_compression.py && python make_figs.py && python make_figs_diff.py
python fig_steps.py && python fig_chirp_fd.py
python export_numbers.py && python export_numbers_diff.py && python export_numbers_steps.py
```

Each training run takes about 75 minutes on 2 CPU threads. Training overwrites
the shipped `model_*.pt` files. Random seeds are fixed in the scripts, but
results can differ slightly between machines and library versions.

## Files in `code/`

| file | what it does |
|---|---|
| `toybns.py` | waveform, priors, exact likelihood, noise |
| `design_bands.py` | chooses the multibanding bands empirically |
| `npe.py` | preprocessing (heterodyne, compress, mask), embedding network, neural spline flow |
| `train.py` | trains the flow-based networks |
| `infer.py` | chirp-mass sweep, sampling, importance sampling, evidence |
| `baseline_dynesty.py`, `dyn2.py`, `collect_dynesty.py` | nested sampling with the exact likelihood (two runs, then combined) |
| `evaluate.py`, `demo_more_is.py` | demo event, population test, pre-merger study |
| `diffusion.py`, `train_diff.py` | diffusion (EDM) and flow-matching posteriors |
| `evaluate_diff.py`, `compare_nll.py` | flow against diffusion against flow matching |
| `make_figs.py`, `make_figs_diff.py`, `fig_compression.py` | result figures |
| `fig_steps.py`, `fig_chirp_fd.py` | illustrations of the method steps |
| `export_numbers*.py` | write `data/results/numbers.tex` |
| `make_example_data.py`, `quickstart.py` | example data and a minimal demo |
| `logs/` | console output of the shipped training and evaluation runs |

## References

- M. Dax et al., Real-time inference for binary neutron star mergers using machine learning, Nature 639, 49 (2025).
- M. Dax et al., Real-time gravitational wave science with neural posterior estimation, Phys. Rev. Lett. 127, 241103 (2021).
- M. Dax et al., Neural importance sampling for rapid and reliable gravitational-wave inference, Phys. Rev. Lett. 130, 171403 (2023).
- K. Cranmer, J. Brehmer, G. Louppe, The frontier of simulation-based inference, PNAS 117, 30055 (2020).
- T. Karras et al., Elucidating the design space of diffusion-based generative models, NeurIPS (2022).
- J. Wildberger et al., Flow matching for scalable simulation-based inference, NeurIPS (2023).
- The official DINGO code: https://github.com/dingo-gw/dingo

The networks use [zuko](https://github.com/probabilists/zuko) for the neural spline flow
and [dynesty](https://github.com/joshspeagle/dynesty) for nested sampling.
