# Data

Nothing in this project uses detector data. Every data set is simulated with
`code/toybns.py`: a simplified inspiral signal plus white Gaussian noise
(one detector, 40 to 128 Hz, 32 s, 2,817 complex frequency bins).

## Training data

The networks were trained on **7.7 million simulations that were generated on
the fly** (512 new simulations per training step, 15,000 steps) and never
written to disk. Stored at full resolution they would take roughly 170 GB. To regenerate them, run
the training commands in the top-level README; the random seeds are fixed in
`code/train.py` and `code/train_diff.py`.

## `example_simulations.npz`

300 simulations drawn with the same simulator, priors and preprocessing as the
training data, written by `code/make_example_data.py`.

| array | shape | meaning |
|---|---|---|
| `theta` | (300, 6) | true parameters: chirp mass, mass ratio, distance, cos(inclination), phase, time |
| `theta_names` | (6,) | names of the columns of `theta` |
| `mct` | (300,) | reference chirp mass (centre of the narrow prior) |
| `fmax` | (300,) | highest frequency kept; below 128 Hz for "pre-merger" examples |
| `snr` | (300,) | signal-to-noise ratio of the full signal |
| `freqs` | (2817,) | frequency of each native bin in Hz |
| `signal` | (300, 2817) complex | whitened signal without noise |
| `data` | (300, 2817) complex | signal plus noise: what a detector would record |
| `network_input` | (300, 1314) | heterodyned, multibanded, masked data as fed to the network (657 real parts, then 657 imaginary parts) |
| `band_lo`, `band_hi` | (657,) | first and last native frequency of each compressed bin |

```python
import numpy as np
z = np.load("data/example_simulations.npz")   # from the repository root
print(z["theta"][0], z["data"].shape)
```

## Data behind the results

These live in `data/results/`:

| file | meaning |
|---|---|
| `demo_data.npy` | the simulated GW170817-like event analysed in the report (2,817 complex bins) |
| `demo.json` | summary numbers of every analysis of it (the true parameters are `DEMO` in `code/evaluate.py`) |
| `demo_het.npz` | 400,000 weighted posterior samples for that event (network + importance sampling) |
| `demo_raw.npz` | the same for the network trained without heterodyning |
| `demo_dynesty_robust.npz`, `demo_dynesty_rslice.npz`, `demo_dynesty.npz` | nested-sampling posteriors for that event: two runs with different samplers, and both combined |
| `demo_nsf20k.npz`, `demo_edm.npz`, `demo_fm.npz` | posterior samples from the flow, diffusion and flow-matching models |
| `population.json`, `pop_*.json` | 200 (and 80) simulated events: true parameters, efficiencies, P-P ranks |
| `pm_*.npz`, `premerger.json` | pre-merger posteriors, 20 s to 0 s before merger |
| `compare_*.json`, `steps_info.json`, `chirp_fd_info.json` | numbers behind the comparison table and the illustration figures |
| `numbers.tex` | every number quoted in the report, as LaTeX macros |
