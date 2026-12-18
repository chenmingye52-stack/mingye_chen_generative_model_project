"""make_example_data.py -- write a small, fixed sample of simulated data to ../data/.

The networks are trained on data that are simulated on the fly (512 new
simulations per training step, never stored). This script writes 300
simulations drawn with exactly the same simulator, priors and preprocessing,
so that the data can be inspected without running anything else.

    python make_example_data.py            # -> ../data/example_simulations.npz
"""
import os, numpy as np, torch
import toybns as t, npe

N, SEED = 300, 2026
rng = np.random.default_rng(SEED)
gen = torch.Generator().manual_seed(SEED)

mct = rng.uniform(*t.MC_HYPER, N)                      # prior centre (reference chirp mass)
theta = t.sample_prior(N, mct, rng)                    # (Mc, q, dL, cos_iota, phi_c, t_c)
fmax = np.full(N, t.F_HI)                              # half of the examples are "pre-merger"
pm = rng.uniform(size=N) < npe.P_PREMERGER
fmax[pm] = rng.uniform(npe.FMAX_MIN, t.F_HI, pm.sum())

h = t.waveform_torch(torch.tensor(theta))              # whitened signal, complex, (N, 2817)
d = h + t.noise_torch(N, gen=gen)                      # + white Gaussian noise, unit variance per component
x = npe.preprocess(d, mct, fmax, "het")                # heterodyned, multibanded, masked network input
snr = t.snr_torch(h).numpy()

os.makedirs("../data", exist_ok=True)
np.savez("../data/example_simulations.npz",
         theta=theta.astype(np.float64), theta_names=np.array(["chirp_mass", "mass_ratio", "distance", "cos_inclination", "phase", "time"]),
         mct=mct, fmax=fmax, snr=snr.astype(np.float32),
         freqs=t.FREQS, band_lo=npe.BAND_LO, band_hi=npe.BAND_HI,
         signal=h.numpy().astype(np.complex64), data=d.numpy().astype(np.complex64), network_input=x.numpy())
print("wrote ../data/example_simulations.npz:", N, "simulations; median SNR %.1f" % np.median(snr))
