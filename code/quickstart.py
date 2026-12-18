"""quickstart.py -- analyse the shipped demo event with the shipped model.

    python quickstart.py

Steps: (1) sweep the chirp-mass prior to find the reference chirp mass,
(2) draw posterior samples from the network, (3) importance-sample them
against the exact likelihood.
"""
import time, numpy as np, torch
import toybns as t, infer

torch.manual_seed(0)
R = "../data/results/"
d = torch.tensor(np.load(R + "demo_data.npy"))                 # simulated event, 2,817 complex bins
truth = [1.1975, 0.8, 40.0, -0.87, 1.0, 0.01]                  # parameters used to simulate it (DEMO in evaluate.py)
names = ["chirp mass", "mass ratio", "distance", "cos(inclination)", "phase", "time"]

model = infer.load("het")

t0 = time.time(); mct = infer.chirp_mass_scan(model, "het", d); t_scan = time.time() - t0
print("chirp-mass sweep: reference chirp mass %.4f (true %.4f), %.1f s" % (mct, truth[0], t_scan))

r = infer.importance_sample(model, "het", d, mct, n=20000)
print("20,000 samples from the network in %.1f s; with importance sampling %.1f s" % (r["t_net"], r["t_total"]))
print("effective samples %.0f (efficiency %.1f %%), ln Bayes factor %.2f +- %.2f" % (r["neff"], 100 * r["eff"], r["logZ"], r["dlogZ"]))

th, w = r["theta"], r["weights"]
print("\n%-18s %10s %10s %10s" % ("parameter", "true", "mean", "std"))
for i in (0, 1, 2):
    m = (w * th[:, i]).sum(); s = np.sqrt((w * (th[:, i] - m) ** 2).sum())
    print("%-18s %10.4f %10.4f %10.4f" % (names[i], truth[i], m, s))
print("P(cos(inclination) > 0) = %.2f   (0.5 expected: one detector cannot tell the sign)" % w[th[:, 3] > 0].sum())
