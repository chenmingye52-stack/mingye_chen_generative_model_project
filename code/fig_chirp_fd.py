"""fig_chirp_fd.py -- four-panel picture for slide 5: the same idealised chirp
(1) in time, (2) its frequency versus time, (3) after the Fourier transform,
(4) after heterodyning. Leading-order (Newtonian) inspiral, stationary-phase
formula for the frequency domain. The chirp is scaled so that the sweep from
about 4 Hz to 30 Hz takes 13 s; it is an illustration, not a neutron-star signal."""
import json, numpy as np
from style import *
GREEN = "#3B8F5A"; LIGHT = "#C9CFD6"
F = "../figures/"; R = "../data/results/"
plt.rcParams.update({"font.size": 9.5})
TS = 10

# chirp-mass time scale M = G*Mc/c^3 chosen so that 5 Hz is reached 8 s before merger
tau_of_f = lambda f, M: 5.0 / 256.0 * (np.pi * f) ** (-8.0 / 3.0) * M ** (-5.0 / 3.0)
M = (5.0 / (256.0 * 8.0 * (np.pi * 5.0) ** (8.0 / 3.0))) ** 0.6           # seconds
f_of_tau = lambda tau: (5.0 / (256.0 * tau)) ** 0.375 * M ** (-0.625) / np.pi
phi_of_tau = lambda tau: -2.0 * (tau / (5.0 * M)) ** 0.625               # GW phase
segs = [(5.0, 6.0, GREEN, "-"), (20.0, 21.0, ORANGE, "--")]
dur = [float(tau_of_f(a, M) - tau_of_f(b, M)) for a, b, _, _ in segs]

fig, axs = plt.subplots(2, 2, figsize=(6.9, 3.15), gridspec_kw=dict(width_ratios=[1, 1]))

# 1. time domain
ax = axs[0, 0]
tau = np.linspace(13.0, tau_of_f(30.0, M), 20000)
amp = f_of_tau(tau) ** (2.0 / 3.0); amp /= amp.max()
h = amp * np.cos(phi_of_tau(tau))
ax.plot(np.r_[-tau, -tau[-1], 0.3], np.r_[h, 0, 0], color=GREY, lw=0.7)
for a, b, c, ls in segs:
    m = (tau <= tau_of_f(a, M)) & (tau >= tau_of_f(b, M))
    ax.plot(-tau[m], h[m], color=c, lw=1.0)
ax.set_xlim(-13, 0.3); ax.set_ylim(-1.15, 1.15); ax.set_ylabel("strain $h(t)$")
ax.set_title("1  Time axis: what the detector records", fontsize=TS, loc="left")
ax.set_xticks([-12, -10, -8, -6, -4, -2, 0])
ax.set_xticklabels([])

# 2. frequency versus time
ax = axs[1, 0]
ax.plot(-tau, f_of_tau(tau), color=GREY, lw=1.6)
a, b, c, _ = segs[0]; m = (tau <= tau_of_f(a, M)) & (tau >= tau_of_f(b, M))
ax.plot(-tau[m], f_of_tau(tau[m]), color=c, lw=3.5, solid_capstyle="round")
ax.plot([-tau_of_f(20.5, M)], [20.5], "o", color=ORANGE, ms=7, mec="white", mew=1.2)
ax.set_xlim(-13, 0.3); ax.set_ylim(0, 31); ax.set_xlabel("time before merger (s)"); ax.set_ylabel("frequency (Hz)")
ax.set_title("2  Frequency at each moment", fontsize=TS, loc="left")
ax.set_xticks([-12, -10, -8, -6, -4, -2, 0]); ax.set_yticks([0, 10, 20, 30])

# 3. frequency domain (stationary-phase formula, time origin at the merger)
ax = axs[0, 1]
f = np.linspace(4.5, 28.0, 12000)
psi = lambda f, M: 3.0 / 128.0 * (np.pi * M * f) ** (-5.0 / 3.0)
A = (f / f[0]) ** (-7.0 / 6.0)
hf = A * np.exp(-1j * psi(f, M))
ax.plot(f, hf.real, color=GREY, lw=0.8)
for a, b, c, ls in segs:
    m = (f >= a) & (f <= b)
    ax.plot(f[m], hf.real[m], color=c, lw=1.6 if ls == "--" else 1.0, ls=ls)
ax.set_xlim(4.5, 28); ax.set_ylim(-1.15, 1.15); ax.set_ylabel(r"Re $\tilde h(f)$")
ax.set_title("3  Frequency axis: Fourier transform", fontsize=TS, loc="left")
ax.set_xticklabels([])

# 4. heterodyned with a reference chirp mass that is 0.1% off
ax = axs[1, 1]
Mref = M * 1.001
het = hf * np.exp(1j * psi(f, Mref))
ax.plot(f, hf.real, color=LIGHT, lw=0.6)
ax.plot(f, het.real, color=BLUE, lw=2.0)
ax.set_xlim(4.5, 28); ax.set_ylim(-1.15, 1.15); ax.set_xlabel("frequency (Hz)"); ax.set_ylabel(r"Re $\tilde h_\mathrm{het}(f)$")
ax.set_title("4  After heterodyning: smooth", fontsize=TS, loc="left")

from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], color=GREEN, lw=2.5, label="5–6 Hz: lasts about %.0f s (early)" % dur[0]),
                    Line2D([], [], color=ORANGE, lw=2.5, ls="--", label="20–21 Hz: lasts about %.2f s (near merger)" % dur[1])],
           loc="upper center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, 1.08), handlelength=2.6)
plt.tight_layout(h_pad=0.5, w_pad=1.6)
plt.savefig(F + "chirp_fd.pdf"); plt.savefig(F + "chirp_fd.png", dpi=150); plt.close("all")

ncyc = lambda a, b: float((psi(a, M) - psi(b, M)) / (2 * np.pi))
out = dict(chirp_mass_msun=float(M / 4.925491e-6), dur_5_6=dur[0], dur_20_21=dur[1],
           fd_cycles_5_6=ncyc(5, 6), fd_cycles_20_21=ncyc(20, 21), fd_cycles_total=ncyc(4.5, 28),
           het_cycles_total=float(abs((psi(4.5, M) - psi(4.5, Mref)) - (psi(28, M) - psi(28, Mref))) / (2 * np.pi)))
json.dump(out, open(R + "chirp_fd_info.json", "w"), indent=1); print(out)
