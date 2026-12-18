"""Figure: heterodyning + multibanding of a toy BNS signal (analogue of paper Fig. 4a)."""
import numpy as np, torch, toybns as t, npe
from style import *
th = np.array([[1.1975, 0.8, 40., -0.87, 1.0, 0.01]])
h = t.waveform_torch(torch.tensor(th))[0].numpy()
mct = 1.1990
het = h * np.exp(1j * t.phase0(t.FREQS, mct))
comp = (het @ npe._C) / np.sqrt(npe.WIDTHS)       # band means
fc = (npe.BAND_LO + npe.BAND_HI) / 2
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.3), gridspec_kw=dict(width_ratios=[1.4, 1]))
ax = axs[0]
ax.plot(t.FREQS, h.real, color=BLUE, lw=0.6, label="raw signal (Re $h$)")
ax.plot(t.FREQS, het.real, color=ORANGE, lw=1.8, marker=".", ms=4, label=r"heterodyned, $\tilde{\mathcal{M}}$=%.4f" % mct)
ax.set_xlim(40, 44); ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("whitened strain")
ax.set_title("Zoom 40–44 Hz (one dot = one frequency bin)", fontsize=11, loc="left")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=9)
ax = axs[1]
ax.plot(t.FREQS, het.real, color=ORANGE, lw=1.0, label="heterodyned (2817 bins)")
ax.plot(fc, comp.real, "o", ms=2.5, color=DBLUE, label="multibanded (%d bins)" % npe.NB)
for f in [55, 70, 90]:
    pass
ax.set_xlabel("Frequency (Hz)"); ax.set_title("Full band: compressed %.1f$\\times$" % (t.NF / npe.NB), fontsize=11, loc="left")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=9)
plt.tight_layout(); plt.savefig("../figures/compression.pdf"); plt.savefig("../figures/compression.png", dpi=150)
