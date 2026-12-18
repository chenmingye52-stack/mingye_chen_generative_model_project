"""fig_steps.py -- illustrations of the DINGO-BNS processing steps on the toy signal:
chirp_time, fd_raw, heterodyne, multiband, masking, prior_cond  (all from toybns.py)."""
import json, numpy as np, torch
from style import *
import toybns as t, npe
F = "../figures/"; R = "../data/results/"
TH = np.array([[1.1975, 0.8, 40., -0.87, 1.0, 0.01]]); MC = TH[0, 0]
MCT = json.load(open(R + "demo.json"))["mct_scan"]
f = t.FREQS
h = t.waveform_torch(torch.tensor(TH))[0].numpy()
het = h * np.exp(1j * t.phase0(f, MCT))
comp = (het @ npe._C) / np.sqrt(npe.WIDTHS); fc = (npe.BAND_LO + npe.BAND_HI) / 2

plt.rcParams.update({"font.size": 10})
TS = 10.5   # panel-title size
W, H2 = 4.7, 3.55   # all figures: two stacked panels, shown at about half the slide width

def save(name):
    plt.savefig(F + name + ".pdf"); plt.savefig(F + name + ".png", dpi=150); plt.close("all")

# ---------------------------------------------------------------- 1. chirp in the time domain
M = MC * t.MTSUN
fgw = lambda tau: (5.0 / (256.0 * tau)) ** 0.375 * M ** (-0.625) / np.pi
phi = lambda tau: -2.0 * (tau / (5.0 * M)) ** 0.625
fig, axs = plt.subplots(2, 1, figsize=(W, H2))
ax = axs[0]
tau = np.linspace(t.time_to_merger(20, MC), 0.004, 4000)
ax.axhspan(40, 128, color="#DCEBF7", lw=0); ax.text(-158, 62, "toy band 40–128 Hz", fontsize=8.5, color=DBLUE)
ax.plot(-tau, fgw(tau), color=BLUE)
ax.set_yscale("log"); ax.set_ylim(18, 2000); ax.set_xlabel("time before merger (s)"); ax.set_ylabel("GW frequency (Hz)")
ax.set_title("Frequency sweeps up slowly, then fast", fontsize=TS, loc="left")
ax = axs[1]
tau = np.linspace(0.05, 0.0015, 6000)
amp = fgw(tau) ** (2 / 3); amp /= amp.max()
ax.plot(-tau * 1e3, amp * np.cos(phi(tau)), color=BLUE, lw=1.0)
ax.set_xlabel("time before merger (ms)"); ax.set_ylabel("strain $h(t)$")
ax.set_title("Last 50 ms: frequency and amplitude rise", fontsize=TS, loc="left")
plt.tight_layout(h_pad=0.6); save("chirp_time")
ncyc = (phi(t.time_to_merger(128, MC)) - phi(t.time_to_merger(40, MC))) / (2 * np.pi)
ncyc20 = (phi(0.002) - phi(t.time_to_merger(20, MC))) / (2 * np.pi)

# ---------------------------------------------------------------- 2. Fourier-transformed (frequency-domain) signal
fig, axs = plt.subplots(2, 1, figsize=(W, H2))
ax = axs[0]
ax.plot(f, h.real, color=BLUE, lw=0.35); ax.plot(f, np.abs(h), color=DBLUE, lw=1.6); ax.plot(f, -np.abs(h), color=DBLUE, lw=1.6)
ax.set_xlabel("frequency (Hz)"); ax.set_ylabel(r"Re $\tilde h(f)$")
ax.set_title("Whole band: 2,817 bins, amplitude $\\propto f^{-7/6}$", fontsize=TS, loc="left")
ax = axs[1]
m = (f >= 40) & (f <= 42)
ax.plot(f[m], h.real[m], "-o", color=BLUE, lw=0.9, ms=3)
ax.set_xlabel("frequency (Hz)"); ax.set_ylabel(r"Re $\tilde h(f)$")
ax.set_title("Zoom: the value jumps from one bin to the next", fontsize=TS, loc="left")
ax.set_xticks([40, 40.5, 41, 41.5, 42])
plt.tight_layout(h_pad=0.6); save("fd_raw")

# ---------------------------------------------------------------- 3. heterodyning
fig, axs = plt.subplots(2, 1, figsize=(W, H2), sharex=True)
m = (f >= 40) & (f <= 44)
a1 = axs[0]; a1.plot(f[m], h.real[m], "-o", color=BLUE, lw=0.8, ms=2.5)
a1.set_title(r"Before: Re $\tilde h(f)$", fontsize=TS, loc="left")
a2 = axs[1]; a2.plot(f[m], het.real[m], "-o", color=ORANGE, lw=1.2, ms=2.5)
a2.set_title(r"After multiplying by $e^{\,i\varphi(f;\tilde{\mathcal{M}})}$: Re $\tilde h_\mathrm{het}(f)$", fontsize=TS, loc="left"); a2.set_xlabel("frequency (Hz)")
plt.tight_layout(h_pad=0.8); save("heterodyne")
dph_raw = np.abs(np.diff(t.phase(f, *[TH[0, i] for i in (0, 1, 5, 4)])))
dph_het = np.abs(np.diff(t.phase(f, *[TH[0, i] for i in (0, 1, 5, 4)]) - t.phase0(f, MCT)))
het_stats = dict(raw_max=float(dph_raw.max()), raw_min=float(dph_raw.min()), het_max=float(dph_het.max()), het_min=float(dph_het.min()))

# ---------------------------------------------------------------- 4. multibanding
fig, axs = plt.subplots(2, 1, figsize=(W, H2), gridspec_kw=dict(height_ratios=[1.25, 1]))
ax = axs[0]
m = (f >= 70) & (f <= 100); mc_ = (fc >= 70) & (fc <= 100)
ax.plot(f[m], het.real[m], color=ORANGE, lw=1.2, label="full resolution")
ax.plot(fc[mc_], comp.real[mc_], "o", ms=3.2, color=DBLUE, label="bin averages")
ax.set_xlabel("frequency (Hz)"); ax.set_ylabel(r"Re $\tilde h_\mathrm{het}$"); ax.set_ylim(-0.75, 1.3)
ax.legend(fontsize=8.5, loc="upper right", ncol=2); ax.set_title("Averaging neighbouring bins keeps the signal", fontsize=TS, loc="left")
ax = axs[1]
kk = np.arange(len(npe.WIDTHS)) < len(npe.WIDTHS) - 2
ax.step(np.r_[npe.BAND_LO[kk], 128.0], np.r_[npe.WIDTHS[kk], npe.WIDTHS[kk][-1]] * t.DF, where="post", color=DBLUE)
ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("bin width (Hz)"); ax.set_yscale("log", base=2)
ax.set_yticks([1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2]); ax.set_yticklabels(["1/32", "1/16", "1/8", "1/4", "1/2"]); ax.set_ylim(1 / 40, 0.6)
ax.set_title("Coarser bins at high frequency: %d → %d bins" % (t.NF, npe.NB), fontsize=TS, loc="left")
plt.tight_layout(h_pad=0.6); save("multiband")

# ---------------------------------------------------------------- 5. frequency masking (pre-merger)
tcut = 10.0; fmax = float(t.f_at_time_before_merger(tcut, MC))
fig, axs = plt.subplots(2, 1, figsize=(W, H2))
ax = axs[0]
ax.plot(f, -t.time_to_merger(f, MC), color=BLUE)
ax.axhline(-tcut, color=GREY, ls="--", lw=1); ax.axvline(fmax, color=GREY, ls="--", lw=1)
ax.axvspan(fmax, 128, color="#E7EAEE", lw=0)
ax.text(fmax + 3, -22, "not yet observed", fontsize=8.5, color="#5F6B77"); ax.text(126, -tcut + 0.8, "10 s before merger", fontsize=8.5, color="#5F6B77", ha="right")
ax.text(fmax + 1, -1.5, "$f_\\mathrm{max}$", fontsize=9, color="#5F6B77", va="top")
ax.set_xlim(40, 128); ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("time from merger (s)")
ax.set_title("Each frequency is emitted at a known time", fontsize=TS, loc="left")
ax = axs[1]
keep = npe.BAND_HI <= fmax
ax.plot(fc[keep], comp.real[keep], "-", color=ORANGE, lw=1.0); ax.plot(fc[~keep], 0 * fc[~keep], "-", color=GREY, lw=1.5)
ax.axvspan(fmax, 128, color="#E7EAEE", lw=0); ax.text((fmax + 128) / 2, 0.45, "masked (set to zero)", ha="center", fontsize=8.5, color="#5F6B77")
ax.set_xlim(40, 128); ax.set_xlabel("frequency (Hz)"); ax.set_ylabel(r"Re $\tilde h_\mathrm{het}$")
ax.set_title("Network input 10 s before merger", fontsize=TS, loc="left")
plt.tight_layout(h_pad=0.6); save("masking")

# ---------------------------------------------------------------- 6. prior conditioning
d = np.load(R + "demo_het.npz"); mc_s, w = d["theta"][:, 0], d["weights"]
fig, axs = plt.subplots(2, 1, figsize=(W, 3.0))
ax = axs[0]
ax.fill_between([1.0, 1.6], 0, 1, color="#DCEBF7", lw=0); ax.plot([1.0, 1.0, 1.6, 1.6], [0, 1, 1, 0], color=BLUE)
ax.fill_between([MCT - t.DMC, MCT + t.DMC], 0, 1, color=ORANGE, lw=0)
ax.annotate("event-specific prior $\\tilde{\\mathcal{M}}\\pm0.005\\,M_\\odot$", xy=(MCT, 1.0), xytext=(1.24, 1.3), fontsize=8.5,
            arrowprops=dict(arrowstyle="->", color="#5F6B77"), color="#222222")
ax.text(1.42, 0.42, "broad prior (hyperprior range)", fontsize=8.5, color=DBLUE, ha="center")
ax.set_ylim(0, 1.65); ax.set_yticks([]); ax.set_xlabel(r"chirp mass $\mathcal{M}$ [$M_\odot$]"); ax.grid(False)
ax.set_title("One narrow window out of 121 (toy range)", fontsize=TS, loc="left")
ax = axs[1]
x = (mc_s - MCT) * 1e3
ax.fill_between([-5, 5], 0, 0.1, color=ORANGE, alpha=0.35, lw=0, label="event-specific prior")
hh, e = np.histogram(x, bins=120, range=(-5, 5), weights=w, density=True)
ax.step(0.5 * (e[1:] + e[:-1]), hh, where="mid", color=BLACK, lw=1.4, label="posterior")
ax.set_xlim(-5.5, 5.5); ax.set_yticks([]); ax.grid(False); ax.legend(fontsize=8.5, loc="upper right")
ax.set_xlabel(r"$\mathcal{M}-\tilde{\mathcal{M}}$ [$10^{-3}M_\odot$]"); ax.set_title("Zoom: the posterior fits comfortably", fontsize=TS, loc="left")
plt.tight_layout(h_pad=0.6); save("prior_cond")

sd = np.sqrt((w * (mc_s - (w * mc_s).sum()) ** 2).sum())
out = dict(ncycles_toy_band=float(ncyc), ncycles_from_20Hz=float(ncyc20), t20=float(t.time_to_merger(20, MC)), t40=float(t.time_to_merger(40, MC)),
           t128=float(t.time_to_merger(128, MC)), fmax_10s=fmax, mc_post_sd=float(sd), n_windows=int(round((t.MC_HYPER[1] - t.MC_HYPER[0]) / t.DMC)) + 1, **het_stats)
json.dump(out, open(R + "steps_info.json", "w"), indent=1); print(out)
