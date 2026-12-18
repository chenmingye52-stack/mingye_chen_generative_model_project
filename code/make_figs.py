"""make_figs.py -- figures from ../data/results/ (run after evaluate.py)."""
import json, numpy as np, sys
from style import *
import corner, scipy.stats as st
import toybns as t
R = "../data/results/"; F = "../figures/"
which = sys.argv[1:] or ["training", "demo", "population", "premerger"]

def save(name):
    plt.savefig(F + name + ".pdf"); plt.savefig(F + name + ".png", dpi=150); plt.close("all")

if "training" in which:
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for m, c, lab in [("het", BLUE, "heterodyned + multibanded"), ("raw", ORANGE, "raw data (ablation)")]:
        L = json.load(open(f"trainlog_{m}.json"))
        ax.plot([l["step"] for l in L], [l["val"] for l in L], color=c, label=lab)
    ax.set_xlabel("training step (512 simulations each)"); ax.set_ylabel("validation loss  $-\\log q$")
    ax.legend(); save("training")

if "demo" in which:
    res = json.load(open(R + "demo.json"))
    idx = [0, 1, 2, 3]
    labels = [r"$\Delta\mathcal{M}_c\ [10^{-3}M_\odot]$", "$q$", "$d_L$ [Mpc]", r"$\cos\iota$"]
    truth = [0.0, 0.8, 40., -0.87]
    def prep(x):
        x = x[:, idx].copy(); x[:, 0] = (x[:, 0] - 1.1975) * 1e3; return x
    dy = np.load(R + "demo_dynesty.npz"); he = np.load(R + "demo_het.npz")
    # resample dynesty to equal weights
    rng = np.random.default_rng(0)
    ky = rng.choice(len(dy["weights"]), 20000, p=dy["weights"])
    xd = prep(dy["theta"][ky])
    xn = prep(he["theta"][:20000])
    ki = rng.choice(len(he["weights"]), 20000, p=he["weights"])
    xi = prep(he["theta"][ki])
    rngs = [np.percentile(np.concatenate([xd[:, k], xi[:, k]]), [0.2, 99.8]) for k in range(4)]
    rngs = [(a - 0.15 * (b - a), b + 0.15 * (b - a)) for a, b in rngs]
    kw = dict(bins=35, smooth=1.0, plot_datapoints=False, plot_density=False, levels=[0.5, 0.9],
              range=rngs, labels=labels, label_kwargs=dict(fontsize=12), max_n_ticks=3, smooth1d=1.0, labelpad=0.08)
    hk = lambda c: dict(lw=1.8, color=c)
    fig = corner.corner(xd, color=BLACK, hist_kwargs=hk(BLACK), **kw)
    corner.corner(xn, color=BLUE, fig=fig, hist_kwargs=hk(BLUE), **kw)
    corner.corner(xi, color=ORANGE, fig=fig, truths=truth, truth_color=GREY, hist_kwargs=hk(ORANGE), **kw)
    fig.set_size_inches(5.4, 5.4)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=c) for c in [BLUE, ORANGE, BLACK]],
               ["NPE network only", "NPE + importance sampling", "nested sampling (2 dynesty runs)"],
               loc="upper right", fontsize=9.5, frameon=False)
    for ax in fig.axes: ax.grid(False)
    save("demo_corner")

if "population" in which:
    P = json.load(open(R + "population.json")); rows = P["rows"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    ax = axs[0]
    n = len(rows); x = np.linspace(0, 1, 201)
    # 90% band for a perfectly calibrated posterior
    lo = st.beta.ppf(0.05, x * n + 1, n - x * n + 1); hi = st.beta.ppf(0.95, x * n + 1, n - x * n + 1)
    ax.fill_between(x, lo, hi, color="#DCEBF7", lw=0, label="90% band (ideal)")
    cols = ["#1F4E79", "#2E75B6", "#6FA8DC", "#C8601F", "#8A96A3", "#222222"]
    names = ["$\\mathcal{M}_c$", "$q$", "$d_L$", "$\\cos\\iota$", "$\\phi_c$", "$t_c$"]
    pv = []
    for k in range(6):
        p = np.sort([r["het_pp"][k] for r in rows])
        ax.plot(p, np.arange(1, n + 1) / n, color=cols[k], lw=1.5, label=names[k])
        pv.append(st.kstest(p, "uniform").pvalue)
    comb = st.combine_pvalues(pv)[1]
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls="--")
    ax.set_xlabel("credible level"); ax.set_ylabel("fraction of injections in interval")
    ax.set_title("P–P test, %d injections (network only)\ncombined KS p-value = %.2f" % (n, comb), fontsize=10.5, loc="left")
    ax.legend(fontsize=8.5, ncol=2, loc="upper left")
    ax = axs[1]
    eh = np.array([r["het_eff"] for r in rows]); er = np.array([r["raw_eff"] for r in rows])
    bins = np.logspace(-4, 0, 25)
    ax.hist(np.clip(er, 1e-4, 1), bins=bins, color=ORANGE, alpha=0.85, label="raw data:  median %.2f%%" % (100 * np.median(er)), rwidth=0.9)
    ax.hist(np.clip(eh, 1e-4, 1), bins=bins, color=BLUE, alpha=0.85, label="heterodyned:  median %.1f%%" % (100 * np.median(eh)), rwidth=0.9)
    ax.set_xscale("log"); ax.set_xlabel("importance-sampling efficiency $n_\\mathrm{eff}/n$")
    ax.set_ylabel("injections"); ax.legend(fontsize=9, loc="upper right")
    ax.set_title("Same budget, same prior conditioning", fontsize=10.5, loc="left")
    plt.tight_layout(); save("population")
    json.dump(dict(ks_p=pv, ks_comb=comb, eff_het_median=float(np.median(eh)), eff_raw_median=float(np.median(er)),
                   eff_het_mean=float(eh.mean()), eff_raw_mean=float(er.mean()),
                   snr_median=float(np.median([r["snr"] for r in rows])),
                   scan_err_abs_max=float(np.max(np.abs([r["mc_scan_err"] for r in rows if "mc_scan_err" in r]))),
                   pp_raw_ks=[float(st.kstest(np.array([r["raw_pp"][k] for r in rows]), "uniform").pvalue) for k in range(6)]),
              open(R + "population_summary.json", "w"), indent=1)

if "premerger" in which:
    pm = json.load(open(R + "premerger.json"))
    pre = [p for p in pm if p["fmax"] < t.F_HI - 1]; full = pm[-1]
    tau = np.array([p["tau"] for p in pre])
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.1))
    for ax, y, lab in [(axs[0], [p["std"][0] * 1e3 for p in pre], "$\\sigma(\\mathcal{M}_c)$  [$10^{-3}M_\\odot$]"),
                       (axs[1], [p["logZ"] for p in pre], "ln Bayes factor (signal vs noise)"),
                       (axs[2], [p["snr"] for p in pre], "accumulated SNR")]:
        ax.plot(-tau, y, "o-", color=BLUE, ms=6)
        ax.set_xlabel("time from merger (s)"); ax.set_ylabel(lab)
    axs[0].set_yscale("log")
    axs[0].axhline(full["std"][0] * 1e3, color=GREY, ls="--", lw=1); axs[1].axhline(full["logZ"], color=GREY, ls="--", lw=1)
    axs[2].axhline(full["snr"], color=GREY, ls="--", lw=1)
    axs[2].text(-tau.max(), full["snr"], "full signal (to 128 Hz)", color="#5F6B77", fontsize=9, va="top")
    plt.tight_layout(); save("premerger")
