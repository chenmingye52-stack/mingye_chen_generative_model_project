"""Figures for the diffusion-variant slides: diffusion_steps.pdf and compare.pdf"""
import json, sys, numpy as np, torch, scipy.stats as st
from style import *
import toybns as t, npe, infer, diffusion as df
R = "../data/results/"; F = "../figures/"
GREEN = "#3B8F5A"
which = sys.argv[1:] or ["steps", "compare"]

def save(name):
    plt.savefig(F + name + ".pdf"); plt.savefig(F + name + ".png", dpi=150); plt.close("all")

if "steps" in which:
    torch.manual_seed(3); torch.set_num_threads(2)
    m = df.DiffPE(npe.n_inputs("het"), "fm"); m.load_state_dict(torch.load("model_fm.pt")); m.eval()
    d = torch.tensor(np.load(R + "demo_data.npy")); mct = json.load(open(R + "demo.json"))["mct_scan"]
    x = npe.preprocess(d[None], np.array([mct]), np.array([t.F_HI]), "het")
    c = torch.tensor(npe.context_vec(np.array([mct]), np.array([t.F_HI]))).float()
    with torch.no_grad():
        cond = m.ctx(x, c).expand(3000, -1); g = m.grid(32); z = torch.randn(3000, 6); snaps = {0: z.clone()}
        for k in range(32):
            h = float(g[k + 1] - g[k]); v1 = m.velocity(z, g[k], cond); v2 = m.velocity(z + h * v1, g[k + 1], cond)
            z = z + 0.5 * h * (v1 + v2); snaps[k + 1] = z.clone()
    show = [0, 8, 16, 32]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.3), sharey=True)
    for ax, k in zip(axs, show):
        th = npe.net_to_theta(snaps[k].double().numpy(), mct)
        ax.plot((th[:, 0] - 1.1975) * 1e3, th[:, 1], ".", ms=1.2, color=BLUE, alpha=0.5, rasterized=True)
        ax.set_title("$t$ = %.2f" % float(g[k]) + (" (zoom)" if k == 32 else ""), fontsize=10); ax.set_xlim(*((-0.6, 1.1) if k == 32 else (-6, 6))); ax.set_xlabel(r"$\Delta\mathcal{M}_c\ [10^{-3}M_\odot]$", fontsize=9)
        ax.plot([0], [0.8], "+", color=ORANGE, ms=9, mew=2)
    axs[0].set_ylabel("$q$"); axs[0].set_ylim(0.3, 1.2)
    plt.tight_layout(); save("diffusion_steps")

if "compare" in which:
    names = {"nsf": ("flow", BLUE), "edm": ("diffusion", ORANGE), "fm": ("flow matching", GREEN)}
    pop = {k: json.load(open(R + f"pop_{k}.json")) for k in names}
    NP = min(sum("eff" in r for r in pop[k]) for k in names)
    eff = {k: np.array([r["eff"] for r in pop[k][:NP]]) for k in names}
    fig, axs = plt.subplots(2, 1, figsize=(4.6, 5.6), gridspec_kw=dict(height_ratios=[1.25, 1]))
    ax = axs[0]
    lo = 0.5 * min(e.min() for e in eff.values()); hi = min(1.0, 2 * max(e.max() for e in eff.values()))
    ax.plot([lo, hi], [lo, hi], color=GREY, lw=1, ls="--")
    for k in ["edm", "fm"]:
        ax.plot(eff["nsf"], eff[k], "o", ms=4, color=names[k][1], alpha=0.75, mew=0, label=names[k][0])
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("IS efficiency, normalizing flow"); ax.set_ylabel("IS efficiency, variant")
    ax.set_title("Same %d events; above the line: better than the flow" % NP, fontsize=9, loc="left")
    ax.legend(fontsize=9, loc="lower right")
    ax = axs[1]
    for i, k in enumerate(["nsf", "edm", "fm"]):
        e = eff[k]; q = np.percentile(e, [10, 25, 50, 75, 90]) * 100
        ax.plot([q[0], q[4]], [i, i], color=names[k][1], lw=1.5); ax.plot([q[1], q[3]], [i, i], color=names[k][1], lw=7, solid_capstyle="butt")
        ax.plot([q[2]], [i], "|", color="white", ms=12, mew=2)
        ax.text(q[4] * 1.15, i, "median %.1f%%" % q[2], va="center", fontsize=9, color="#222222")
    ax.set_yticks([0, 1, 2]); ax.set_yticklabels([names[k][0] for k in ["nsf", "edm", "fm"]]); ax.set_ylim(2.6, -0.6)
    ax.set_xscale("log"); ax.set_xlabel("IS efficiency (%)  [bar: 25–75%, line: 10–90%]"); ax.grid(axis="y", visible=False)
    xl = ax.get_xlim(); ax.set_xlim(xl[0], xl[1] * 4)
    plt.tight_layout(); save("compare")
    # summary numbers
    S = {}
    for k in names:
        pv = [st.kstest(np.array([r["pp"][j] for r in pop[k]]), "uniform").pvalue for j in range(6)]
        S[k] = dict(eff_median=float(np.median(eff[k])), eff_mean=float(eff[k].mean()), ks=float(st.combine_pvalues(pv)[1]),
                    frac_better_than_nsf=float(np.mean(eff[k] > eff["nsf"])))
    S["npop"] = int(NP)
    json.dump(S, open(R + "compare_summary.json", "w"), indent=1); print(S)
