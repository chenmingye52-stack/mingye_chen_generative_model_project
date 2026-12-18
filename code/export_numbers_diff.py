"""Append the comparison macros (flow vs diffusion vs flow matching) to ../data/results/numbers.tex"""
import json
R = "../data/results/"
nll = json.load(open(R + "compare_nll.json")); S = json.load(open(R + "compare_summary.json"))
dm = {k: json.load(open(R + f"demo_{k}.json")) for k in ["nsf", "edm", "fm"]}
key = {"nsf": "steps0", "edm": "steps64", "fm": "steps64"}
T = nll["timing_10k"]; m = {"CmpNpop": str(S["npop"])}
for k, K in [("nsf", "Nsf"), ("edm", "Edm"), ("fm", "Fm")]:
    d = dm[k][key[k]]
    m["CmpNll" + K] = f"${nll[k if k == 'nsf' else k + '_64steps']:.2f}$"
    m["CmpEff" + K] = f"{100*S[k]['eff_median']:.1f}"
    m["CmpDemoEff" + K] = f"{100*d['eff']:.1f}"
    m["CmpLogZ" + K] = f"{d['logZ']:.2f}$\\pm${d['dlogZ']:.2f}"
    m["CmpKs" + K] = f"{S[k]['ks']:.2f}"
    m["CmpTs" + K] = f"{T[k]['sample']:.1f}"
    m["CmpTd" + K] = f"{T[k]['sample_logq']:.1f}" if T[k]['sample_logq'] < 10 else f"{T[k]['sample_logq']:.0f}"
base = open(R + "numbers.tex").read().split("% --- comparison")[0]
with open(R + "numbers.tex", "w") as f:
    f.write(base + "% --- comparison (code/export_numbers_diff.py)\n")
    for k, v in m.items(): f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(open(R + "numbers.tex").read().split("% --- comparison")[1])
