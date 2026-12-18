"""Append the numbers used on the method-step slides to ../data/results/numbers.tex."""
import json
R = "../data/results/"
s = json.load(open(R + "steps_info.json"))
tag = "% --- method steps (code/export_numbers_steps.py)"
txt = open(R + "numbers.tex").read().split(tag)[0].rstrip() + "\n" + tag + "\n"
def m(name, val): return "\\newcommand{\\%s}{%s}\n" % (name, val)
txt += m("StepTtwenty", "%.0f" % s["t20"]) + m("StepTforty", "%.0f" % s["t40"]) + m("StepTtop", "%.1f" % s["t128"])
txt += m("StepFmaxTen", "%.0f" % s["fmax_10s"]) + m("StepNwin", "%d" % s["n_windows"])
txt += m("StepRawTurn", "%.1f" % s["raw_max"]) + m("StepHetTurn", "%.2f" % s["het_max"])
txt += m("StepTurnRatio", "%.0f" % (s["raw_max"] / s["het_max"]))
txt += m("StepCycles", "{:,}".format(int(round(s["ncycles_toy_band"], -2))).replace(",", "{,}"))
txt += m("StepPostSd", "%.1f" % (s["mc_post_sd"] * 1e4))
open(R + "numbers.tex", "w").write(txt)
print(txt.split(tag)[1])
