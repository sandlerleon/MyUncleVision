# -*- coding: utf-8 -*-
"""LaTeX tables for the DMKD manuscript, generated from results/dmkd_*.json (no hand transcription).  python docs/dmkd/make_tables_dmkd.py"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results")


def L(n):
    return json.load(open(os.path.join(RES, n)))


def f(x, k=2):
    return ("%." + str(k) + "f") % x


def ci(v):
    e, (lo, hi) = v
    s = lambda x: ("+" if x >= 0 else "$-$") + f(abs(x))
    return "%s [%s, %s]" % (s(e), s(lo), s(hi))


def tab_test():
    t = L("dmkd_test.json")
    P = ["G3 mixed (feature+shuffle+rotation)", "G4 mixed (feature+shuffle+rotation)", "G5 kappa=4 mixed (feature+shuffle+rotation)"]
    rows = [("DACF (declared: conditional, F,C,O)", "DACF"), ("min-$p$ F,C,O, global calibration", "minp FCO global"), ("Cauchy F,C,O, conditional", "cauchy FCO conditional"),
            ("Fisher F,C,O, conditional", "fisher FCO conditional"), ("min-$p$ F,C (no O), conditional", "minp FC conditional"),
            ("max(IF, Shekhar) [two-channel fusion]", "max(IF, Shekhar) [KBS stage-2]"), ("contextual LOF", "contextual LOF"), ("isolation forest (jet)", "isolation forest (jet)"),
            ("ECOD (jet)", "ECOD (jet)"), ("PatchCore-like F (memory bank)", "F_bank alone (PatchCore-like)"), ("channel F (isolation forest)", "channel F_within"),
            ("channel C (contrast)", "channel C"), ("channel O (orientation)", "channel O")]
    out = ["\\begin{table*}[t]", "\\caption{Frozen synthetic test (freeze 1, 30 lattices per condition): per-type AP for feature (F), shuffled (S) and rotated (R) anomalies, pooled worst-type AP over the three primary conditions, and the paired difference DACF minus each method with 95\\% bootstrap interval.}\\label{tab:test}",
           "\\centering\\footnotesize", "\\setlength{\\tabcolsep}{3.5pt}", "\\resizebox{\\textwidth}{!}{\\begin{tabular}{lccccccccccc}", "\\toprule",
           " & \\multicolumn{3}{c}{G3} & \\multicolumn{3}{c}{G4} & \\multicolumn{3}{c}{G5, $\\kappa=4$} & Pooled & DACF minus\\\\",
           "Method & F & S & R & F & S & R & F & S & R & worst & method\\\\", "\\midrule"]
    for lab, k in rows:
        cells = []
        for c in P:
            ap = t["summary"][c][k]["ap"]
            cells += [f(ap["feature"]), f(ap["shuffle"]), f(ap["rotation"])]
        d = "" if k == "DACF" else (ci(t["dacf_minus"][k]) if k in t["dacf_minus"] else "")
        out.append("%s & %s & %s & %s\\\\" % (lab, " & ".join(cells), f(t["primary_pooled_worst"][k]), d))
    out += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
    return "\n".join(out)


def tab_secondary():
    t = L("dmkd_test.json")
    rows = [("DACF", "DACF"), ("min-$p$ F,C,O global", "minp FCO global"), ("max(IF, Shekhar)", "max(IF, Shekhar) [KBS stage-2]"), ("Fisher F,C,O cond.", "fisher FCO conditional"),
            ("contextual LOF", "contextual LOF")]
    out = ["\\begin{table}[t]", "\\caption{Frozen synthetic test, secondary conditions (30 lattices each): worst-type AP (feature, shuffled), and false-alarm rate of the DACF alarm at nominal $\\alpha=0.01$ on held-out anomaly-free lattices, with the Bonferroni alarm for comparison.}\\label{tab:secondary}",
           "\\centering\\footnotesize", "\\begin{tabular}{lcc}", "\\toprule", "Method & G1 (isotropic) & G2 (heterogeneous)\\\\", "\\midrule"]
    for lab, k in rows:
        out.append("%s & %s & %s\\\\" % (lab, f(t["summary"]["G1 (feature+shuffle)"][k]["worst"]), f(t["summary"]["G2 (feature+shuffle)"][k]["worst"])))
    out.append("\\midrule")
    names = list(t["fpr"].keys())
    short = {"G3 mixed (feature+shuffle+rotation)": "G3", "G4 mixed (feature+shuffle+rotation)": "G4", "G5 kappa=4 mixed (feature+shuffle+rotation)": "G5", "G1 (feature+shuffle)": "G1", "G2 (feature+shuffle)": "G2"}
    out.append("\\multicolumn{3}{l}{False-alarm rate at $\\alpha=0.01$ (DACF / Bonferroni):}\\\\")
    out.append("\\multicolumn{3}{l}{%s}\\\\" % "; ".join("%s %s / %s" % (short[n], f(t["fpr"][n]["DACF @0.01"], 4), f(t["fpr"][n]["Bonferroni (conditional) @0.01"], 4)) for n in names))
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(out)


def tab_e4():
    e = L("dmkd_e4.json")
    out = ["\\begin{table}[t]", "\\caption{Orientation channel on G5 (20 lattices per row): AUROC for each anomaly type, the label-free prediction of Eq.~\\eqref{eq:opred} and the mean orientation consistency $\\bar X$ of anomaly-free lattices.}\\label{tab:e4}",
           "\\centering\\footnotesize", "\\begin{tabular}{lcccc}", "\\toprule", "Condition & Anomaly & AUROC of O & Predicted & $\\bar X$\\\\", "\\midrule"]
    for k in (0, 1, 2, 4, 8, 16):
        nm = "G5 kappa=%g rotation" % k
        a = e["summary"][nm]["channel O"]["auroc"]
        p = e["predictions"][nm]
        out.append("$\\kappa=%g$ & rotated $6\\times6$ & %s & %s & %s\\\\" % (k, f(a["rotation"]), f(p["pred"]), f(p["rho_theta"])))
    for b in (4, 8):
        a = e["summary"]["G5 kappa=4 rotation b=%d" % b]["channel O"]["auroc"]
        out.append("$\\kappa=4$ & rotated $%d\\times%d$ & %s & & \\\\" % (b, b, f(a["rotation"])))
    for k in (4, 16):
        a = e["summary"]["G5 kappa=%g reflection+translation" % k]["channel O"]["auroc"]
        out.append("$\\kappa=%g$ & reflected $6\\times6$ & %s & & \\\\" % (k, f(a["reflection"])))
        out.append("$\\kappa=%g$ & translated $6\\times6$ & %s & & \\\\" % (k, f(a["translation"])))
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(out)


def tab_e6():
    e = L("dmkd_e6.json")
    out = ["\\begin{table}[t]", "\\caption{Reference--test shift and contaminated references (20 lattices each): worst-type AP (feature, shuffled, rotated) and false-alarm rate of the DACF alarm at $\\alpha=0.01$.}\\label{tab:e6}",
           "\\centering\\footnotesize", "\\begin{tabular}{p{4.4cm}cccc}", "\\toprule", "Condition & DACF & min-$p$ global & max(IF, Shekhar) & FAR\\\\", "\\midrule"]
    lab = {"G4 ref noise 0.08 -> test noise 0.08 (no shift)": "G4, no shift", "G4 ref noise 0.08 -> test noise 0.16": "G4, test noise doubled",
           "G5 ref kappa=4 -> test kappa=16": "G5, reference $\\kappa=4$, test $\\kappa=16$", "G5 ref kappa=16 -> test kappa=4": "G5, reference $\\kappa=16$, test $\\kappa=4$",
           "G4 contaminated reference": "G4, reference with anomalies", "G5 kappa=4 contaminated reference": "G5 $\\kappa=4$, reference with anomalies"}
    for k, nm in lab.items():
        v = e[k]
        out.append("%s & %s & %s & %s & %s\\\\" % (nm, f(v["summary"]["DACF"]["worst"]), f(v["summary"]["minp FCO global"]["worst"]), f(v["summary"]["max(IF, Shekhar) [KBS stage-2]"]["worst"]), f(v["fpr"]["DACF @0.01"], 4)))
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(out)


def tab_loco():
    lt = L("dmkd_loco_test.json")
    rows = [("DACF (declared)", "DACF"), ("DACF, patch channels only", "DACF (patch channels only)"), ("min-$p$ F,P,C, global calibration", "patch-min FPC global"),
            ("min-$p$ F,P,C,O, conditional", "patch-min FPCO conditional"), ("Fisher F,P,C, conditional", "fisher FPC conditional"), ("Cauchy F,P,C, conditional", "cauchy FPC conditional"),
            ("max-rank(F, C) global [two-channel fusion]", "max-rank (F, C) global [KBS-style]"), ("F alone (PatchCore-like)", "F alone (max patch)"), ("P alone (positional)", "P alone (max patch)"),
            ("C alone (contrast)", "C alone (max patch)"), ("O alone (orientation)", "O alone (max patch)"), ("G alone (global composition)", "G alone (global kNN)"),
            ("ECOD (patch tokens)", "ECOD (patch tokens, max)"), ("isolation forest (patch tokens)", "isolation forest (patch tokens, max)")]
    cats = list(lt["per_category"].keys())
    ab = {"breakfast_box": "BB", "juice_bottle": "JB", "pushpins": "PP", "screw_bag": "SB", "splicing_connectors": "SC"}
    out = ["\\begin{table*}[t]", "\\caption{MVTec LOCO AD, frozen test (freeze 2): image AUROC of logical (L) and structural (S) anomalies against good images per category, the mean worst-type AUROC over categories, and the paired difference DACF minus each method (category-stratified bootstrap, 95\\% interval).}\\label{tab:loco}",
           "\\centering\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", "\\resizebox{\\textwidth}{!}{\\begin{tabular}{l" + "cc" * len(cats) + "cc}", "\\toprule",
           " & " + " & ".join("\\multicolumn{2}{c}{%s}" % ab[c] for c in cats) + " & Mean & DACF minus\\\\", "Method & " + " & ".join(["L & S"] * len(cats)) + " & worst & method\\\\", "\\midrule"]
    for lab, k in rows:
        cells = []
        for c in cats:
            r = lt["per_category"][c]["image_auroc"][k]
            cells += [f(r["logical_anomalies"]), f(r["structural_anomalies"])]
        d = ci(lt["dacf_minus"][k]) if k in lt["dacf_minus"] else ""
        out.append("%s & %s & %s & %s\\\\" % (lab, " & ".join(cells), f(lt["mean"][k]["worst"]), d))
    out += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
    return "\n".join(out)


def tab_matched():
    m = L("dmkd_posthoc_matched.json")
    lt = L("dmkd_loco_test.json")
    rows = [("DACF (frozen; F,P,C conditional + G)", None)] + [(k.replace("F,P,C,G", "F,P,C,G,"), k) for k in sorted(m["mean"], key=lambda k: -m["mean"][k]["worst"])]
    out = ["\\begin{table}[t]", "\\caption{Post hoc (after freeze 2), MVTec LOCO AD: fusion rules given the same four channels as DACF (image statistics of F, P and C, and G), with global or position-conditional patch calibration. Mean image AUROC over the five categories; DACF minus each rule with category-stratified 95\\% bootstrap interval.}\\label{tab:matched}",
           "\\centering\\footnotesize", "\\begin{tabular}{lcccc}", "\\toprule", "Rule & Logical & Structural & Worst & DACF minus\\\\", "\\midrule"]
    for lab, k in rows:
        if k is None:
            v = lt["mean"]["DACF"]
            out.append("%s & %s & %s & %s & \\\\" % (lab, f(v["logical_anomalies"], 3), f(v["structural_anomalies"], 3), f(v["worst"], 3)))
            continue
        v = m["mean"][k]
        e, (lo, hi) = m["dacf_minus"][k]
        sg = lambda x: ("+" if x >= 0 else "$-$") + "%.3f" % abs(x)
        out.append("%s & %s & %s & %s & %s [%s, %s]\\\\" % (lab.replace("F,P,C,G,", "(F,P,C,G),"), f(v["logical_anomalies"], 3), f(v["structural_anomalies"], 3), f(v["worst"], 3), sg(e), sg(lo), sg(hi)))
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(out)


def tab_transfer():
    t = L("dmkd_posthoc_transfer.json")
    names = {"breakfast_box": "breakfast box", "juice_bottle": "juice bottle", "pushpins": "pushpins", "screw_bag": "screw bag", "splicing_connectors": "splicing connectors"}
    out = ["\\begin{table}[t]", "\\caption{Post hoc transfer of Theorem~\\ref{thm:law} to DINOv2 embeddings of anomaly-free MVTec LOCO AD validation images: AUROC of the contrast for controlled rearrangements, measured, and predicted from training images only (exact first moment of the contrast, $F$-law shape with the Satterthwaite effective dimension $d_{\\mathrm{eff}}$).}\\label{tab:transfer}",
           "\\centering\\footnotesize", "\\begin{tabular}{lccccc}", "\\toprule", " & & \\multicolumn{2}{c}{Local derangement $6\\times6$} & \\multicolumn{2}{c}{Exchange of two blocks}\\\\",
           "Category & $d_{\\mathrm{eff}}$ & Measured & Predicted & Measured & Predicted\\\\", "\\midrule"]
    for c, nm in names.items():
        v = t[c]
        a, b = v["local derangement 6x6"], v["exchange of two 6x6 blocks"]
        out.append("%s & %.1f & %s & %s & %s & %s\\\\" % (nm, v["d_eff"], f(a["measured"]), f(a["predicted"]), f(b["measured"]), f(b["predicted"])))
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(out)


if __name__ == "__main__":
    import sys
    parts = {"test": tab_test, "secondary": tab_secondary, "e4": tab_e4, "e6": tab_e6, "loco": tab_loco, "matched": tab_matched, "transfer": tab_transfer}
    for nm in (sys.argv[1:] or parts):
        try:
            s = parts[nm]()
        except FileNotFoundError as ex:
            print("skip", nm, ex)
            continue
        open(os.path.join(HERE, "tab_%s.tex" % nm), "w", encoding="utf-8").write(s + "\n")
        print("table", nm)
