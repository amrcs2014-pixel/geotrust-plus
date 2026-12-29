"""MDPI Drones version: numbers, tables and figures from the Drones campaigns.
Usage: python scripts/drones_analysis.py   (PYTHONPATH=.)  -> paper/drones/numbers_drones.tex, tab_*.tex, figs/*.pdf"""
import os, glob, json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "eval/results"
REV = os.environ.get("DRONES_REV", "2")        # "2": revision campaigns (windowed robust watchdog, A16); "": v1.2.0
OUT = os.environ.get("DRONES_OUT", "eval/drones")
M = ["OLSR", "OLSR-W", "OLSR-T", "OLSR-TM", "TOPO-OLSR", "OLSR-G"]
LAB = {"OLSR": "OLSR", "OLSR-W": "Watchdog", "OLSR-T": "Trust (weighted)", "OLSR-TM": "Trust (robust)",
       "TOPO-OLSR": "Topology check", "OLSR-G": "GeoTrust+"}
COL = {"OLSR": "#8c8c8c", "OLSR-W": "#7B4FB8", "OLSR-T": "#E0A020", "OLSR-TM": "#C8323C", "TOPO-OLSR": "#2A78D6",
       "OLSR-G": "#159A6B"}
NUM = {}


def load(name):
    f = f"{R}/grid_{name}.parquet"
    if os.path.exists(f):
        d = pd.read_parquet(f)
    else:                                           # campaign still running: use the finished part files
        parts = sorted(glob.glob(f"{R}/parts_{name}/*.parquet"))
        d = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True) if parts else pd.DataFrame()
    if len(d):
        d["level"] = d["level"].astype(str)
    return d


def cell(d, factor, level=None):
    x = d[d.factor == factor]
    return x if level is None else x[x.level == str(level)]


def summ(x, post_only=False):
    """per-method summary: delivery (mean, CI half width, per-seed means), recall, honest conviction, precision."""
    if post_only:
        x = x[x.act]
    out = {}
    for m, g in x.groupby("method"):
        s = g.groupby("seed").e2e_q.mean()
        tp, fp, na, nh = g.q_tp.sum(), g.q_fp.sum(), g.q_na.sum(), g.q_nh.sum()
        out[m] = dict(pdr=s.mean(), ci=1.96 * s.std(ddof=1) / np.sqrt(len(s)) if len(s) > 1 else np.nan, seeds=s,
                      rec=tp / na if na else np.nan, hfp=fp / nh if nh else np.nan,
                      prec=tp / (tp + fp) if tp + fp else np.nan,
                      fex=g.fex.mean() if "fex" in g and g.fex.notna().any() else np.nan)
    return out


def pval(a, b):
    j = a.index.intersection(b.index)
    if len(j) < 5 or np.allclose(a[j], b[j]):
        return 1.0
    return wilcoxon(a[j], b[j]).pvalue


def stars(p):
    return "**" if p < 0.01 else "*" if p < 0.05 else ""


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}"


def macro(name, val):
    NUM[name] = val


# ------------------------------------------------------------------ degrees (time-averaged, attack-free geometry)
def degrees():
    from geotrust.config import Config
    from geotrust.sim import World
    res = {}
    for reg, base, gr in (("Sparse", Config(qmin="all", rc=2.0, mean_degree=5.0), 1.5), ("Dense", Config(qmin="all"), 1.15)):
        for mob in ("rwp", "rpgm"):
            cfg = base.with_(mobility=mob, group_r=gr)
            deg = []
            for s in range(10):
                w = World(cfg, np.random.default_rng(s))
                for r in range(40):
                    if r:
                        w.step()
                    if r >= 10 and r % 5 == 0:
                        D = w.true_dist()
                        deg.append(((D < cfg.rc).sum(1) - 1).mean())
            res[(reg, mob)] = np.mean(deg)
            macro(f"Deg{mob.capitalize()}{reg}", f"{np.mean(deg):.1f}")
    return res


# ------------------------------------------------------------------ tables
def tab_main(S, D):
    rows = []
    for m in M:
        r = []
        for X in (S, D):
            v = X[m]
            p = pval(X["OLSR-G"]["seeds"], v["seeds"]) if m != "OLSR-G" else None
            r.append(f"{v['pdr']:.3f}{('$^{' + stars(p) + '}$') if p is not None and stars(p) else ''}")
            r.append("--" if m == "OLSR" else pct(v["rec"]))
            r.append("--" if m == "OLSR" else pct(v["hfp"]))
            r.append("--" if m == "OLSR" or np.isnan(v["prec"]) else pct(v["prec"]))
        name = LAB[m] if m != "OLSR-G" else r"\textbf{GeoTrust+}"
        rows.append(name + " & " + " & ".join(r) + r"\\")
    body = "\n".join(rows)
    tex = r"""\begin{table}[H]
\caption{Main configuration (50 drones, 10\% insiders mixing five lie attacks and PHY attacks, all black-holing,
faithful observation model, 30 seeds): end-to-end delivery (PDR), recall on insider neighbours, honest conviction rate
(Hon.) and precision (Prec.), in \%. Stars: GeoTrust+ differs from the scheme ($^{*}p<0.05$, $^{**}p<0.01$, paired
Wilcoxon).\label{tab:main}}
\small
\begin{tabularx}{\textwidth}{Xcccccccc}
\toprule
& \multicolumn{4}{c}{\textbf{Sparse} ($R_c=2$\,m)} & \multicolumn{4}{c}{\textbf{Dense} ($R_c=4$\,m)}\\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
\textbf{Scheme} & \textbf{PDR} & \textbf{Recall} & \textbf{Hon.} & \textbf{Prec.} & \textbf{PDR} & \textbf{Recall} &
\textbf{Hon.} & \textbf{Prec.}\\
\midrule
""" + body + r"""
\bottomrule
\end{tabularx}
\end{table}
"""
    open(f"{OUT}/tab_main_drones.tex", "w").write(tex)


def tab_block(spec, dsets, cols, caption, label, fname, metric_cols=("pdr", "hfp")):
    """generic table: rows = (label, factor, level) per regime block; columns = methods x metrics"""
    SH = {"OLSR": "OLSR", "OLSR-W": "WD", "OLSR-T": "T-w", "OLSR-TM": "T-m", "TOPO-OLSR": "Topo", "OLSR-G": "G+"}
    head = " & ".join(rf"\textbf{{{SH[m]}}}" for m in cols)
    out = []
    for reg, d in dsets:
        out.append(rf"\multicolumn{{{len(cols) * len(metric_cols) + 1}}}{{@{{}}l}}{{\textit{{{reg} swarm}}}}\\")
        for lab, fac, lev in spec:
            x = cell(d, fac, lev)
            if not len(x):
                continue
            s = summ(x)
            vals = []
            for mc in metric_cols:
                for m in cols:
                    if m not in s:
                        vals.append("--")
                        continue
                    v = s[m][mc]
                    if mc == "pdr":
                        p = pval(s["OLSR-G"]["seeds"], s[m]["seeds"]) if m != "OLSR-G" and "OLSR-G" in s else None
                        vals.append(f"{v:.3f}")
                    else:
                        vals.append("--" if (m == "OLSR" or np.isnan(v)) else pct(v))
            out.append(lab + " & " + " & ".join(vals) + r"\\")
        out.append(r"\midrule")
    out = out[:-1]
    nm = len(cols)
    GN = {"pdr": "PDR", "hfp": "Honest conviction (\\%)", "rec": "Recall (\\%)"}
    groups = " & ".join(rf"\multicolumn{{{nm}}}{{c}}{{\textbf{{{GN[mc]}}}}}" for mc in metric_cols)
    rules = "".join(rf"\cmidrule(lr){{{2 + i * nm}-{1 + (i + 1) * nm}}}" for i in range(len(metric_cols)))
    tex = (r"\begin{table}[H]" + "\n" + rf"\caption{{{caption}\label{{{label}}}}}" + "\n" + r"\footnotesize" + "\n"
           + r"\setlength{\tabcolsep}{3pt}" + "\n"
           + rf"\begin{{tabularx}}{{\textwidth}}{{X{'c' * nm * len(metric_cols)}}}" + "\n" + r"\toprule" + "\n"
           + " & " + groups + r"\\" + "\n" + rules + "\n"
           + r"\textbf{Setting} & " + " & ".join([head] * len(metric_cols)) + r"\\" + "\n" + r"\midrule" + "\n"
           + "\n".join(out) + "\n" + r"\bottomrule" + "\n" + r"\end{tabularx}" + "\n" + r"\end{table}" + "\n")
    open(f"{OUT}/{fname}", "w").write(tex)


# ------------------------------------------------------------------ figures
def fig_attacks(dsets):
    atk = ["A1", "A2", "A9", "A10a", "A10b", "A12", "A13", "A14", "PHY"] + (["A16"] if REV else [])
    fig, axes = plt.subplots(len(dsets), 1, figsize=(7.2, 2.5 * len(dsets)), sharex=True)
    axes = np.atleast_1d(axes)
    w = 0.13
    for ax, (reg, d) in zip(axes, dsets):
        for k, m in enumerate(M):
            mu, ci = [], []
            for a in atk:
                s = summ(cell(d, "attack", a)).get(m)
                mu.append(s["pdr"] if s else np.nan)
                ci.append(s["ci"] if s else 0)
            ax.bar(np.arange(len(atk)) + (k - 2.5) * w, mu, w, yerr=ci, color=COL[m], label=LAB[m], capsize=1.2,
                   error_kw=dict(lw=0.6))
        ax.set_ylim(0.5, 1.0)
        ax.set_ylabel("End-to-end delivery")
        ax.set_title(f"{reg} swarm", fontsize=9, loc="left")
        ax.grid(axis="y", lw=0.3)
    axes[-1].set_xticks(range(len(atk)))
    axes[-1].set_xticklabels(atk)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=6, fontsize=7, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(f"{OUT}/figs/fig_attacks_drones.pdf")
    plt.close(fig)


def fig_frac(dsets):
    fr = [0.0, 0.05, 0.1, 0.2, 0.3]
    fig, axes = plt.subplots(1, len(dsets), figsize=(7.2, 2.6), sharey=True)
    for ax, (reg, d) in zip(np.atleast_1d(axes), dsets):
        for m in M:
            mu, ci = [], []
            for f in fr:
                x = cell(d, "main") if f == 0.1 else cell(d, "att_frac", f)
                s = summ(x).get(m)
                mu.append(s["pdr"] if s else np.nan)
                ci.append(s["ci"] if s else 0)
            ax.errorbar(np.array(fr) * 100, mu, yerr=ci, color=COL[m], label=LAB[m], marker="o", ms=3, lw=1.2,
                        capsize=2)
        ax.set_xlabel("Insiders (%)")
        ax.set_title(f"{reg} swarm", fontsize=9, loc="left")
        ax.grid(lw=0.3)
    np.atleast_1d(axes)[0].set_ylabel("End-to-end delivery")
    np.atleast_1d(axes)[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/figs/fig_frac_drones.pdf")
    plt.close(fig)


def onset_curves(d, onset=15):
    """recall and honest conviction per method vs time since onset (s)"""
    out = {}
    for m, g in d.groupby("method"):
        g = g.assign(t=(g["round"] - onset) * 0.1)
        a = g.groupby("t")[["q_tp", "q_fp", "q_na", "q_nh"]].sum()
        out[m] = pd.DataFrame(dict(rec=a.q_tp / a.q_na, hfp=a.q_fp / a.q_nh))
    return out


def ttd(curve, thr=0.5):
    c = curve[curve.index >= 0]
    hit = c.index[c.rec >= thr]
    return float(hit[0]) if len(hit) else np.nan


def fig_onset(dsets):
    fig, axes = plt.subplots(2, len(dsets), figsize=(7.2, 4.6), sharex=True, squeeze=False)
    for j, (reg, d) in enumerate(dsets):
        cur = onset_curves(cell(d, "main"))
        for m in M[1:]:
            if m not in cur:
                continue
            c = cur[m]
            axes[0, j].plot(c.index, 100 * c.rec, color=COL[m], label=LAB[m], lw=1.3)
            axes[1, j].plot(c.index, 100 * c.hfp, color=COL[m], label=LAB[m], lw=1.3)
        axes[0, j].set_title(f"{reg} swarm", fontsize=9, loc="left")
        axes[0, j].set_ylabel("Recall on insiders (%)")
        axes[1, j].set_ylabel("Honest convictions (%)")
        axes[1, j].set_xlabel("Time since attack onset (s)")
        for a in axes[:, j]:
            a.axvline(0, color="k", lw=0.6, ls=":")
            a.grid(lw=0.3)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, fontsize=7, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(f"{OUT}/figs/fig_onset.pdf")
    plt.close(fig)


CELLN = {("main", "None"): "Main", ("scenario", "formation"): "Form", ("scenario", "gcs"): "Gcs",
         ("scenario", "mission"): "Mis", ("scenario", "mission_A15"): "MisF", ("scenario", "A15"): "Frame",
         ("badmouth", "False"): "Nobm", ("trust_q", "1"): "Qone", ("trust_q", "3"): "Qthree",
         ("speed", "2.0"): "Vtwo", ("speed", "4.0"): "Vfour", ("n", "100"): "Nhun", ("n", "200"): "Ntwo",
         ("att_frac", "0.0"): "Fzero", ("att_frac", "0.05"): "Ffive", ("att_frac", "0.2"): "Ftwenty",
         ("att_frac", "0.3"): "Fthirty", ("attack", "A1"): "Aone", ("attack", "A2"): "Atwo", ("attack", "A9"): "Anine",
         ("attack", "A10a"): "Atena", ("attack", "A10b"): "Atenb", ("attack", "A12"): "Atwelve",
         ("attack", "A13"): "Athirteen", ("attack", "A14"): "Afourteen", ("attack", "PHY"): "Aphy",
         ("attack", "A16"): "Asixteen", ("q_drop", "0.5"): "Grey"}
MK = {"OLSR": "Olsr", "OLSR-W": "Wd", "OLSR-T": "Tw", "OLSR-TM": "Tm", "TOPO-OLSR": "Topo", "OLSR-G": "Gt"}


def all_macros(reg, d):
    """\\<R><Cell><Scheme><Metric> for every cell; \\<R><Cell>Diff<Scheme> (points G+ minus scheme) and P<Scheme>."""
    r = reg[0]
    for (f, l), x in d.groupby(["factor", "level"]):
        c = CELLN.get((f, str(l)))
        if c is None:
            continue
        s = summ(x)
        for m, v in s.items():
            k = MK[m]
            macro(f"{r}{c}{k}Pdr", f"{v['pdr']:.3f}")
            macro(f"{r}{c}{k}Rec", "--" if np.isnan(v["rec"]) else pct(v["rec"]))
            macro(f"{r}{c}{k}Hfp", "--" if np.isnan(v["hfp"]) else pct(v["hfp"]))
            macro(f"{r}{c}{k}Prec", "--" if np.isnan(v["prec"]) else pct(v["prec"]))
            if m != "OLSR-G" and "OLSR-G" in s:
                diff = 100 * (s["OLSR-G"]["pdr"] - v["pdr"])
                txt = f"{diff:+.1f}"
                txt = "0.0" if txt in ("-0.0", "+0.0") else txt
                macro(f"{r}{c}Diff{k}", txt.replace("-", "$-$"))
                p = pval(s["OLSR-G"]["seeds"], v["seeds"])
                macro(f"{r}{c}P{k}", "p<10^{-4}" if p < 1e-4 else f"p={p:.3f}" if p < 0.05 else f"p={p:.2f}")


LONG_CELLS = [("Random waypoint, random pairs", "main", None, "Main"), ("Mission (formation + gateway)", "scenario",
               "mission", "Mis"), ("Mission, framing A15, 20\\%", "scenario", "mission_A15", "MisF"),
              ("20\\% insiders", "att_frac", "0.2", "Ftwenty"), ("$v_{\\max}=4$\\,m/s", "speed", "4.0", "Vfour"),
              ("Grey hole ($q_{\\rm drop}=0.5$)", "q_drop", "0.5", "Grey"), ("Adaptive liar A10b", "attack", "A10b", "Atenb"),
              ("Timestamp forgery A16", "attack", "A16", "Asixteen")]
WINDOWS = (("Early", 10, 40), ("Steady", 200, 600))     # rounds: 1-4 s (as the main campaign) and 20-60 s


def long_analysis():
    """60 s missions: delivery and honest conviction in the first seconds versus the steady state (20-60 s)."""
    LM = ["OLSR", "OLSR-W", "OLSR-TM", "OLSR-G"]
    dl = [(n, load(f"long_{n.lower()}")) for n in ("Sparse", "Dense")]
    dl = [(n, d) for n, d in dl if len(d)]
    if not dl:
        return
    rows, agg = [], {}
    for lab, fac, lev, c in LONG_CELLS:
        line = [lab]
        for reg, d in dl:
            x = cell(d, fac, lev)
            for w, lo, hi in WINDOWS:
                s = summ(x[(x["round"] >= lo) & (x["round"] < hi)])
                if not s:
                    line += ["--"] * 3
                    continue
                for m, v in s.items():
                    macro(f"L{reg[0]}{c}{w}{MK[m]}Pdr", f"{v['pdr']:.3f}")
                    macro(f"L{reg[0]}{c}{w}{MK[m]}Hfp", pct(v["hfp"]) if not np.isnan(v["hfp"]) else "--")
                g = s["OLSR-G"]
                for m in ("OLSR-W", "OLSR-TM"):
                    diff = 100 * (g["pdr"] - s[m]["pdr"])
                    p = pval(g["seeds"], s[m]["seeds"])
                    txt = ("0.0" if abs(diff) < 0.05 else f"{diff:+.1f}").replace("-", "$-$") + stars(p)
                    macro(f"L{reg[0]}{c}{w}Diff{MK[m]}", txt)
                    line.append(txt)
                    if c != "Asixteen":
                        agg.setdefault((w, MK[m]), []).append(diff)
                agg.setdefault((w, "hc"), []).append(100 * g["hfp"])
                line.append(pct(g["hfp"]))
        rows.append(" & ".join(line) + r"\\")
    for (w, k), v in agg.items():                      # summary macros for abstract and text
        if k == "hc":
            macro(f"Long{w}HcMax", f"{max(v):.1f}")
        else:
            macro(f"Long{w}{k}Lo", f"{min(v):+.1f}".replace("-", "$-$"))
            macro(f"Long{w}{k}Hi", f"{max(v):.1f}".replace("-", "$-$"))
            macro(f"Long{w}{k}Med", f"{np.median(v):.1f}".replace("-", "$-$"))
    hdr = " & ".join([""] + [f"\\multicolumn{{6}}{{c}}{{{reg}}}" for reg, _ in dl]) + r"\\"
    sub = " & ".join([""] + ["\\multicolumn{3}{c}{1--4\\,s} & \\multicolumn{3}{c}{20--60\\,s}"] * len(dl)) + r"\\"
    sub2 = " & ".join(["Cell"] + ["$\\Delta$WD & $\\Delta$T-m & hc"] * (2 * len(dl))) + r"\\"
    tex = ("\\begin{table}[H]\n\\caption{Long missions (60\\,s, 20 seeds): GeoTrust+ delivery minus the watchdog "
           "($\\Delta$WD) and the robust trust baseline ($\\Delta$T-m), in points, in the first seconds and in the steady "
           "state; hc: honest conviction rate of GeoTrust+ (\\%). All schemes use the windowed watchdog. "
           "*: $p<0.05$, **: $p<0.01$ (Wilcoxon signed-rank over seeds).\\label{tab:long}}\n"
           "\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{l" + "rrr" * (2 * len(dl)) + "}\n"
           "\\toprule\n" + hdr + "\n" + sub + "\n" + sub2 + "\n\\midrule\n" + "\n".join(rows) +
           "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    open(f"{OUT}/tab_long.tex", "w").write(tex)
    # sliding-window delivery, main and mission cells
    fig, axes = plt.subplots(2, len(dl), figsize=(3.4 * len(dl), 4.6), sharex=True, squeeze=False)
    for j, (reg, d) in enumerate(dl):
        for i, (lab, fac, lev, c) in enumerate(LONG_CELLS[:2]):
            ax = axes[i, j]
            x = cell(d, fac, lev)
            for m in LM:
                g = x[x.method == m].groupby("round").e2e_q.mean()
                g = g.rolling(4, min_periods=1).mean()          # evaluations every 0.5 s -> 2 s window
                ax.plot(g.index / 10.0, g.values, color=COL[m], lw=1.3, label=LAB[m])
            ax.set_title(f"{reg}: {lab.split(' (')[0]}", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.3)
            if j == 0:
                ax.set_ylabel("Delivery (2 s window)", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Mission time (s)", fontsize=8)
    axes[0, 0].legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{OUT}/figs/fig_long_drones.pdf")
    plt.close(fig)


def sweep_analysis():
    """M3/M4 appendix: sensitivity of the trust baselines to their parameters, and of GeoTrust+ to per-end ranging noise."""
    TS = [("Default ($\\theta=0.5$, dev.\\ 0.3, $n_{\\min}=10$, full bad-mouthing)", "main", None),
          ("Conviction threshold $\\theta=0.3$", "trust_th", "0.3"), ("$\\theta=0.4$", "trust_th", "0.4"),
          ("$\\theta=0.6$", "trust_th", "0.6"), ("Deviation test 0.15", "trust_dev", "0.15"),
          ("Deviation test 0.5", "trust_dev", "0.5"), ("$n_{\\min}=5$", "trust_nmin", "5.0"),
          ("$n_{\\min}=20$", "trust_nmin", "20.0"), ("Bad-mouthing strength 0.1", "bm_scale", "0.1"),
          ("Bad-mouthing strength 0.3", "bm_scale", "0.3"), ("No bad-mouthing", "badmouth", "False")]
    dl = [(n, load(f"trust_{n.lower()}")) for n in ("Sparse", "Dense")]
    dl = [(n, d) for n, d in dl if len(d)]
    if dl:
        rows, gaps = [], []
        for lab, fac, lev in TS:
            line = [lab]
            for reg, d in dl:
                s = summ(cell(d, fac, lev))
                if "OLSR-G" not in s:
                    line += ["--"] * 4
                    continue
                for m in ("OLSR-T", "OLSR-TM"):
                    line += [f"{s[m]['pdr']:.3f}", pct(s[m]["hfp"])]
                    gaps.append(100 * (s["OLSR-G"]["pdr"] - s[m]["pdr"]))
                line.append(f"{s['OLSR-G']['pdr']:.3f}")
            rows.append(" & ".join(line) + r"\\")
        macro("SensTrustGapLo", f"{min(gaps):.1f}".replace("-", "$-$"))
        macro("SensTrustGapHi", f"{max(gaps):.1f}")
        hdr = " & ".join([""] + [f"\\multicolumn{{5}}{{c}}{{{reg}}}" for reg, _ in dl]) + r"\\"
        sub = " & ".join(["Variant"] + ["T-w & hc & T-m & hc & G+"] * len(dl)) + r"\\"
        tex = ("\\begin{table}[H]\n\\caption{Sensitivity of the trust baselines (main configuration, 20 seeds): delivery "
               "and honest conviction rate (hc, \\%) of weighted (T-w) and robust (T-m) trust for each parameter "
               "variant, with the delivery of GeoTrust+ (G+) on the same seeds. Bad-mouthing strength: fraction of a full "
               "faded history of failures that insiders report about honest drones.\\label{tab:sens}}\n"
               "\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{l" + "rrrrr" * len(dl) + "}\n"
               "\\toprule\n" + hdr + "\n" + sub + "\n\\midrule\n" + "\n".join(rows) +
               "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
        open(f"{OUT}/tab_sens.tex", "w").write(tex)
    dl = [(n, load(f"sind_{n.lower()}")) for n in ("Sparse", "Dense")]
    dl = [(n, d) for n, d in dl if len(d)]
    if dl:
        rows = []
        for lab, fac, lev in (("1\\,cm (default)", "main", None), ("2\\,cm", "sigma_ind", "0.02"),
                              ("5\\,cm", "sigma_ind", "0.05")):
            line = [lab]
            for reg, d in dl:
                s = summ(cell(d, fac, lev))
                g, w = s.get("OLSR-G"), s.get("OLSR-W")
                if g is None:
                    line += ["--"] * 4
                    continue
                line += [f"{g['pdr']:.3f}", pct(g["rec"]), pct(g["hfp"]), f"{w['pdr']:.3f}"]
                c = {"main": "One", "sigma_ind": {"0.02": "Two", "0.05": "Five"}.get(lev)}[fac] if fac != "main" else "One"
                macro(f"Sind{reg[0]}{c}GtPdr", f"{g['pdr']:.3f}")
                macro(f"Sind{reg[0]}{c}GtRec", pct(g["rec"]))
                macro(f"Sind{reg[0]}{c}GtHfp", pct(g["hfp"]))
                macro(f"Sind{reg[0]}{c}WdPdr", f"{w['pdr']:.3f}")
            rows.append(" & ".join(line) + r"\\")
        hdr = " & ".join([""] + [f"\\multicolumn{{4}}{{c}}{{{reg}}}" for reg, _ in dl]) + r"\\"
        sub = " & ".join(["$\\sigma_{\\rm ind}$"] + ["G+ PDR & rec. & hc & WD PDR"] * len(dl)) + r"\\"
        tex = ("\\begin{table}[H]\n\\caption{Sensitivity of GeoTrust+ to the per-end ranging noise $\\sigma_{\\rm ind}$ "
               "(main configuration, 20 seeds; the reciprocity threshold is recalibrated for each value): delivery, "
               "recall and honest conviction rate (hc, \\%) of GeoTrust+, and delivery of the watchdog.\\label{tab:sind}}\n"
               "\\centering\\footnotesize\n\\begin{tabular}{l" + "rrrr" * len(dl) + "}\n"
               "\\toprule\n" + hdr + "\n" + sub + "\n\\midrule\n" + "\n".join(rows) +
               "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
        open(f"{OUT}/tab_sind.tex", "w").write(tex)
        for reg, _ in dl:
            a, b = NUM.get(f"Sind{reg[0]}OneGtRec"), NUM.get(f"Sind{reg[0]}FiveGtRec")
            if a and b:
                macro(f"SindRecDrop{reg[0]}", f"{float(a) - float(b):.1f}")


WD_VARS = [("h30", "$z=3.5$, hold 30\\,s (first revision)"), ("z45", "$z=4.5$, hold 30\\,s"), ("h10", "$z=3.5$, hold 10\\,s"),
           ("z45h10", "\\textbf{$z=4.5$, hold 10\\,s (final)}"), ("z45h5", "$z=4.5$, hold 5\\,s"),
           ("z5h10", "$z=5$, hold 10\\,s"), ("z45k2", "$z=4.5$, two consecutive failures")]


def wd_diag():
    """Watchdog flag rule chosen on tuning seeds 100-102 (scripts/diag_wd.py), dense 60 s runs."""
    f = f"{R}/diag_wd.parquet"
    if not os.path.exists(f):
        return
    d = pd.read_parquet(f)
    early, steady = d[(d["round"] >= 10) & (d["round"] < 40)], d[d["round"] >= 200]
    rows = []
    for v, lab in WD_VARS:
        line = [lab]
        for sc in ("dense_mission", "dense_grey"):
            e = early[(early["var"] == v) & (early.scen == sc)].groupby("method").mean(numeric_only=True)
            t = steady[(steady["var"] == v) & (steady.scen == sc)].groupby("method").mean(numeric_only=True)
            if "OLSR-W" not in e.index:
                line += ["--"] * 5
                continue
            line += [f"{e.loc['OLSR-W', 'pdr']:.3f}", f"{t.loc['OLSR-W', 'pdr']:.3f}", f"{t.loc['OLSR-G', 'pdr']:.3f}",
                     pct(t.loc["OLSR-W", "fex_wd"]), pct(t.loc["OLSR-W", "tpr_wd"])]
        rows.append(" & ".join(line) + r"\\")
    tex = ("\\begin{table}[H]\n\\caption{Watchdog flag rule (dense swarm, 60\\,s runs, tuning seeds disjoint from the "
           "evaluation seeds, 3 seeds per row): delivery of the watchdog (WD) in the first seconds (1--4\\,s) and in the steady "
           "state (20--60\\,s), steady-state delivery of GeoTrust+ (G+), and steady-state share of honest neighbours (hf) "
           "and of insiders (if) flagged by the watchdog (\\%). Mission: formation with gateway traffic and mixed attacks; "
           "grey hole: 20\\% insiders dropping half of the traffic. The window is 2\\,s in every row.\\label{tab:wd}}\n"
           "\\centering\\footnotesize\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular}{lrrrrrrrrrr}\n\\toprule\n"
           " & \\multicolumn{5}{c}{Mission} & \\multicolumn{5}{c}{Grey hole}\\\\\n"
           "Rule" + " & WD 1--4\\,s & WD & G+ & hf & if" * 2 + "\\\\\n\\midrule\n" + "\n".join(rows) +
           "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    open(f"{OUT}/tab_wd.tex", "w").write(tex)
    st = steady[steady["var"] == "h30"].groupby(["scen", "method"]).mean(numeric_only=True)
    fi = steady[steady["var"] == "z45h10"].groupby(["scen", "method"]).mean(numeric_only=True)
    macro("WdDiagOldHi", pct(st.xs("OLSR-W", level="method")["fex_wd"].max()))
    macro("WdDiagNewHi", pct(fi.xs("OLSR-W", level="method")["fex_wd"].max()))


def ns3_delay():
    """M6: ns-3 end-to-end delay and control overhead (10% insiders, 20 seeds, seven attacks pooled + attack-free)."""
    f = f"{R}/ns3_delay.csv"
    if not os.path.exists(f):
        return
    d = pd.read_csv(f)
    d = d[d.frac == 0.1]
    lab = {"rfc": "OLSR", "rfcw": "Watchdog", "rfct": "Topology check", "rfcg": "GeoTrust+"}
    key = {"rfc": "Olsr", "rfcw": "Wd", "rfct": "Topo", "rfcg": "Gt"}
    rows = []
    for m in ("rfc", "rfcw", "rfct", "rfcg"):
        x, z = d[(d.mpr == m) & (d.attack != "none")], d[(d.mpr == m) & (d.attack == "none")]
        if not len(x):
            continue
        v = dict(pdr=x.pdr_post.mean(), p50=x.delay_p50_ms.mean(), p95=x.delay_p95_ms.mean(), mean=x.delay_mean_ms.mean(),
                 ctl=x.ctl_bps_node.mean() / 1e3, tc=x.tc_per_node_s_post.mean(),
                 ctl0=z.ctl_bps_node.mean() / 1e3 if len(z) else np.nan, p95z=z.delay_p95_ms.mean() if len(z) else np.nan)
        for k2, val in v.items():
            k3 = {"p50": "Med", "p95": "Pnf", "ctl0": "Ctlz", "p95z": "Pnfz"}.get(k2, k2.capitalize())
            macro(f"Ns{key[m]}{k3}", f"{val:.3f}" if k2 == "pdr" else f"{val:.1f}" if k2 != "ctl" and k2 != "ctl0" else f"{val:.2f}")
        rows.append(f"{lab[m]} & {v['pdr']:.3f} & {v['p50']:.2f} & {v['p95']:.1f} & {v['mean']:.1f} & {v['tc']:.2f} & "
                    f"{v['ctl']:.2f} & {v['ctl0']:.2f}\\\\")
    tex = ("\\begin{table}[H]\n\\caption{ns-3 delay and control overhead (30 drones, 10\\% insiders, six attacks pooled, "
           "20 seeds each). Delay of the data packets delivered from 10\\,s after the attack onset to the end of the run (median, 95th percentile and mean, "
           "averaged over runs); TC: topology-control messages per drone and second; control load: OLSR bytes sent per drone, "
           "under attack and without attack.\\label{tab:ns3delay}}\n\\centering\\footnotesize\n"
           "\\begin{tabular}{lrrrrrrr}\n\\toprule\n"
           " & & \\multicolumn{3}{c}{Delay (ms)} & & \\multicolumn{2}{c}{Control load (kbit/s)}\\\\\n"
           "Scheme & Delivery & median & p95 & mean & TC/s & attack & none\\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    open(f"{OUT}/tab_ns3_delay.tex", "w").write(tex)


def main():
    os.makedirs(f"{OUT}/figs", exist_ok=True)
    degrees()
    ds, dd = load(f"drones{REV}_sparse"), load(f"drones{REV}_dense")
    dsets = [(n, d) for n, d in (("Sparse", ds), ("Dense", dd)) if len(d)]
    for reg, d in dsets:
        all_macros(reg, d)
    S, D = summ(cell(ds, "main")), summ(cell(dd, "main")) if len(dd) else None
    if D is not None:
        tab_main(S, D)
    for reg, X in (("Sparse", S), ("Dense", D)):
        if X is None:
            continue
        for m in M:
            k = m.replace("-", "").replace("OLSR", "")
            k = {"": "Olsr", "W": "Wd", "T": "Tw", "TM": "Tm", "TOPO": "Topo", "G": "Gt"}[k]
            macro(f"Pdr{k}{reg}", f"{X[m]['pdr']:.3f}")
            macro(f"Rec{k}{reg}", pct(X[m]["rec"]))
            macro(f"Hfp{k}{reg}", pct(X[m]["hfp"]))
            macro(f"Prec{k}{reg}", pct(X[m]["prec"]) if not np.isnan(X[m]["prec"]) else "--")
        macro(f"FexGt{reg}", pct(X["OLSR-G"]["fex"]))
    # trust comparison and mission tables
    spec_trust = [("Main (insiders bad-mouth)", "main", None), ("No lying recommenders", "badmouth", "False"),
                  ("Quorum 1 (robust)", "trust_q", "1"), ("Quorum 3 (robust)", "trust_q", "3"),
                  ("Coordinated framing A15, 20\\%", "scenario", "A15")]
    tab_block(spec_trust, dsets, ["OLSR-W", "OLSR-T", "OLSR-TM", "OLSR-G"],
              "Recommendation-based trust versus GeoTrust+ (30 seeds): end-to-end delivery and honest conviction rate. "
              "T-w: weighted trust with deviation test; T-m: robust median with a quorum of raters.",
              "tab:trust", "tab_trust.tex")
    spec_mis = [("Random waypoint, random pairs", "main", None), ("Formation flight (RPGM)", "scenario", "formation"),
                ("Gateway traffic", "scenario", "gcs"), ("Mission (formation + gateway)", "scenario", "mission"),
                ("Mission, framing A15, 20\\%", "scenario", "mission_A15")]
    tab_block(spec_mis, dsets, ["OLSR", "OLSR-W", "OLSR-TM", "TOPO-OLSR", "OLSR-G"],
              "Drone-mission scenarios (10\\% insiders unless stated, 30 seeds): end-to-end delivery. Topo: topology "
              "check.", "tab:mission", "tab_mission.tex", metric_cols=("pdr",))
    spec_scale = [("$v_{\\max}=1$\\,m/s, $N=50$", "main", None), ("$v_{\\max}=2$\\,m/s", "speed", "2.0"),
                  ("$v_{\\max}=4$\\,m/s", "speed", "4.0"), ("$N=100$", "n", "100"), ("$N=200$ (10 seeds)", "n", "200")]
    tab_block(spec_scale, dsets, ["OLSR", "OLSR-W", "OLSR-TM", "OLSR-G"],
              "Speed and swarm size (10\\% insiders, 30 seeds unless stated): end-to-end delivery and honest "
              "conviction rate.", "tab:scale", "tab_scale.tex")
    # headline ranges
    trust_hfp, gt_hfp, wd_hfp, where = [], [], [], {}
    for reg, d in dsets:
        for (fac, lev), x in d.groupby(["factor", "level"]):
            if fac == "att_frac" or (fac, lev) in (("scenario", "A15"), ("scenario", "mission_A15")):
                continue
            s = summ(x)
            if "OLSR-G" in s:
                gt_hfp.append(s["OLSR-G"]["hfp"]); where[s["OLSR-G"]["hfp"]] = f"{reg}/{fac}={lev}"
            if "OLSR-W" in s:
                wd_hfp.append(s["OLSR-W"]["hfp"])
            for m in ("OLSR-T", "OLSR-TM"):
                if m in s and not (fac == "badmouth"):
                    trust_hfp.append(s[m]["hfp"])
    print("[C3] max G+ honest conviction over 10%-insider cells:", pct(max(gt_hfp)) if gt_hfp else None,
          where.get(max(gt_hfp)) if gt_hfp else None)
    if wd_hfp:
        macro("HiFprWD", pct(max(wd_hfp)))
    if trust_hfp:
        macro("TrustFprLo", pct(min(trust_hfp), 0))
        macro("TrustFprHi", pct(max(trust_hfp), 0))
        macro("HiFprGT", pct(max(gt_hfp)))
    if dsets:
        fig_attacks(dsets)
        fig_frac(dsets)
    # onset campaigns
    os_ = [(n, d) for n, d in (("Sparse", load(f"onset{REV}_sparse")), ("Dense", load(f"onset{REV}_dense"))) if len(d)]
    if os_:
        fig_onset(os_)
        for reg, d in os_:
            for sc, lev in (("Main", ("main", None)), ("Mission", ("scenario", "mission"))):
                cur = onset_curves(cell(d, *lev))
                for m in M[1:]:
                    if m in cur:
                        k = {"OLSR-W": "Wd", "OLSR-T": "Tw", "OLSR-TM": "Tm", "TOPO-OLSR": "Topo", "OLSR-G": "Gt"}[m]
                        t = ttd(cur[m])
                        macro(f"Ttd{k}{sc}{reg}", "n/a" if np.isnan(t) else f"{t:.1f}")
                        c = cur[m]
                        macro(f"RecEnd{k}{sc}{reg}", pct(c[c.index >= 3.5].rec.mean()))
                        macro(f"HfpPost{k}{sc}{reg}", pct(c[c.index >= 0].hfp.mean()))
                        macro(f"HfpPeak{k}{sc}{reg}", pct(c[c.index >= 0].hfp.max()))
                        macro(f"HfpEnd{k}{sc}{reg}", pct(c[c.index >= 3.5].hfp.mean()))
                        t8 = ttd(cur[m], 0.8)
                        macro(f"Ttde{k}{sc}{reg}", "never" if np.isnan(t8) else f"{t8:.1f}")
                x = cell(d, *lev)
                sp = summ(x[x["round"] >= 15])
                for m, v in sp.items():
                    macro(f"PostPdr{MK[m]}{sc}{reg}", f"{v['pdr']:.3f}")
    long_analysis()
    sweep_analysis()
    wd_diag()
    ns3_delay()
    # C3: the headline bound must hold over every 10%-insider result in the paper (grid, onset peaks, long missions)
    if "HiFprGT" in NUM:
        import re
        NUM["HiFprGTGrid"] = NUM["HiFprGT"]
        cand = {k: float(v) for k, v in NUM.items() if v not in ("--", "n/a") and (
            k == "HiFprGT" or k.startswith("HfpPeakGt") or re.match(r"^L[SD](Main|Mis|Vfour|Grey|Atenb|Asixteen)(Early|Steady)GtHfp$", k))}
        kmax = max(cand, key=cand.get)
        print("[C3] overall max G+ honest conviction (10% insiders):", cand[kmax], kmax)
        NUM["HiFprGT"] = f"{cand[kmax]:.1f}"
    with open(f"{OUT}/numbers_drones.tex", "w") as fh:
        fh.write("% generated by scripts/drones_analysis.py -- do not edit\n")
        for k, v in sorted(NUM.items()):
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    json.dump(NUM, open(f"{OUT}/numbers_drones.json", "w"), indent=1)
    print(json.dumps(NUM, indent=0))


if __name__ == "__main__":
    main()
