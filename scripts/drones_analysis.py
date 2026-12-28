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
    atk = ["A1", "A2", "A9", "A10a", "A10b", "A12", "A13", "A14", "PHY"]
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
         ("attack", "A13"): "Athirteen", ("attack", "A14"): "Afourteen", ("attack", "PHY"): "Aphy"}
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


def main():
    os.makedirs(f"{OUT}/figs", exist_ok=True)
    degrees()
    ds, dd = load("drones_sparse"), load("drones_dense")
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
    trust_hfp, gt_hfp = [], []
    for reg, d in dsets:
        for fac, lev in (("main", None), ("scenario", "mission"), ("scenario", "formation"), ("scenario", "gcs")):
            s = summ(cell(d, fac, lev))
            if "OLSR-G" in s:
                gt_hfp.append(s["OLSR-G"]["hfp"])
            for m in ("OLSR-T", "OLSR-TM"):
                if m in s:
                    trust_hfp.append(s[m]["hfp"])
    if trust_hfp:
        macro("TrustFprLo", pct(min(trust_hfp), 0))
        macro("TrustFprHi", pct(max(trust_hfp), 0))
        macro("HiFprGT", pct(max(gt_hfp)))
    if dsets:
        fig_attacks(dsets)
        fig_frac(dsets)
    # onset campaigns
    os_ = [(n, d) for n, d in (("Sparse", load("onset_sparse")), ("Dense", load("onset_dense"))) if len(d)]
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
    with open(f"{OUT}/numbers_drones.tex", "w") as fh:
        fh.write("% generated by scripts/drones_analysis.py -- do not edit\n")
        for k, v in sorted(NUM.items()):
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    json.dump(NUM, open(f"{OUT}/numbers_drones.json", "w"), indent=1)
    print(json.dumps(NUM, indent=0))


if __name__ == "__main__":
    main()
