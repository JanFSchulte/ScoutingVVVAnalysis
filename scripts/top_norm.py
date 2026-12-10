"""Top (ttbar + single top) normalisation from binned mass fits to data in top-enriched regions.

The top regions are, per category, the events outside every SR box with p(Top) >= c (SPEC categories
{name: {"cut": c}}). They are outside the SR boxes by construction, so their data is not blinded
(scripts/estimate_qcd.py --control-region, which asserts it per data file). Everything else is the
category's mass fit: the fail region (now outside the SR boxes and the top region), the fitted QCD with
the TF_MC from the fail region for the ABCD categories, the QCD from MC for 1lep/2lep, the smoothed VV
templates. The Top process gets a free normalisation (vvv.stats.datacards rate_params: top_norm).

SPEC (configs/top_norm/top_regions.json): skim_dir, data_skim_dir, sr_dir, training_config, categories
{category: {cut}}, combine {lumi_unc, trigger_unc, xsec_unc_json, enabled_nuisances, ...}, top_norm
{init, range}, reference (the category of the measurement, default boosted2_leptonic_1lep), and optionally
massfit_overrides {category: {key: value}}: massfit settings replacing those of the legacy qcd_est.json
(written to OUT/inputs/<cat>/qcd_est.json), e.g. {"range": [20, 480], "width": 230} for a single bin
20-250 GeV (the skims end at 250 GeV, so the second bin is empty and gets no card bin).

Steps (--steps, default all):
- inputs:  scripts/estimate_qcd.py --skim-dir ... --control-region 'Top>=c' per category -> OUT/inputs/<cat>/
- cards:   OUT/cards/shared: the five channels with one top_norm (also every channel alone, its own top_norm);
           OUT/cards/separate: the five channels with top_norm_<cat> each (for the likelihood-ratio test)
- fits:    per fit (each category alone, the shared fit, the separate fit): text2workspace, MultiDimFit
           (--algo singles, r = 1 frozen: the SM VVV/VH, negligible here), a likelihood scan of top_norm,
           FitDiagnostics (pre-/post-fit shapes); for the separate fit the profile of a common value
           (-M MultiDimFit --algo fixed), i.e. q = -2 ln(L_shared / L_separate), chi2 with n-1 dof
- summary: OUT/top_norm.json and top_norm.md (values, compatibility), plots in OUT/plots/

Combine runs natively in a cmsenv of ${VVV_CMSSW} (vvv.stats.combine_run.cms_shell).

Usage: pixi run python scripts/top_norm.py SPEC --out DIR [--steps inputs,cards,fits,summary] [--jobs N] [--force]
"""

import argparse
import json
import math
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from vvv.paths import environment, load_config  # noqa: E402
from vvv.stats.combine_run import cms_shell, shell_quote  # noqa: E402

STEPS = ("inputs", "cards", "fits", "summary")
SHORT = {"boosted3": "b3", "boosted2_resolved": "res", "boosted2_unresolved": "unres",
         "boosted2_leptonic_1lep": "1lep", "boosted2_leptonic_2lep": "2lep"}
LABEL = {"boosted3": "boosted3", "boosted2_resolved": "resolved", "boosted2_unresolved": "unresolved",
         "boosted2_leptonic_1lep": "1lep", "boosted2_leptonic_2lep": "2lep"}
PROCS = (("bkg_top", "Top", "#e42536"), ("bkg_qcd", "QCD", "#5790fc"), ("bkg_vjets", "V+jets", "#f89c20"),
         ("bkg_vv", "VV", "#964a8b"), ("signal", "VVV + VH", "#9c9ca1"))
# --cminPreScan --cminPreFit 1: without them the fits of the large hadronic top regions abort at the first step
# (Minuit2 status -1) or stop in a higher local minimum (Minuit: unresolved top_norm 0.52 at NLL + 210)
COMBINE_OPTS = "-m 120 --cminDefaultMinimizerStrategy 0 --cminPreScan --cminPreFit 1"


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


DATA_LUMI = [54.2]  # fb^-1 of the spec's data sample (plot labels), set in main


def qcd_est_config(category):
    """configs/qcd_est/<category>.json if the repository overrides it (as scripts/production_v2.sh), else the
    legacy production point's qcd_est.json."""
    override = REPO / "configs" / "qcd_est" / f"{category}.json"
    if override.exists():
        return override
    sr = load_config(REPO / "configs" / "signal_regions" / f"{category}.json")
    return Path(environment()["VVV_LEGACY"]) / "selections/BDT/study_boosted3/sr_granularity" / sr["legacy_point"] \
        / "qcd_est.json"


# -------------------- inputs --------------------


def make_inputs(spec, out, force, jobs):
    def one(cat):
        d = out / "inputs" / cat
        if (d / "qcd_abcd_yields.root").exists() and not force:
            return 0
        d.mkdir(parents=True, exist_ok=True)
        config = qcd_est_config(cat)
        override = spec.get("massfit_overrides", {}).get(cat)
        if override:
            raw = json.loads(config.read_text())
            raw["massfit"][cat].update(override)
            config = d / "qcd_est.json"
            config.write_text(json.dumps(raw, indent=1))
        cmd = [sys.executable, str(REPO / "scripts" / "estimate_qcd.py"), str(config),
               "--skim-dir", spec["skim_dir"], "--data-skim-dir", spec["data_skim_dir"],
               "--training-config", spec["training_config"], "--category", cat,
               "--signal-region-csv", str(Path(spec["sr_dir"]) / cat / "signal_region.csv"),
               "--control-region", f"Top>={spec['categories'][cat]['cut']:g}", "--output-dir", str(d), "--plots",
               *(["--data-sample", spec["data_sample"]] if spec.get("data_sample") else [])]
        with open(out / "logs" / f"inputs_{cat}.log", "w") as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        log(f"  inputs {cat}: status {r.returncode}")
        return r.returncode

    with ThreadPoolExecutor(jobs) as pool:
        if any(pool.map(one, spec["categories"])):
            sys.exit("estimate_qcd.py failed (see OUT/logs/inputs_*.log)")


# -------------------- cards --------------------


def registry_stub(spec, out):
    """combine.C class registry: the training config's class_groups and the legacy sample.json."""
    d = out / "registry" / "baseline"
    d.mkdir(parents=True, exist_ok=True)
    tcfg = load_config(spec["training_config"])
    (d / "config.json").write_text(json.dumps({
        "class_groups": tcfg["class_groups"],
        "sample_config": str(Path(environment()["VVV_LEGACY"]) / "src" / "sample.json"),
        "note": f"combine.C class registry stub from {spec['training_config']}"}, indent=1))
    return str(d)


def card_config(spec, out, name, rate_params):
    cats = list(spec["categories"])
    reg = registry_stub(spec, out)
    cfg = dict(spec["combine"], output_dir=str(out / "cards" / name), data_mode="observed",
               scenario_scopes=["combined"], keep_work=True, rate_params=rate_params,
               channels=[{"name": c, "root_file": str(out / "inputs" / c / "qcd_abcd_yields.root"), "bdt_root": reg}
                         for c in cats])
    path = out / "cards" / name / "combine.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=1))
    return path


def make_cards(spec, out, force):
    from vvv.stats.datacards import load_config as load_card_config
    from vvv.stats.datacards import write_all

    tn = spec.get("top_norm", {})
    base = {"class": "Top", "init": tn.get("init", 1.0), "range": tn.get("range", [0.0, 5.0])}
    variants = {"shared": [dict(base, name="top_norm")],
                "separate": [dict(base, name=f"top_norm_{SHORT[c]}", channels=[c]) for c in spec["categories"]]}
    for name, rps in variants.items():
        manifest = out / "cards" / name / "datacards.json"
        if manifest.exists() and not force:
            continue
        path = card_config(spec, out, name, rps)
        with open(out / "logs" / f"cards_{name}.log", "w") as f:
            m = write_all(load_card_config(path), log=lambda msg: f.write(msg + "\n"))
        failed = [r["tag"] for r in m["runs"] if r["status"] != "ok"]
        if failed:
            sys.exit(f"cards {name}: runs not ok: {failed}")
        log(f"  cards {name}: {len(m['runs'])} runs")


# -------------------- fits --------------------


def fit_list(spec, out):
    """(name, manifest run, POIs) of every fit."""
    shared = json.loads((out / "cards" / "shared" / "datacards.json").read_text())
    sep = json.loads((out / "cards" / "separate" / "datacards.json").read_text())

    def run(m, tag):
        return next(r for r in m["runs"] if r["tag"] == tag)

    fits = [(cat, run(shared, f"channel_{cat}_abcd_combined_combined"), ["top_norm"]) for cat in spec["categories"]]
    fits.append(("shared", run(shared, "abcd_combined_combined"), ["top_norm"]))
    fits.append(("separate", run(sep, "abcd_combined_combined"), [f"top_norm_{SHORT[c]}" for c in spec["categories"]]))
    return fits


def fit_commands(name, run, pois, rng, scan_points):
    """Shell commands of one fit, in the run's work directory."""
    cards = " ".join(shell_quote(c) for c in run["cards"])
    poi_opt = f"--redefineSignalPOIs {','.join(pois)} --setParameters r=1 --freezeParameters r"
    ranges = ":".join(f"{p}={rng[0]:g},{rng[1]:g}" for p in pois)
    cmds = [("workspace", f"combineCards.py {cards} > datacard.txt && text2workspace.py datacard.txt -m 120 "
             f"-o ws.root"),
            ("best", f"combine -M MultiDimFit ws.root {COMBINE_OPTS} {poi_opt} --setParameterRanges {ranges} "
             f"--algo singles --robustFit 1 --saveFitResult --saveWorkspace -n .{name}.best")]
    if len(pois) == 1:
        cmds.append(("diagnostics", f"combine -M FitDiagnostics ws.root {COMBINE_OPTS} {poi_opt} "
                     f"--setParameterRanges {ranges} --robustFit 1 --skipBOnlyFit --saveShapes --saveWithUncertainties "
                     f"--numToysForShapes 200 -n .{name}"))
    return cmds


def run_fit(spec, out, name, run, pois, force):
    work = Path(run["work"])
    rng = spec.get("top_norm", {}).get("range", [0.0, 5.0])
    log_path = out / "logs" / f"fit_{name}.log"
    done = work / f"higgsCombine.{name}.best.MultiDimFit.mH120.root"
    if done.exists() and not force:
        return read_best(work, name, pois)
    log_path.write_text("")
    for label, cmd in fit_commands(name, run, pois, rng, 0):
        with open(log_path, "a") as f:
            f.write(f"$ {cmd}\n")
        r = cms_shell(spec["cmssw_src"], cmd, work, log_path, append=True)
        if r.returncode != 0:
            raise RuntimeError(f"fit {name}: {label} failed (rc={r.returncode}), see {log_path}")
    return read_best(work, name, pois)


def read_best(work, name, pois):
    """--algo singles: per POI the best fit (quantileExpected -1) and the 68% CL interval (the two other
    rows of that POI: the crossings of -2 dlnL = 1, the other POIs profiled)."""
    import uproot

    with uproot.open(work / f"higgsCombine.{name}.best.MultiDimFit.mH120.root") as f:
        t = f["limit"].arrays(library="np")
    q = t["quantileExpected"]
    best_row = int(np.flatnonzero(np.isclose(q, -1.0))[0])
    out = {}
    for p in pois:
        v = t[p]
        best = float(v[best_row])
        other = [float(x) for i, x in enumerate(v) if i != best_row and not math.isclose(x, best, rel_tol=1e-9)]
        lo = min([x for x in other if x < best], default=math.nan)
        hi = max([x for x in other if x > best], default=math.nan)
        out[p] = {"value": best, "lo": lo, "hi": hi, "err_down": best - lo, "err_up": hi - best}
    return out


def run_scan(spec, out, name, run, poi, center, err, force, points=41):
    """Profile likelihood scan of one POI over center +- 4 err (within the range)."""
    import uproot

    work = Path(run["work"])
    path = work / f"higgsCombine.{name}.scan.MultiDimFit.mH120.root"
    rng = spec.get("top_norm", {}).get("range", [0.0, 5.0])
    lo, hi = max(rng[0], center - 4 * err), min(rng[1], center + 4 * err)
    if not path.exists() or force:
        cmd = (f"combine -M MultiDimFit higgsCombine.{name}.best.MultiDimFit.mH120.root --snapshotName MultiDimFit "
               f"{COMBINE_OPTS} --redefineSignalPOIs {poi} --setParameters r=1 --freezeParameters r "
               f"--algo grid --points {points} --setParameterRanges {poi}={lo:.6g},{hi:.6g} -n .{name}.scan")
        log_path = out / "logs" / f"scan_{name}.log"
        log_path.write_text(f"$ {cmd}\n")
        r = cms_shell(spec["cmssw_src"], cmd, work, log_path, append=True)
        if r.returncode != 0:
            raise RuntimeError(f"scan {name} failed, see {log_path}")
    with uproot.open(path) as f:
        t = f["limit"].arrays([poi, "deltaNLL", "quantileExpected"], library="np")
    keep = t["quantileExpected"] > -0.5
    order = np.argsort(t[poi][keep])
    return t[poi][keep][order], 2 * t["deltaNLL"][keep][order]


def common_value_test(spec, out, run, pois, t_hat, err, force, n=21):
    """q = -2 ln L(t, ..., t) / L(separate), minimised over t: MultiDimFit --algo fixed on the separate
    workspace (deltaNLL relative to its own best fit) for t around the shared best fit."""
    import uproot

    work = Path(run["work"])
    ts = np.linspace(t_hat - 1.5 * err, t_hat + 1.5 * err, n)
    q = []
    log_path = out / "logs" / "common_value.log"
    if force or not log_path.exists():
        log_path.write_text("")
    for i, t in enumerate(ts):
        path = work / f"higgsCombine.separate.fixed{i}.MultiDimFit.mH120.root"
        if not path.exists() or force:
            fixed = ",".join(f"{p}={t:.8g}" for p in pois)
            cmd = (f"combine -M MultiDimFit higgsCombine.separate.best.MultiDimFit.mH120.root --snapshotName MultiDimFit "
                   f"{COMBINE_OPTS} --redefineSignalPOIs {','.join(pois)} --setParameters r=1 --freezeParameters r "
                   f"--algo fixed --fixedPointPOIs {fixed} -n .separate.fixed{i}")
            with open(log_path, "a") as f:
                f.write(f"$ {cmd}\n")
            r = cms_shell(spec["cmssw_src"], cmd, work, log_path, append=True)
            if r.returncode != 0:
                raise RuntimeError(f"common-value point {t} failed, see {log_path}")
        with uproot.open(path) as f:
            d = f["limit"].arrays(["deltaNLL", "quantileExpected"], library="np")
        point = d["deltaNLL"][d["quantileExpected"] > -0.5]
        q.append(float(2 * point[0]) if point.size else np.nan)  # no entry: the fixed-point fit did not converge
    q = np.array(q)
    failed = ts[np.isnan(q)].tolist()
    k = int(np.nanargmin(q))
    # parabola through the minimum and its neighbours
    if 0 < k < n - 1 and np.isfinite(q[k - 1:k + 2]).all():
        a, b, c = np.polyfit(ts[k - 1:k + 2], q[k - 1:k + 2], 2)
        t_min, q_min = -b / (2 * a), c - b * b / (4 * a)
    else:
        t_min, q_min = ts[k], q[k]
    return {"t": ts.tolist(), "q": [None if np.isnan(x) else x for x in q.tolist()], "failed_points": failed,
            "t_min": float(t_min), "q_min": float(q_min)}


# -------------------- shapes and plots --------------------


BIN_RE = re.compile(r"^ch(\d+)_(.+)_(fail|sr\d+)_m(\d+)$")


def read_shapes(work, name, cats):
    """FitDiagnostics shapes as {(cat, region): {"prefit"|"postfit": {proc: (values, errors)}, "data": (y, lo, hi),
    "bins": [j]}}; the ch<k> of the combined card is the k-th card's channel."""
    import uproot

    out = {}
    with uproot.open(work / f"fitDiagnostics.{name}.root") as f:
        for stage, d in (("prefit", "shapes_prefit"), ("postfit", "shapes_fit_s")):
            for key in f[d].keys(recursive=False, cycle=False):
                m = BIN_RE.match(key)
                if not m:
                    continue
                cat, region, j = cats[int(m[1]) - 1], m[3], int(m[4])
                if not key.startswith(f"ch{m[1]}_{cat}_"):
                    raise RuntimeError(f"bin {key} is not of channel {cat}")
                e = out.setdefault((cat, region), {"prefit": {}, "postfit": {}, "data": {}, "bins": set()})
                e["bins"].add(j)
                sub = f[f"{d}/{key}"]
                names = sub.keys(recursive=False, cycle=False)
                for proc in names:
                    obj = sub[proc]
                    if not obj.classname.startswith(("TH1", "TGraph")):
                        continue  # total_covar (TH2)
                    if proc == "data":
                        x, y = obj.values()
                        e["data"][j] = float(y[0])
                        continue
                    v, err = obj.values(), obj.errors()
                    e[stage].setdefault(proc, {})[j] = (float(v[0]), float(err[0]))
    return out


def deviance(shapes, cat, region, stage):
    """Poisson deviance 2 sum(mu - n + n ln(n / mu)) of the data against the total prediction, and the bins."""
    e = shapes[(cat, region)]
    tot = e[stage].get("total", {})
    d = 0.0
    for j in sorted(e["bins"]):
        mu, n = max(tot.get(j, (0.0, 0.0))[0], 1e-9), e["data"].get(j, 0.0)
        d += 2 * (mu - n + (n * math.log(n / mu) if n > 0 else 0.0))
    return d, len(e["bins"])


def plot_shapes(shapes, edges, cat, region, title, path, lumi):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplhep as hep

    plt.style.use(hep.style.CMS)
    e = shapes[(cat, region)]
    bins = sorted(e["bins"])
    n = len(edges) - 1
    fig, axes = plt.subplots(2, 2, figsize=(20, 10), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    data = np.array([e["data"].get(j, np.nan) if j in bins else np.nan for j in range(n)])
    for col, stage in enumerate(("prefit", "postfit")):
        ax, rax = axes[0, col], axes[1, col]
        bottom = np.zeros(n)
        for proc, label, color in reversed(PROCS):
            v = np.array([e[stage].get(proc, {}).get(j, (0.0, 0.0))[0] for j in range(n)])
            if not v.any():
                continue
            ax.stairs(bottom + v, edges, baseline=bottom, fill=True, color=color, label=label)
            bottom = bottom + v
        tot = e[stage].get("total", {})
        t = np.array([tot.get(j, (np.nan, 0))[0] for j in range(n)])
        terr = np.array([tot.get(j, (0, 0))[1] for j in range(n)])
        ax.stairs(t + terr, edges, baseline=t - terr, fill=True, color="none", hatch="///", edgecolor="grey",
                  linewidth=0, label="Unc.")
        c = 0.5 * (edges[:-1] + edges[1:])
        ok = np.isfinite(data)
        ax.errorbar(c[ok], data[ok], yerr=np.sqrt(np.maximum(data[ok], 0)), fmt="o", color="black", label="Data")
        ax.set_ylabel("Events / 10 GeV")
        ax.legend(fontsize=14, ncols=2, title=f"{title}, {'pre-fit' if stage == 'prefit' else 'post-fit'}",
                  title_fontsize=15)
        ax.set_ylim(0, 1.45 * np.nanmax(np.r_[data[ok], t[np.isfinite(t)]]))
        hep.cms.label(ax=ax, llabel="Private Work", data=True, lumi=round(lumi, 1), com=13.6, fontsize=16)
        with np.errstate(divide="ignore", invalid="ignore"):
            rax.errorbar(c[ok], data[ok] / t[ok], yerr=np.sqrt(np.maximum(data[ok], 0)) / t[ok], fmt="o", color="black")
            rax.stairs(1 + terr / t, edges, baseline=1 - terr / t, fill=True, color="none", hatch="///",
                       edgecolor="grey", linewidth=0)
        rax.axhline(1, color="grey", ls="--")
        rax.set_ylim(0.5, 1.5)
        rax.set_ylabel("Data / pred.")
        rax.set_xlabel(r"$m_{SD}$ (leading AK8) [GeV]")
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=80)
    plt.close(fig)


def plot_scans(scans, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplhep as hep

    plt.style.use(hep.style.CMS)
    fig, ax = plt.subplots(figsize=(10, 8))
    for name, (x, q) in scans.items():
        ax.plot(x, q, label=name, lw=3 if name in ("1lep", "shared") else 1.5)
    ax.axhline(1, color="grey", ls="--")
    ax.axhline(4, color="grey", ls=":")
    ax.set_ylim(0, 9)
    ax.set_xlabel("top_norm")
    ax.set_ylabel(r"$-2\Delta\ln L$")
    ax.legend(fontsize=16)
    hep.cms.label(ax=ax, llabel="Private Work", data=True, lumi=DATA_LUMI[0], com=13.6, fontsize=16)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=80)
    plt.close(fig)


def plot_comparison(values, shared, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplhep as hep

    plt.style.use(hep.style.CMS)
    fig, ax = plt.subplots(figsize=(10, 7))
    names = list(values)
    y = np.arange(len(names))[::-1]
    ax.axvspan(shared["value"] - shared["err_down"], shared["value"] + shared["err_up"], color="#e42536", alpha=0.25,
               label=f"shared fit {shared['value']:.3f} $^{{+{shared['err_up']:.3f}}}_{{-{shared['err_down']:.3f}}}$")
    ax.axvline(shared["value"], color="#e42536")
    ax.axvline(1.0, color="grey", ls="--")
    for yi, n in zip(y, names):
        v = values[n]
        ax.errorbar([v["value"]], [yi], xerr=[[v["err_down"]], [v["err_up"]]], fmt="o", color="black", capsize=4)
        ax.text(1.02, yi, f"{v['value']:.3f} +{v['err_up']:.3f} -{v['err_down']:.3f}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=14)
    ax.set_yticks(y, [LABEL.get(n, n) for n in names])
    ax.set_xlabel("top_norm")
    ax.legend(fontsize=14, loc="upper left")
    hep.cms.label(ax=ax, llabel="Private Work", data=True, lumi=DATA_LUMI[0], com=13.6, fontsize=16)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=80)
    plt.close(fig)


# -------------------- summary --------------------


def chi2_compat(values):
    """Weighted mean and chi2 of the values against it, each with the error on the side of the mean
    (iterated), and the p-value with n - 1 dof."""
    from scipy.stats import chi2

    v = np.array([x["value"] for x in values])
    up = np.array([x["err_up"] for x in values])
    dn = np.array([x["err_down"] for x in values])
    mean = float(np.average(v, weights=1 / (0.5 * (up + dn)) ** 2))
    for _ in range(20):
        s = np.where(v < mean, up, dn)
        mean = float(np.average(v, weights=1 / s ** 2))
    s = np.where(v < mean, up, dn)
    c2 = float(np.sum(((v - mean) / s) ** 2))
    return {"weighted_mean": mean, "weighted_mean_err": float(1 / np.sqrt(np.sum(1 / s ** 2))), "chi2": c2,
            "ndf": len(v) - 1, "p_value": float(chi2.sf(c2, len(v) - 1)),
            "pulls": ((v - mean) / s).tolist()}


def summary(spec, out, results):
    from scipy.stats import chi2

    cats = list(spec["categories"])
    ref = spec.get("reference", "boosted2_leptonic_1lep")
    per = {c: results["fits"][c]["top_norm"] for c in cats}
    compat = chi2_compat([per[c] for c in cats])
    lr = results["common_value"]
    lr["ndf"] = len(cats) - 1
    lr["p_value"] = float(chi2.sf(max(lr["q_min"], 0.0), lr["ndf"]))
    out_json = {"spec": spec, "reference": ref, "per_category": per, "shared": results["fits"]["shared"]["top_norm"],
                "separate": results["fits"]["separate"], "chi2_compatibility": compat, "likelihood_ratio": lr,
                "regions": results.get("regions", {})}
    (out / "top_norm.json").write_text(json.dumps(out_json, indent=1))
    lines = [f"| category | cut | top_norm (alone) | top_norm ({len(cats)} POIs, simultaneous) | pull vs weighted mean |",
             "|---|---|---|---|---|"]
    for i, c in enumerate(cats):
        v = per[c]
        s = results["fits"]["separate"][f"top_norm_{SHORT[c]}"]
        lines.append(f"| {LABEL[c]} | p(Top) >= {spec['categories'][c]['cut']:g} | {v['value']:.3f} +{v['err_up']:.3f} "
                     f"-{v['err_down']:.3f} | {s['value']:.3f} +{s['err_up']:.3f} -{s['err_down']:.3f} | "
                     f"{compat['pulls'][i]:+.2f} |")
    sh = out_json["shared"]
    lines += ["", f"Shared fit (one top_norm, {len(cats)} channels): {sh['value']:.3f} +{sh['err_up']:.3f} "
                  f"-{sh['err_down']:.3f}", "",
              f"chi2 of the {len(cats)} values against their weighted mean {compat['weighted_mean']:.3f} "
              f"+- {compat['weighted_mean_err']:.3f}: {compat['chi2']:.2f} / {compat['ndf']} (p = {compat['p_value']:.3f})",
              f"Likelihood ratio, one shared vs {len(cats)} free top_norm: q = {lr['q_min']:.2f} / {lr['ndf']} "
              f"(p = {lr['p_value']:.3f}), common value at the minimum {lr['t_min']:.3f}"]
    if lr.get("failed_points"):
        lines.append("(fixed-point fits that did not converge, left out: "
                     + ", ".join(f"{t:.4f}" for t in lr["failed_points"]) + ")")
    (out / "top_norm.md").write_text("\n".join(lines) + "\n")
    log("\n".join(lines))
    return out_json


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("spec", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", default=",".join(STEPS))
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    spec = load_config(args.spec)
    from vvv.samples import load_samples
    DATA_LUMI[0] = round(float(load_samples()[spec.get("data_sample", "data_2024")].lumi_fb), 1)
    spec.setdefault("cmssw_src", environment()["VVV_CMSSW"])
    if not Path(spec["training_config"]).is_absolute():
        spec["training_config"] = str(REPO / spec["training_config"])
    out = args.out
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "plots").mkdir(exist_ok=True)
    steps = args.steps.split(",")
    cats = list(spec["categories"])
    if "inputs" in steps:
        log("inputs")
        make_inputs(spec, out, args.force, min(args.jobs, 3))
    if "cards" in steps:
        log("cards")
        make_cards(spec, out, args.force)
    results_path = out / "fit_results.json"
    if "fits" in steps:
        log("fits")
        fits = fit_list(spec, out)
        with ThreadPoolExecutor(args.jobs) as pool:
            best = dict(zip([f[0] for f in fits], pool.map(lambda f: run_fit(spec, out, *f, args.force), fits)))
        results = {"fits": best, "scans": {}}
        scan_jobs = [(n, r, pois[0]) for n, r, pois in fits if len(pois) == 1]

        def scan(job):
            n, r, poi = job
            b = best[n][poi]
            err = max(b["err_up"], b["err_down"]) if np.isfinite(b["err_up"]) else 0.2
            return run_scan(spec, out, n, r, poi, b["value"], err, args.force)

        with ThreadPoolExecutor(args.jobs) as pool:
            for (n, _, _), (x, q) in zip(scan_jobs, pool.map(scan, scan_jobs)):
                results["scans"][n] = {"x": x.tolist(), "q": q.tolist()}
        sep = next(f for f in fits if f[0] == "separate")
        sh = best["shared"]["top_norm"]
        results["common_value"] = common_value_test(spec, out, sep[1], sep[2], sh["value"],
                                                    max(sh["err_up"], sh["err_down"]), args.force)
        results_path.write_text(json.dumps(results, indent=1))
    if "summary" in steps:
        log("summary")
        results = json.loads(results_path.read_text())
        regions = {}
        for c in cats:
            s = json.loads((out / "inputs" / c / "qcd_est_summary.json").read_text())
            regions[c] = {"control_regions": s.get("control_regions"), "data_pass": s["data"]["pass_unblinded"][0],
                          "data_fail": s["data"]["fail"], "groups_window": s["signal_regions"][0]["groups"]}
        results["regions"] = regions
        summary(spec, out, results)
        plot_scans({LABEL.get(n, n): (np.array(v["x"]), np.array(v["q"])) for n, v in results["scans"].items()},
                   out / "plots" / "scan_top_norm.pdf")
        plot_comparison({c: results["fits"][c]["top_norm"] for c in cats}, results["fits"]["shared"]["top_norm"],
                        out / "plots" / "top_norm_comparison.pdf")
        fits = fit_list(spec, out)
        gof = {}
        for n, r, pois in fits:
            if len(pois) != 1:
                continue
            work = Path(r["work"])
            chans = r["card_channels"]
            shapes = read_shapes(work, n, chans)
            gof[n] = {f"{c}/{reg}": {st: dict(zip(("deviance", "bins"), deviance(shapes, c, reg, st)))
                                     for st in ("prefit", "postfit")} for c, reg in shapes}
            import uproot

            for cat in chans:
                with uproot.open(out / "inputs" / cat / "qcd_abcd_yields.root") as f:
                    edges = f["massfit/fail/qcd_true/yield"].axis().edges()
                for region in ("sr1", "fail"):
                    if (cat, region) not in shapes:
                        continue
                    label = "top region" if region == "sr1" else "fail region"
                    title = f"{LABEL[cat]} {label} ({'own fit' if n == cat else 'shared fit'})"
                    plot_shapes(shapes, edges, cat, region, title,
                                out / "plots" / f"{n}_{SHORT[cat]}_{'top' if region == 'sr1' else 'fail'}.pdf", 54.2)
        (out / "gof.json").write_text(json.dumps(gof, indent=1))
        lines = ["| fit | region | bins | deviance pre-fit | deviance post-fit |", "|---|---|---|---|---|"]
        for n, regs in gof.items():
            for k, v in regs.items():
                lines.append(f"| {LABEL.get(n, n)} | {k} | {v['postfit']['bins']} | {v['prefit']['deviance']:.1f} | "
                             f"{v['postfit']['deviance']:.1f} |")
        with open(out / "top_norm.md", "a") as f:
            f.write("\nPoisson deviance of the data against the prediction (FitDiagnostics totals):\n\n"
                    + "\n".join(lines) + "\n")
        log(f"Wrote {out / 'top_norm.json'}, top_norm.md, gof.json and plots/")


if __name__ == "__main__":
    main()
