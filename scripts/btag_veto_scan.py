"""AK4 b-veto scan on the MC fit-region skims: SRs re-optimised for each veto threshold.

The veto is bvsall_max < t on ScoutingPFJetRecluster2_scoutUParT_bvsall_max_dR0p4, the per-event
maximum of the UParT b-vs-all discriminant over the AK4 jets with deltaR > 0.4 from the selected
AK8 jets (the only per-event b-tag information in the skims; the per-jet inputs of the cleaned
deltaR > 0.8 jets are not stored). The skims already carry the category threshold
bvsall_max < 0.5, so "none" is the baseline selection and t < 0.5 tightens it; events without
such a jet (bvsall_max = -99) always pass.

Steps:

- run: scripts/optimise_signal_regions.py (--cells --deterministic) per category and threshold
  with --extra-thresholds, one at a time (--parallel N runs N small categories side by side;
  boosted2_unresolved, ~67 GB, always alone and last), into <out>/<category>/<tag>/; finished
  points (signal_region_report.json present) are skipped.
- summary: Z_comb, SR yields per class, the fraction of each class kept by the veto in the
  msoftdrop_1 window, per category and threshold -> <out>/scan.json, scan.md, scan_<cat>.png.
- skims: veto-filtered copies of the skims with the columns estimate_qcd.py --skim-dir reads
  (proba_<class>, weight, msoftdrop_1), for the binned mass-fit check (scripts/fitcheck_massfit.py
  with a skim_dir + sr_dir variant).

Usage: python scripts/btag_veto_scan.py {run,summary,skims} --out DIR [--categories ...] [--thresholds none 0.4 ...]
"""

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

BRANCH = "ScoutingPFJetRecluster2_scoutUParT_bvsall_max_dR0p4"
MASS = "ScoutingFatPFJetRecluster_msoftdrop_1"
CATEGORIES = ("boosted2_leptonic_2lep", "boosted2_leptonic_1lep", "boosted3", "boosted2_resolved",
              "boosted2_unresolved")
BIG = ("boosted2_unresolved",)


def tag(t):
    return "none" if t is None else f"t{t:.3f}"


def parse_thresholds(values):
    return [None if v == "none" else float(v) for v in values]


def run_point(args, cat, t):
    out = args.out / cat / tag(t)
    if (out / "signal_region_report.json").exists():
        return f"{cat} {tag(t)}: exists"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(REPO / "scripts" / "optimise_signal_regions.py"),
           str(REPO / "configs" / "signal_regions" / f"{cat}.json"), "--skim-dir", str(args.skim_dir),
           "--training-config", str(args.training_config), "--category", cat, "--output-dir", str(out),
           "--cells", "--deterministic", "--threads", str(args.threads)]
    if t is not None:
        cmd += ["--extra-thresholds", json.dumps({BRANCH: [None, t]})]
    t0 = time.time()
    with open(out / "optimise.log", "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=REPO)
    status = "ok" if r.returncode == 0 else f"FAILED ({r.returncode})"
    return f"{cat} {tag(t)}: {status} in {time.time() - t0:.0f} s"


def run(args):
    thresholds = parse_thresholds(args.thresholds)
    small = [(c, t) for c in args.categories if c not in BIG for t in thresholds]
    big = [(c, t) for c in args.categories if c in BIG for t in thresholds]
    with ThreadPoolExecutor(args.parallel) as pool:
        for msg in pool.map(lambda ct: run_point(args, *ct), small):
            print(msg, flush=True)
    for c, t in big:
        print(run_point(args, c, t), flush=True)


def class_fractions(skim_dir, tcfg, cat, thresholds):
    """Weighted yield per class in the msoftdrop_1 window and the fraction kept by each veto."""
    import pyarrow.dataset as ds

    window = tcfg["categories"][cat]["thresholds"][MASS]
    excluded = set(tcfg["categories"][cat].get("exclude_samples", []))
    out = {}
    for cls, members in tcfg["class_groups"].items():
        w, b = [], []
        for s in members:
            p = Path(skim_dir) / s / cat / "nominal"
            if s in excluded or not p.exists():
                continue
            t = ds.dataset(p).to_table(columns=["weight", BRANCH, MASS])
            m = t[MASS].to_numpy()
            sel = (m > window[0]) & (m < window[1])
            w.append(t["weight"].to_numpy()[sel])
            b.append(t[BRANCH].to_numpy()[sel])
        w, b = np.concatenate(w), np.concatenate(b)
        out[cls] = {"yield": float(w.sum()),
                    "kept": {tag(t): float(w[b < t].sum() / w.sum()) if t is not None else 1.0 for t in thresholds}}
    return out


def summary(args):
    from vvv.paths import load_config

    tcfg = load_config(args.training_config)
    thresholds = parse_thresholds(args.thresholds)
    result = {"branch": BRANCH, "skim_dir": str(args.skim_dir), "categories": {}}
    lines = ["# b-veto scan: SRs re-optimised per veto threshold (counting Z_comb, deterministic, cells)", "",
             f"Veto: `{BRANCH} < t` on top of the baseline threshold < 0.5 (`none`). Yields at 255.8 fb^-1, "
             "summed over the SRs; 'kept' = fraction of the class kept by the veto in the msoftdrop_1 window "
             "before any SR.", ""]
    for cat in args.categories:
        fr = class_fractions(args.skim_dir, tcfg, cat, thresholds)
        rows = []
        for t in thresholds:
            path = args.out / cat / tag(t) / "signal_region_report.json"
            if not path.exists():
                continue
            r = json.loads(path.read_text())
            bkg = {}
            for b in r["bins"]:
                for k, v in b.get("backgrounds", {}).items():
                    bkg[k] = bkg.get(k, 0.0) + v
            rows.append({"t": t, "tag": tag(t), "Z_comb": r["Z_comb"], "n_sr": len(r["bins"]),
                         "S": sum(b["S"] for b in r["bins"]), "B": sum(b["B"] for b in r["bins"]),
                         "Z_sr": [b["significance"] for b in r["bins"]],
                         "S_sr": [b["S"] for b in r["bins"]], "B_sr": [b["B"] for b in r["bins"]],
                         "sigma_B_sr": [b.get("sigma_B", b["B_err"]) for b in r["bins"]],
                         "backgrounds": bkg,
                         "kept": {c: v["kept"][tag(t)] for c, v in fr.items()}})
        result["categories"][cat] = {"window_yields": {c: v["yield"] for c, v in fr.items()}, "points": rows}
        if not rows:
            continue
        ref = next((r for r in rows if r["t"] is None), rows[0])
        classes = sorted({k for r in rows for k in r["backgrounds"]}, key=list(tcfg["class_groups"]).index)
        lines += [f"## {cat}", "",
                  "| t | Z_comb | dZ/Z | S (SRs) | B (SRs) | " + " | ".join(f"{c} (SRs)" for c in classes)
                  + " | kept VVV | kept VH | kept Top | kept VV | kept VJets | kept QCD |",
                  "|---" * (5 + len(classes) + 6) + "|"]
        for r in rows:
            lines.append(
                f"| {r['tag']} | {r['Z_comb']:.3f} | {r['Z_comb'] / ref['Z_comb'] - 1:+.1%} | {r['S']:.1f} | {r['B']:.0f} | "
                + " | ".join(f"{r['backgrounds'].get(c, 0):.1f}" for c in classes) + " | "
                + " | ".join(f"{r['kept'][c]:.3f}" for c in tcfg["class_groups"]) + " |")
        lines.append("")
    (args.out / "scan.json").write_text(json.dumps(result, indent=1))
    (args.out / "scan.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    plot(result, args.out)


def plot(result, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cats = [c for c, v in result["categories"].items() if v["points"]]
    fig, axes = plt.subplots(1, len(cats), figsize=(5 * len(cats), 4.5), squeeze=False)
    for ax, cat in zip(axes[0], cats):
        pts = result["categories"][cat]["points"]
        x = [0.5 if p["t"] is None else p["t"] for p in pts]
        order = np.argsort(x)
        ref = next((p for p in pts if p["t"] is None), pts[0])
        ax.plot(np.array(x)[order], [pts[i]["Z_comb"] / ref["Z_comb"] for i in order], "o-", label="Z_comb / Z_comb(none)")
        ax.plot(np.array(x)[order], [pts[i]["kept"]["VVV"] for i in order], "s--", label="VVV kept")
        ax.plot(np.array(x)[order], [pts[i]["kept"]["Top"] for i in order], "^--", label="Top kept")
        ax.axhline(1, color="grey", lw=0.8)
        ax.set_xlabel("veto: bvsall_max < t (0.5 = baseline)")
        ax.set_title(cat, fontsize=11)
        ax.set_ylim(0.3, 1.15)
    axes[0][0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "scan.png", dpi=110)
    plt.close(fig)


def skims(args):
    """Veto-filtered skims (proba_<class>, weight, msoftdrop_1) for estimate_qcd.py --skim-dir."""
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    from vvv.ml.inference import CLASSES
    from vvv.paths import load_config

    (t,) = parse_thresholds(args.thresholds)
    tcfg = load_config(args.training_config)
    samples = [s for members in tcfg["class_groups"].values() for s in members]
    columns = [f"proba_{c}" for c in CLASSES] + ["weight", MASS]
    out_root = args.out / f"skims_{tag(t)}"
    for s in samples:
        src = Path(args.skim_dir) / s
        if not (src / "_DONE.json").exists():
            continue
        dst = out_root / s
        if (dst / "_DONE.json").exists():
            continue
        for cat in args.categories:
            p = src / cat / "nominal"
            if not p.exists():
                continue
            table = ds.dataset(p).to_table(columns=columns + [BRANCH])
            if t is not None:
                table = table.filter(np.asarray(table[BRANCH].to_numpy() < t))
            (dst / cat / "nominal").mkdir(parents=True, exist_ok=True)
            pq.write_table(table.select(columns), dst / cat / "nominal" / "part-00000.parquet")
        meta = json.loads((src / "_DONE.json").read_text())
        meta["btag_veto"] = {"branch": BRANCH, "below": t, "source": str(src)}
        (dst / "_DONE.json").write_text(json.dumps(meta, indent=1))
        print(f"{s}: done", flush=True)


def main():
    from vvv.paths import expand

    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("run", "summary", "skims"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--skim-dir", type=Path, default=Path(expand("${VVV_DEPOT}/skims_mc_fit_baseline")))
    p.add_argument("--training-config", type=Path, default=REPO / "configs" / "training" / "baseline.json")
    p.add_argument("--categories", nargs="+", default=list(CATEGORIES))
    p.add_argument("--thresholds", nargs="+", default=["none", "0.4", "0.3", "0.2", "0.1"])
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--parallel", type=int, default=1, help="small categories run side by side")
    args = p.parse_args()
    {"run": run, "summary": summary, "skims": skims}[args.step](args)


if __name__ == "__main__":
    main()
