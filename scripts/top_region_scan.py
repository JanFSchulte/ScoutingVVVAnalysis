"""Purity scan of the top-enriched regions ("top regions") of the top normalisation.

Per category, the events outside every SR box (signal_region.csv) with p(Top) >= c, msoftdrop_1 in
the mass-fit range (20-250 GeV), for each cut c: MC yields per class (fit-region skims, at the data
luminosity), data counts, top purity, signal (VVV, VH) contamination and the data / MC ratios. The
regions are outside the SR boxes, so the data is not blinded; every data file is checked with
vvv.validation.blinding (no event of an SR box with 50 <= msoftdrop_1 < 150 GeV is counted).

The categories and their massfit settings come from configs/signal_regions/<category>.json (legacy_point
-> ${VVV_LEGACY}/selections/BDT/study_boosted3/sr_granularity/<legacy_point>/qcd_est.json), as for
scripts/estimate_qcd.py. Writes <out>/top_region_scan.json and top_region_scan.md.

Usage: pixi run python scripts/top_region_scan.py --skim-dir DIR --data-skim-dir DIR --sr-dir DIR --out DIR
           [--cuts 0.8 0.9 0.95 ...] [--categories ...] [--training-config JSON]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from vvv.background.qcd_massfit import assign_regions, load_sr_boxes, mass_bin  # noqa: E402
from vvv.background.skims import SkimSetup  # noqa: E402
from vvv.paths import environment, load_config  # noqa: E402
from vvv.validation.blinding import assert_blinded, blind_window  # noqa: E402

CATEGORIES = ("boosted3", "boosted2_resolved", "boosted2_unresolved", "boosted2_leptonic_1lep",
              "boosted2_leptonic_2lep")
SIGNAL = ("VVV", "VH")


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def qcd_est_config(category):
    """configs/qcd_est/<category>.json if the repository overrides it (as scripts/production_v2.sh), else the
    legacy production point's qcd_est.json."""
    override = REPO / "configs" / "qcd_est" / f"{category}.json"
    if override.exists():
        return override
    sr = load_config(REPO / "configs" / "signal_regions" / f"{category}.json")
    return Path(environment()["VVV_LEGACY"]) / "selections/BDT/study_boosted3/sr_granularity" / sr["legacy_point"] \
        / "qcd_est.json"


def scan(category, args, cuts):
    csv = args.sr_dir / category / "signal_region.csv"
    window = blind_window(load_config(args.training_config), category)
    setup = SkimSetup(qcd_est_config(category), args.training_config, category, args.skim_dir, csv, args.out,
                      data_skim_dir=args.data_skim_dir, data_sample=args.data_sample, control_regions=["Top>=0.5"])
    classes = setup.class_names
    top = classes.index("Top")
    boxes = load_sr_boxes(csv, classes)
    edges = setup.massfit.edges
    cuts = np.asarray(cuts)
    mc = {c: np.zeros((len(cuts), 2)) for c in classes}  # sum w, sum w^2 per cut
    entries = {c: np.zeros(len(cuts), dtype=np.int64) for c in classes}

    def select(ev):
        outside = assign_regions(ev["proba"], boxes, classes) == 0
        in_range = mass_bin(ev["mass"], edges) >= 0
        p_top = ev["proba"][:, top]
        return outside & in_range, p_top

    for sample, cls in setup.sample_class.items():
        if sample in setup.exclude:
            continue
        ev = setup._read(setup.skim_dir, sample)
        if ev is None:
            continue
        base, p_top = select(ev)
        for k, c in enumerate(cuts):
            m = base & (p_top >= c)
            mc[cls][k] += (ev["weight"][m].sum(), (ev["weight"][m] ** 2).sum())
            entries[cls][k] += int(m.sum())
    data = np.zeros(len(cuts))
    n_files = 0
    for ev in setup._read(setup.data_skim_dir, setup.data_sample, weight=False, per_file=True):
        base, p_top = select(ev)
        sr = assign_regions(ev["proba"], boxes, classes)
        for k, c in enumerate(cuts):
            m = base & (p_top >= c)
            assert_blinded(sr[m], ev["mass"][m], window)  # outside every SR box: nothing to blind
            data[k] += m.sum()
        n_files += 1
    rows = []
    for k, c in enumerate(cuts):
        y = {cls: float(mc[cls][k][0]) for cls in classes}
        tot = sum(y.values())
        rows.append({"cut": float(c), "data": float(data[k]), "mc": y,
                     "mc_stat": {cls: float(np.sqrt(mc[cls][k][1])) for cls in classes},
                     "mc_entries": {cls: int(entries[cls][k]) for cls in classes}, "mc_total": tot,
                     "top_purity": y["Top"] / tot if tot > 0 else float("nan"),
                     "signal_fraction": sum(y[s] for s in SIGNAL) / tot if tot > 0 else float("nan"),
                     "data_over_mc": data[k] / tot if tot > 0 else float("nan"),
                     "naive_top_norm": (data[k] - (tot - y["Top"])) / y["Top"] if y["Top"] > 0 else float("nan")})
    log(f"{category}: {n_files} data files; " + ", ".join(
        f"c={r['cut']:g}: data {r['data']:.0f}, MC {r['mc_total']:.1f}, top {100 * r['top_purity']:.1f}%"
        for r in rows))
    return {"category": category, "signal_region_csv": str(csv), "lumi": setup.lumi, "mc_scale": setup.mc_scale,
            "mass_range": [float(edges[0]), float(edges[-1])], "classes": classes, "rows": rows}


def markdown(results):
    out = ["# Top-region purity scan", "",
           "Outside every SR box, p(Top) >= c, 20 <= msoftdrop_1 <= 250 GeV; MC at the data luminosity. "
           "naive top_norm = (data - non-top MC) / top MC.", ""]
    for r in results:
        cls = r["classes"]
        out += [f"## {r['category']}", "", "| c | data | MC total | " + " | ".join(cls)
                + " | top purity | signal frac. | data/MC | naive top_norm |",
                "|---" * (len(cls) + 7) + "|"]
        for row in r["rows"]:
            out.append(f"| {row['cut']:g} | {row['data']:.0f} | {row['mc_total']:.1f} | "
                       + " | ".join(f"{row['mc'][c]:.1f}" for c in cls)
                       + f" | {100 * row['top_purity']:.1f}% | {100 * row['signal_fraction']:.2f}% | "
                         f"{row['data_over_mc']:.3f} | {row['naive_top_norm']:.3f} |")
        out.append("")
    return "\n".join(out)


def main():
    env = environment()
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--skim-dir", type=Path, default=Path(env["VVV_DEPOT"]) / "skims_mc_fit_baseline")
    p.add_argument("--data-skim-dir", type=Path, default=Path(env["VVV_DEPOT"]) / "skims_data_baseline")
    p.add_argument("--sr-dir", type=Path, default=Path(env["VVV_WORK"]) / "sr" / "baseline")
    p.add_argument("--training-config", type=Path, default=REPO / "configs" / "training" / "baseline.json")
    p.add_argument("--data-sample", default="data_2024", help="data sample of the data skims (its lumi_fb sets the MC scale)")
    p.add_argument("--categories", nargs="+", default=list(CATEGORIES))
    p.add_argument("--cuts", type=float, nargs="+", default=[0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = [scan(c, args, args.cuts) for c in args.categories]
    (args.out / "top_region_scan.json").write_text(json.dumps(results, indent=1))
    (args.out / "top_region_scan.md").write_text(markdown(results))
    log(f"Wrote {args.out / 'top_region_scan.json'} and top_region_scan.md")


if __name__ == "__main__":
    main()
