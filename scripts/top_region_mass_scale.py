"""Jet-mass scale diagnostic of the top normalisation in the top regions (scripts/top_norm.py).

In the top region of a category (outside every SR box, p(Top) >= c), the MC msoftdrop_1 of every event
is scaled by k (an MC jet-mass scale relative to the skims), the MC is binned like the mass fit (20-250
GeV, 10 GeV), and the binned Poisson likelihood of the data is profiled over the top normalisation (the
other MC fixed). Scanned over k: -2 ln L(k) and the best top_norm(k). k = 1.049 / 1.071 = 0.979 is the
current JMS (the skims were made with JMS 1.071). The likelihood uses the bins from --min-mass (default
40 GeV) up: the skims hold msoftdrop_1 >= 20 GeV only, so for k < 1 nothing would move into the lowest
bins from below. The scores are not recomputed (the 1lep/2lep BDTs are not
mass-decorrelated, so the region itself would move a little too). The data is outside every SR box
(asserted with vvv.validation.blinding).

Writes <out>/mass_scale.json and mass_scale_<category>.pdf/png.

Usage: pixi run python scripts/top_region_mass_scale.py --out DIR [--categories ...] [--cut 0.95]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from top_region_scan import qcd_est_config  # noqa: E402
from vvv.background.qcd_massfit import assign_regions, load_sr_boxes, mass_bin  # noqa: E402
from vvv.background.skims import SkimSetup  # noqa: E402
from vvv.paths import environment, load_config  # noqa: E402
from vvv.validation.blinding import assert_blinded, blind_window  # noqa: E402

JMS_NOW = 1.049 / 1.071


def events(category, args):
    csv = args.sr_dir / category / "signal_region.csv"
    window = blind_window(load_config(args.training_config), category)
    setup = SkimSetup(qcd_est_config(category), args.training_config, category, args.skim_dir, csv, args.out,
                      data_skim_dir=args.data_skim_dir, control_regions=[f"Top>={args.cut}"])
    cls = setup.class_names
    boxes = load_sr_boxes(csv, cls)

    def sel(ev):
        return (assign_regions(ev["proba"], boxes, cls) == 0) & (ev["proba"][:, cls.index("Top")] >= args.cut)

    mc = {"top": ([], []), "other": ([], [])}
    for sample, c in setup.sample_class.items():
        if sample in setup.exclude:
            continue
        ev = setup._read(setup.skim_dir, sample)
        if ev is None:
            continue
        m = sel(ev)
        key = "top" if c == "Top" else "other"
        mc[key][0].append(ev["mass"][m])
        mc[key][1].append(ev["weight"][m])
    mc = {k: (np.concatenate(v[0]), np.concatenate(v[1])) for k, v in mc.items()}
    data = []
    for ev in setup._read(setup.data_skim_dir, setup.data_sample, weight=False, per_file=True):
        m = sel(ev)
        assert_blinded(assign_regions(ev["proba"], boxes, cls)[m], ev["mass"][m], window)
        data.append(ev["mass"][m])
    return setup.massfit.edges, mc, np.concatenate(data)


def nll(n, mu):
    mu = np.maximum(mu, 1e-9)
    return float(np.sum(mu - n * np.log(mu)))


def scan(edges, mc, data, ks, min_mass):
    n = np.histogram(data[mass_bin(data, edges) >= 0], edges)[0].astype(float)
    use = edges[:-1] >= min_mass
    n = np.where(use, n, 0.0)
    rows = []
    for k in ks:
        h = {key: np.where(use, np.histogram(m * k, edges, weights=w)[0], 0.0) for key, (m, w) in mc.items()}
        res = minimize_scalar(lambda t: nll(n, t * h["top"] + h["other"]), bounds=(0.01, 5), method="bounded")
        rows.append({"k": float(k), "top_norm": float(res.x), "nll": float(res.fun),
                     "chi2": float(np.sum(np.where(n > 0, 2 * (res.x * h["top"] + h["other"] - n
                                                           + n * np.log(np.maximum(n, 1) / np.maximum(
                                                               res.x * h["top"] + h["other"], 1e-9))),
                                                   2 * (res.x * h["top"] + h["other"]))))})
    nmin = min(r["nll"] for r in rows)
    for r in rows:
        r["q"] = 2 * (r["nll"] - nmin)
    return n, rows


def plot(category, edges, mc, n, rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplhep as hep

    plt.style.use(hep.style.CMS)
    best = min(rows, key=lambda r: r["q"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(20, 8))
    k = np.array([r["k"] for r in rows])
    a1.plot(k, [r["q"] for r in rows], color="black", label=r"$-2\Delta\ln L$")
    a1.set_xlabel("MC jet-mass scale k (relative to the skims)")
    a1.set_ylabel(r"$-2\Delta\ln L$ (top_norm profiled)")
    a1.axvline(1.0, color="grey", ls="--")
    a1.axvline(JMS_NOW, color="#e42536", ls=":", label="current JMS (1.049/1.071)")
    b = a1.twinx()
    b.plot(k, [r["top_norm"] for r in rows], color="#5790fc")
    b.set_ylabel("best top_norm", color="#5790fc")
    a1.legend(fontsize=14)
    a1.set_title(category, fontsize=18)
    c = 0.5 * (edges[:-1] + edges[1:])
    for kk, style in ((1.0, "-"), (best["k"], "--")):
        r = min(rows, key=lambda x: abs(x["k"] - kk))
        h = {key: np.histogram(m * r["k"], edges, weights=w)[0] for key, (m, w) in mc.items()}
        pred = r["top_norm"] * h["top"] + h["other"]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(n > 0, n / pred, np.nan)
        a2.stairs(ratio, edges, ls=style, label=f"k = {r['k']:.3f}, top_norm = {r['top_norm']:.3f}")
    a2.errorbar(c, np.ones_like(c), fmt="none")
    a2.axhline(1, color="grey")
    a2.set_ylim(0.3, 1.7)
    a2.set_xlabel(r"$m_{SD}$ (leading AK8) [GeV]")
    a2.set_ylabel("data / fitted MC")
    a2.legend(fontsize=14)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=80)
    plt.close(fig)


def main():
    env = environment()
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--skim-dir", type=Path, default=Path(env["VVV_DEPOT"]) / "skims_mc_fit_baseline")
    p.add_argument("--data-skim-dir", type=Path, default=Path(env["VVV_DEPOT"]) / "skims_data_baseline")
    p.add_argument("--sr-dir", type=Path, default=Path(env["VVV_WORK"]) / "sr" / "baseline")
    p.add_argument("--training-config", type=Path, default=REPO / "configs" / "training" / "baseline.json")
    p.add_argument("--categories", nargs="+", default=["boosted2_leptonic_1lep", "boosted2_leptonic_2lep"])
    p.add_argument("--cut", type=float, default=0.95)
    p.add_argument("--min-mass", type=float, default=40.0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ks = np.round(np.arange(0.85, 1.0501, 0.005), 4)
    out = {}
    for cat in args.categories:
        edges, mc, data = events(cat, args)
        n, rows = scan(edges, mc, data, ks, args.min_mass)
        best = min(rows, key=lambda r: r["q"])
        at = {name: min(rows, key=lambda r: abs(r["k"] - kv)) for name, kv in (("k1", 1.0), ("jms_now", JMS_NOW))}
        nb = int((edges[:-1] >= args.min_mass).sum())
        out[cat] = {"cut": args.cut, "min_mass": args.min_mass, "best": best, **at, "rows": rows, "n_bins": nb}
        print(f"{cat}: best k = {best['k']:.3f} (top_norm {best['top_norm']:.3f}, chi2 {best['chi2']:.1f}/{nb - 2}); "
              f"k = 1: top_norm {at['k1']['top_norm']:.3f}, chi2 {at['k1']['chi2']:.1f}, q {at['k1']['q']:.1f}; "
              f"k = {JMS_NOW:.3f}: top_norm {at['jms_now']['top_norm']:.3f}, q {at['jms_now']['q']:.1f}", flush=True)
        plot(cat, edges, mc, n, rows, args.out / f"mass_scale_{cat}.pdf")
    (args.out / "mass_scale.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
