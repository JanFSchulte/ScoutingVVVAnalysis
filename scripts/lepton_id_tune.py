#!/usr/bin/env python
"""Tight lepton IDs on top of the veto IDs, from the tables of scripts/lepton_id_dump.py.

Greedy cut tightening, separately for barrel and endcap electrons (|eta| < 1.479) and for muons: starting from
the veto ID, each step tightens the one variable cut that removes the most non-prompt leptons while losing
STEP (relative) of the prompt leptons still passing, until the prompt efficiency reaches each target (relative
to the veto ID). Prompt leptons: VVV and ttbar; non-prompt: ttbar, QCD, W+jets and Z+jets; each group is
normalised to the same total weight within its class, so that no single sample dominates. Optimised on
even event numbers, evaluated on odd ones.

  python scripts/lepton_id_tune.py DIR [--targets 0.95 0.9 0.85 0.8]
Writes DIR/tight_ids.json (cuts per working point) and DIR/tight_ids.md.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BARREL = 1.479
# name: (function of the table, direction): every cut is "value <= cut"; lower cuts use a negated variable.
ELE_VARS = {
    "sigmaIetaIeta": lambda d: d.sigmaIetaIeta,
    "abs_dEtaIn": lambda d: d.dEtaIn.abs(),
    "abs_dPhiIn": lambda d: d.dPhiIn.abs(),
    "hOverE": lambda d: d.hOverE,
    "abs_ooEMOop": lambda d: d.ooEMOop.abs(),
    "missingHits": lambda d: d.missingHits,
    "trackIso_rel": lambda d: d.trackIso / d.pt,
    "ecalIso_rel": lambda d: d.ecalIso / d.pt,
    "hcalIso_rel": lambda d: d.hcalIso / d.pt,
    "abs_d0": lambda d: d.bestTrack_d0.abs(),
    "abs_dz": lambda d: d.bestTrack_dz.abs(),
    "trk_chi2ndf": lambda d: d.bestTrack_chi2overndf,
}
MU_VARS = {
    "trackIso_rel": lambda d: d.trackIso / d.pt,
    "ecalIso_rel": lambda d: d.ecalIso / d.pt,
    "hcalIso_rel": lambda d: d.hcalIso / d.pt,
    "abs_dxy": lambda d: d.trk_dxy.abs(),
    "sip_dxy": lambda d: (d.trk_dxy / d.trk_dxyError).abs(),
    "abs_dz": lambda d: d.trk_dz.abs(),
    "normchi2": lambda d: d.normchi2,
    "neg_nValidPixelHits": lambda d: -d.nValidPixelHits,
    "neg_nTrackerLayers": lambda d: -d.nTrackerLayersWithMeasurement,
    "neg_nMatchedStations": lambda d: -d.nRecoMuonMatchedStations,
}
PROMPT_GROUPS = ("VVV", "ttbar")
NONPROMPT_GROUPS = ("ttbar", "QCD", "W+jets", "Z+jets")


def balanced_weights(d):
    """Weights with every (class, group) normalised to a total of 1."""
    w = np.zeros(len(d))
    for prompt, groups in ((True, PROMPT_GROUPS), (False, NONPROMPT_GROUPS)):
        for g in groups:
            m = ((d.prompt == prompt) & (d.group == g)).to_numpy()
            tot = d.weight.to_numpy()[m].sum()
            if tot > 0:
                w[m] = d.weight.to_numpy()[m] / tot
    return w


def greedy(values, prompt_w, fake_w, targets, step):
    """values: {name: array}; returns {target: {name: cut}} (only tightened cuts) and the path."""
    cuts = {k: np.inf for k in values}
    passing = np.ones(len(prompt_w), dtype=bool)
    p0 = prompt_w.sum()
    out, path = {}, []
    todo = sorted(targets, reverse=True)
    while todo:
        p_now = prompt_w[passing].sum()
        best = None
        for name, v in values.items():
            cand = passing & np.isfinite(v)
            pw, fw, vv = prompt_w[cand], fake_w[cand], v[cand]
            order = np.argsort(vv)
            cum_p = np.cumsum(pw[order])
            # largest cut that keeps (1 - step) of the current prompt weight
            k = np.searchsorted(cum_p, (1 - step) * p_now)
            if k >= len(vv):
                continue
            cut = vv[order][k]
            keep = passing & ~(np.isfinite(v) & (v > cut))
            removed_fake = fake_w[passing].sum() - fake_w[keep].sum()
            lost_prompt = p_now - prompt_w[keep].sum()
            if lost_prompt <= 0:
                continue
            score = removed_fake / lost_prompt
            if best is None or score > best[0]:
                best = (score, name, cut, keep)
        if best is None:
            break
        _, name, cut, keep = best
        cuts[name] = min(cuts[name], float(cut))
        passing = keep
        eff = prompt_w[passing].sum() / p0
        path.append((name, float(cut), eff, fake_w[passing].sum() / fake_w.sum()))
        while todo and eff <= todo[0]:
            out[todo.pop(0)] = {k: c for k, c in cuts.items() if np.isfinite(c)}
    return out, path


def apply(d, variables, cuts):
    keep = np.ones(len(d), dtype=bool)
    for name, cut in cuts.items():
        v = variables[name](d).to_numpy()
        keep &= ~(np.isfinite(v) & (v > cut))
    return keep


def efficiencies(d, keep):
    rows = {}
    for prompt in (True, False):
        for g in sorted(d.group.unique()):
            for near in (False, True):
                m = ((d.prompt == prompt) & (d.group == g) & ((d.dr_ak8 < 0.8) == near)).to_numpy()
                w = d.weight.to_numpy()[m]
                if m.sum() < 50:
                    continue
                rows[("prompt" if prompt else "non-prompt", g, "near AK8" if near else "away")] = \
                    (keep[m] * w).sum() / w.sum()
    return rows


def tune(d, variables, regions, targets, step):
    train = d[(d.event % 2) == 0]
    result = {}
    for rname, rmask in regions.items():
        t = train[rmask(train)]
        w = balanced_weights(t)
        values = {k: f(t).to_numpy().astype(np.float64) for k, f in variables.items()}
        wps, path = greedy(values, np.where(t.prompt, w, 0.0), np.where(~t.prompt, w, 0.0), targets, step)
        result[rname] = {"working_points": {f"{tgt:.2f}": c for tgt, c in wps.items()},
                         "path": [{"var": n, "cut": c, "prompt_eff": e, "fake_eff": f} for n, c, e, f in path]}
    return result


def evaluate(d, variables, regions, result, wp):
    test = d[(d.event % 2) == 1]
    keep = np.zeros(len(test), dtype=bool)
    for rname, rmask in regions.items():
        m = rmask(test).to_numpy()
        keep[m] = apply(test[m], variables, result[rname]["working_points"][wp])
    return efficiencies(test, keep)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir", type=Path)
    p.add_argument("--targets", type=float, nargs="+", default=[0.95, 0.90, 0.85, 0.80])
    p.add_argument("--step", type=float, default=0.005)
    args = p.parse_args()
    out, md = {}, ["# Tight lepton IDs (greedy cut tightening on top of the veto IDs)", "",
                   "Optimised on even, evaluated on odd event numbers. Efficiencies are relative to the veto ID "
                   "(weighted), per class/group and for leptons within/outside dR 0.8 of an AK8 jet.", ""]
    for flavour, variables, regions in (
            ("electron", ELE_VARS, {"barrel": lambda d: d.eta.abs() < BARREL, "endcap": lambda d: d.eta.abs() >= BARREL}),
            ("muon", MU_VARS, {"all": lambda d: d.eta.abs() >= 0})):
        d = pd.read_parquet(args.dir / f"{flavour}s.parquet")
        res = tune(d, variables, regions, args.targets, args.step)
        out[flavour] = res
        wps = [f"{t:.2f}" for t in sorted(args.targets, reverse=True)]
        md += [f"## {flavour}s", ""]
        for rname, r in res.items():
            md += [f"### {rname}: cuts (value <= cut; neg_ = lower cut on the negated variable)", "",
                   "| variable | " + " | ".join(f"WP{float(w)*100:.0f}" for w in wps) + " |", "|---" * (len(wps) + 1) + "|"]
            names = sorted({n for w in wps for n in r["working_points"].get(w, {})})
            for n in names:
                md.append(f"| {n} | " + " | ".join(
                    f"{r['working_points'][w][n]:.4g}" if n in r["working_points"].get(w, {}) else "-" for w in wps) + " |")
            md.append("")
        evals = {w: evaluate(d, variables, regions, res, w) for w in wps if all(w in r["working_points"] for r in res.values())}
        keys = sorted(next(iter(evals.values())).keys())
        md += ["### efficiency on the test half (relative to veto)", "",
               "| class | group | where | " + " | ".join(f"WP{float(w)*100:.0f}" for w in evals) + " |",
               "|---" * (len(evals) + 3) + "|"]
        for k in keys:
            md.append(f"| {k[0]} | {k[1]} | {k[2]} | " + " | ".join(f"{evals[w].get(k, np.nan):.3f}" for w in evals) + " |")
        md.append("")
    (args.dir / "tight_ids.json").write_text(json.dumps(out, indent=1))
    (args.dir / "tight_ids.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
