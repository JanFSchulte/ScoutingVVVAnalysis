#!/usr/bin/env python
"""Per-sample NLO/LO factors of the Zto2Nu-4Jets HT bins, exactly as for zjets_* (legacy kfactor/gen_vpt.py + per_sample.py):
hard-process Z pT from 8 evenly spaced files, DY k(pT) of kfactors.json averaged over the spectrum above 100 GeV.
    python scripts/kfactor_zvv.py <legacy build/cr_constraints/kfactor> <dir with zvv_h<bin>.files LFN lists>
writes <dir>/kfactors_zvv.json (copied to data/corrections/)."""
import json, sys
from multiprocessing import Pool
import numpy as np
K_DIR, SP = sys.argv[1], sys.argv[2]
sys.path.insert(0, K_DIR)
import gen_vpt  # noqa: E402  work() treats names starting with zjets_ as hadronic Z (hard-process pdgId 23)
import functools, uproot  # noqa: E402
gen_vpt.uproot.open = functools.partial(uproot.open, handler=uproot.source.xrootd.XRootDSource)  # fsspec_xrootd fails here
XS_PB = {"200to400": 75.66, "400to800": 13.08, "800to1500": 1.362, "1500to2500": 0.09793, "2500": 0.006665}
K = json.load(open(f"{K_DIR}/kfactors.json"))["DY"]
HIGH = ["100-200", "200-400", "400-600", "600-inf"]
tasks = []
for b in XS_PB:
    lst = [l.strip() for l in open(f"{SP}/zvv_h{b}.files") if l.strip()]
    idx = sorted(set(np.linspace(0, len(lst) - 1, min(8, len(lst))).round().astype(int)))
    tasks += [(f"zjets_zvv_h{b}", "root://eos.cms.rcac.purdue.edu/" + lst[i]) for i in idx]
acc = {b: dict(h=np.zeros(6), tot=0.0, n=0, bad=0, failed=[]) for b in XS_PB}
with Pool(8) as pool:
    for s, path, h, tot, n, nbad, err in pool.imap_unordered(gen_vpt.work, tasks):
        a = acc[s.split("_h")[-1]]
        if err: a["failed"].append([path, err]); continue
        a["h"] += h; a["tot"] += tot; a["n"] += n; a["bad"] += nbad
out = {}
print(f"{'sample':16s} {'xsec LO fb':>10s} {'ev read':>8s} {'bad':>5s} {'frac>100':>8s} {'k':>6s} {'xsec NLO fb':>12s}  fractions 100-200/200-400/400-600/>600")
for b, a in acc.items():
    f = a["h"] / a["tot"]; fh = f[2:]
    kv = np.array([K[x]["k"] for x in HIGH]); ks = float((fh * kv).sum() / fh.sum())
    lo = XS_PB[b] * 1000
    out[f"zvv_h{b}"] = {"ref": "DY", "xsection_lo_fb": lo, "k": ks, "xsection_fb": lo * ks, "frac_above_100": float(fh.sum()),
                        "pt_fractions": f.tolist(), "events_read": a["n"], "bad_events": a["bad"], "failed": a["failed"]}
    print(f"zvv_h{b:12s} {lo:10.6g} {a['n']:8d} {a['bad']:5d} {fh.sum():8.3f} {ks:6.3f} {lo*ks:12.6g}  " + " / ".join(f"{v:.3f}" for v in fh) + (f"  FAILED {len(a['failed'])}" if a["failed"] else ""))
json.dump(out, open(f"{SP}/kfactors_zvv.json", "w"), indent=1)
