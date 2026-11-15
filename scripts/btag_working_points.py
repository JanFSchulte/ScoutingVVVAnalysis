"""AK4 b-tagging working points of the scouting UParT tagger, from MC jet flavour (hadronFlavour).

Two steps:

- extract: reads a few NanoAOD files per sample (XRootD, the `vvv run` redirector logic) on local
  processes (no Dask), applies the analysis preselection, jet corrections and objects (nominal),
  and writes per file one Parquet table of AK4 jets (`ak4_all`: jet ID, pT > 30 GeV, |eta| < 2.5,
  every UParT output, hadron/parton flavour, deltaR to the selected AK8 jets, the event category)
  and one of the three leading AK8 jets (GlobalParT outputs, b/c-hadron counts).
- derive: from the AK4 tables, the per-jet discriminant b-vs-all = (probb + probbb +
  probleptonicB) / (sum of all six classes) and alternatives, the loose/medium/tight working
  points at the target light (udsg, hadronFlavour 0) mistag rates in the reference sample(s), the
  b efficiency and c mistag at each WP (also in the other samples and among the cleaned jets),
  ROC curves and efficiency-vs-pT plots, and the AK8 study (b hadrons inside the selected AK8
  jets, GlobalParT b-like outputs). Writes working_points.json, performance.json and plots.

Usage:
  python scripts/btag_working_points.py extract --samples ttbar_semilep:4 qcd_ht600to800:2 ... --output-dir DIR [--workers N]
  python scripts/btag_working_points.py derive --input-dir DIR --output-dir DIR [--reference ttbar_semilep] [--plots]
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

UPART = ("probb", "probbb", "probleptonicB", "probc", "probg", "probuds")
GLOPART = ("QCD", "Xbb", "Xbc", "Xbs", "Xcc", "Xcs", "Xgg", "Xqq", "Xss", "Xtauhtaue", "Xtauhtauh",
           "Xtauhtaum", "Xud")
TARGETS = {"loose": 1e-1, "medium": 1e-2, "tight": 1e-3}


# --- extract ----------------------------------------------------------------


def extract_file(sample, index, path, output_dir):
    """Per-jet AK4 and AK8 tables of one NanoAOD file (preselected events, nominal jets)."""
    import awkward as ak
    import pyarrow as pa
    import pyarrow.parquet as pq
    from coffea.nanoevents import NanoEventsFactory

    from vvv.config import DEFAULT
    from vvv.objects import min_delta_r
    from vvv.schema import VVVScoutingSchema
    from vvv.selection import EventSelection, category_index, preselection

    out_ak4 = Path(output_dir) / "ak4" / f"{sample}_{index}.parquet"
    out_ak8 = Path(output_dir) / "ak8" / f"{sample}_{index}.parquet"
    if out_ak4.exists() and out_ak8.exists():
        return sample, index, "exists"
    events = NanoEventsFactory.from_root({path: "Events"}, schemaclass=VVVScoutingSchema, mode="virtual").events()
    events = events[ak.to_numpy(preselection(events, DEFAULT))]
    obj = EventSelection(DEFAULT)(events, is_mc=True)[0]["nominal"]
    cat = category_index(obj["categories"])
    gen_weight = ak.to_numpy(events.genWeight).astype(np.float32)
    evt = ak.to_numpy(events.event)

    jets = obj["ak4_all"]
    n = ak.to_numpy(ak.num(jets))
    flat = lambda x: ak.to_numpy(ak.flatten(x))  # noqa: E731
    ak4 = {
        "event": np.repeat(evt, n),
        "category": np.repeat(cat, n).astype(np.int8),
        "genWeight": np.repeat(gen_weight, n),
        "pt": flat(jets.pt).astype(np.float32),
        "eta": flat(jets.eta).astype(np.float32),
        "hadronFlavour": flat(jets.hadronFlavour).astype(np.int8),
        "partonFlavour": flat(jets.partonFlavour).astype(np.int16),
        "genJetIdx": flat(jets.genJetIdx).astype(np.int16),
        "dr_sel2": flat(min_delta_r(jets, obj["ak8_sel2"])).astype(np.float32),
        "dr_sel3": flat(min_delta_r(jets, obj["ak8_sel3"])).astype(np.float32),
    }
    for p in UPART:
        ak4[p] = flat(jets[f"scoutUParT_{p}"]).astype(np.float32)
        ak4[f"{p}_TT4Q"] = flat(jets[f"scoutUParT_{p}_TT4Q"]).astype(np.float32)

    fat = obj["ak8_sel3"]
    n8 = ak.to_numpy(ak.num(fat))
    in_sel2 = min_delta_r(fat, obj["ak8_sel2"]) < 1e-6
    ak8 = {
        "event": np.repeat(evt, n8),
        "category": np.repeat(cat, n8).astype(np.int8),
        "genWeight": np.repeat(gen_weight, n8),
        "slot": flat(ak.local_index(fat)).astype(np.int8),
        "in_sel2": flat(in_sel2),
        "pt": flat(fat.pt).astype(np.float32),
        "eta": flat(fat.eta).astype(np.float32),
        "msoftdrop": flat(fat.msoftdrop).astype(np.float32),
        "hadronFlavour": flat(fat.hadronFlavour).astype(np.int8),
        "nBHadrons": flat(fat.nBHadrons).astype(np.int8),
        "nCHadrons": flat(fat.nCHadrons).astype(np.int8),
        "partonFlavour": flat(fat.partonFlavour).astype(np.int16),
        "topWCategory": flat(fat.topWCategory).astype(np.int16),
    }
    for p in GLOPART:
        ak8[p] = flat(fat[f"scoutGlobalParT_prob_{p}"]).astype(np.float32)

    for table, path_out in ((ak4, out_ak4), (ak8, out_ak8)):
        path_out.parent.mkdir(parents=True, exist_ok=True)
        tmp = path_out.with_suffix(".tmp")
        pq.write_table(pa.table(table), tmp)
        os.replace(tmp, path_out)
    return sample, index, f"{len(evt)} events, {len(ak4['pt'])} AK4, {len(ak8['pt'])} AK8"


def extract(args):
    from vvv.cli import _load_filelist

    jobs = []
    for spec in args.samples:
        sample, _, n = spec.partition(":")
        files = _load_filelist(sample, args.redirector)[: int(n or 1)]
        jobs += [(sample, i, f) for i, f in enumerate(files)]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("X509_CERT_DIR", "/cvmfs/cms.cern.ch/grid/etc/grid-security/certificates")
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(extract_file, s, i, f, str(args.output_dir)): (s, i) for s, i, f in jobs}
        for fut in as_completed(futures):
            try:
                print(*fut.result(), flush=True)
            except Exception as err:  # noqa: BLE001 - report and go on with the other files
                print(*futures[fut], f"FAILED {type(err).__name__}: {err}", flush=True)


# --- derive -----------------------------------------------------------------


def discriminants(t):
    """Per-jet candidate b discriminants (the UParT classes sum to 1 per jet)."""
    b = t["probb"] + t["probbb"] + t["probleptonicB"]
    total = b + t["probc"] + t["probg"] + t["probuds"]
    b4 = t["probb_TT4Q"] + t["probbb_TT4Q"] + t["probleptonicB_TT4Q"]
    total4 = b4 + t["probc_TT4Q"] + t["probg_TT4Q"] + t["probuds_TT4Q"]
    return {
        "bvsall": b / np.where(total > 0, total, 1.0),
        "bvsl": b / np.where(b + t["probg"] + t["probuds"] > 0, b + t["probg"] + t["probuds"], 1.0),
        "probb": t["probb"],
        "bvsall_TT4Q": b4 / np.where(total4 > 0, total4, 1.0),
    }


def load_tables(directory, kind):
    import pyarrow.parquet as pq

    out = {}
    for f in sorted((Path(directory) / kind).glob("*.parquet")):
        sample = f.stem.rsplit("_", 1)[0]
        t = pq.read_table(f)
        d = {c: t[c].to_numpy() for c in t.column_names}
        d["file"] = np.full(t.num_rows, int(f.stem.rsplit("_", 1)[1]), dtype=np.int16)
        d["key"] = (d["file"].astype(np.int64) << 40) | d["event"].astype(np.int64)  # unique per sample
        out.setdefault(sample, []).append(d)
    return {s: {c: np.concatenate([p[c] for p in parts]) for c in parts[0]} for s, parts in out.items()}


def cut_at_mistag(values, target):
    """Threshold t with fraction(values > t) = target (unweighted jets)."""
    return float(np.quantile(values, 1.0 - target))


def rates(disc, flav, thr):
    out = {}
    for name, sel in (("b", flav == 5), ("c", flav == 4), ("udsg", flav == 0)):
        n = int(sel.sum())
        k = int((disc[sel] > thr).sum())
        eff = k / n if n else float("nan")
        out[name] = {"eff": eff, "err": float(np.sqrt(eff * (1 - eff) / n)) if n else float("nan"), "n_jets": n}
    return out


def merge(tables, samples):
    return {c: np.concatenate([tables[s][c] for s in samples]) for c in tables[samples[0]]}


def roc(disc, flav, n=400):
    thr = np.unique(np.quantile(disc, np.linspace(0, 1, n)))
    sig = np.sort(disc[flav == 5])
    out = {}
    for name, code in (("udsg", 0), ("c", 4)):
        bkg = np.sort(disc[flav == code])
        out[name] = (1 - np.searchsorted(sig, thr, side="right") / len(sig),
                     1 - np.searchsorted(bkg, thr, side="right") / len(bkg))
    return out


def derive(args):
    tables = load_tables(args.input_dir, "ak4")
    log = []

    def say(msg=""):
        print(msg, flush=True)
        log.append(msg)

    say(f"AK4 jets per sample: {{{', '.join(f'{s}: {len(t['pt'])}' for s, t in tables.items())}}}")
    refs = [s for s in tables if any(s.startswith(r) for r in args.reference)]
    ref = merge(tables, refs)
    # light: hadronFlavour 0 and matched to a generator jet (pileup jets excluded from the definition)
    light_pu = (ref["hadronFlavour"] == 0) & (ref["genJetIdx"] < 0)
    say(f"reference {refs}: {len(ref['pt'])} jets; b {np.sum(ref['hadronFlavour'] == 5)}, "
        f"c {np.sum(ref['hadronFlavour'] == 4)}, udsg {np.sum(ref['hadronFlavour'] == 0)} "
        f"(of which unmatched/pileup {light_pu.sum()})")
    flav_ref = np.where(light_pu, -1, ref["hadronFlavour"])

    discs = discriminants(ref)
    wps = {}
    perf = {"reference_samples": refs, "light_definition": "hadronFlavour == 0 and genJetIdx >= 0",
            "jets": "ak4_all (jet ID, pT > 30 GeV, |eta| < 2.5) in preselected events", "discriminants": {}}
    for name, d in discriminants(ref).items():
        light = d[flav_ref == 0]
        perf["discriminants"][name] = {}
        for wp, target in TARGETS.items():
            thr = cut_at_mistag(light, target)
            r = rates(d, flav_ref, thr)
            perf["discriminants"][name][wp] = {"threshold": thr, **r}
        say(f"{name:12s} " + "  ".join(
            f"{wp}: t={v['threshold']:.4f} eff_b={v['b']['eff']:.3f} c={v['c']['eff']:.3f} l={v['udsg']['eff']:.4f}"
            for wp, v in perf["discriminants"][name].items()))
    # rounded WPs of the chosen discriminant (bvsall), re-evaluated everywhere
    for wp in TARGETS:
        t = perf["discriminants"]["bvsall"][wp]["threshold"]
        wps[wp] = float(np.round(t, 3))
    say(f"bvsall working points (rounded): {wps}")

    perf["per_sample"] = {}
    selections = {
        "ak4_all": lambda t: np.ones(len(t["pt"]), bool),
        "cleaned_c2 (dR(sel2) > 0.8), resolved/unresolved/1lep/2lep events": lambda t: (t["dr_sel2"] > 0.8) & np.isin(t["category"], [1, 2, 3, 4]),
        "cleaned_c3 (dR(sel3) > 0.8), boosted3 events": lambda t: (t["dr_sel3"] > 0.8) & (t["category"] == 0),
        "loose_c2 (dR(sel2) > 0.4)": lambda t: (t["dr_sel2"] > 0.4) & np.isin(t["category"], [1, 2, 3, 4]),
        "overlap_c2 (0.4 < dR(sel2) <= 0.8)": lambda t: (t["dr_sel2"] > 0.4) & (t["dr_sel2"] <= 0.8) & np.isin(t["category"], [1, 2, 3, 4]),
    }
    for s, t in list(tables.items()) + [("reference", ref)]:
        d = discriminants(t)["bvsall"]
        flav = np.where((t["hadronFlavour"] == 0) & (t["genJetIdx"] < 0), -1, t["hadronFlavour"])
        perf["per_sample"][s] = {}
        for sel_name, fn in selections.items():
            m = fn(t)
            perf["per_sample"][s][sel_name] = {wp: rates(d[m], flav[m], thr) for wp, thr in wps.items()}
            perf["per_sample"][s][sel_name]["n_jets"] = int(m.sum())
        r = perf["per_sample"][s]["ak4_all"]
        say(f"  {s:22s} " + "  ".join(
            f"{wp}: b={r[wp]['b']['eff']:.3f} c={r[wp]['c']['eff']:.3f} l={r[wp]['udsg']['eff']:.4f}" for wp in wps))
        rc = perf["per_sample"][s]["cleaned_c2 (dR(sel2) > 0.8), resolved/unresolved/1lep/2lep events"]
        say(f"  {'':22s} cleaned c2: " + "  ".join(
            f"{wp}: b={rc[wp]['b']['eff']:.3f} c={rc[wp]['c']['eff']:.3f} l={rc[wp]['udsg']['eff']:.4f}" for wp in wps)
            + f" ({rc['n_jets']} jets)")
    # pT dependence in the reference
    pt_edges = [30, 50, 70, 100, 150, 200, 300, 500, 1000]
    perf["pt_bins"] = {"edges": pt_edges}
    d = discs["bvsall"]
    for wp, thr in wps.items():
        perf["pt_bins"][wp] = {}
        for lo, hi in zip(pt_edges[:-1], pt_edges[1:]):
            m = (ref["pt"] >= lo) & (ref["pt"] < hi)
            perf["pt_bins"][wp][f"{lo}-{hi}"] = rates(d[m], flav_ref[m], thr)
    perf["working_points"] = wps
    perf["pileup_light_mistag"] = {wp: float(np.mean(d[light_pu] > thr)) for wp, thr in wps.items()}

    ak8 = load_tables(args.input_dir, "ak8")
    perf["ak8"] = ak8_study(ak8, tables, wps, say)
    perf["event_vetoes"] = ak8_event_study(ak8, tables, wps, say)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "working_points.json").write_text(json.dumps(
        {"discriminant": "(probb + probbb + probleptonicB) / (probb + probbb + probleptonicB + probc + probg + probuds)",
         "light_mistag_targets": TARGETS, "reference_samples": refs, "working_points": wps}, indent=1))
    (args.output_dir / "performance.json").write_text(json.dumps(perf, indent=1, default=float))
    (args.output_dir / "derive.log").write_text("\n".join(log) + "\n")
    if args.plots:
        plots(tables, refs, wps, perf, args.output_dir)


def ak8_bvsall(t):
    """GlobalParT b-like fraction of the AK8 jet: (Xbb + Xbc + Xbs) / sum of all classes."""
    b = t["Xbb"] + t["Xbc"] + t["Xbs"]
    total = sum(t[p] for p in GLOPART)
    return b / np.where(total > 0, total, 1.0)


def ak8_study(ak8, ak4, wps, say):
    """Where are the b quarks of the analysis events, and does the AK8 tagger see them?"""
    out = {}
    say("AK8 study (selected AK8 jets of categorised events):")
    for s, t in ak8.items():
        jets = ak4[s]
        sel_cat = t["category"] >= 0
        is_b3 = t["category"] == 0
        sel = sel_cat & np.where(is_b3, True, t["in_sel2"])  # the AK8 jets the category uses
        has_b = t["nBHadrons"] > 0
        xb = ak8_bvsall(t)
        r = {"n_selected_ak8": int(sel.sum()), "frac_with_b_hadron": float(has_b[sel].mean()) if sel.any() else float("nan")}
        # event level: b inside a selected AK8 jet vs b-flavoured cleaned AK4 jet
        ev_ak8_b = np.unique(t["key"][sel & has_b])
        ev_all = np.unique(t["key"][sel])
        cat_j = jets["category"]
        cleaned = np.where(cat_j == 0, jets["dr_sel3"], jets["dr_sel2"]) > 0.8
        loose = np.where(cat_j == 0, jets["dr_sel3"], jets["dr_sel2"]) > 0.4
        d = discriminants(jets)["bvsall"]
        ev_ak4_b = np.unique(jets["key"][(cat_j >= 0) & cleaned & (jets["hadronFlavour"] == 5)])
        ev_ak4_tag = np.unique(jets["key"][(cat_j >= 0) & loose & (d > wps["medium"])])
        r["events"] = len(ev_all)
        r["frac_events_b_in_ak8"] = float(np.isin(ev_all, ev_ak8_b).mean()) if len(ev_all) else float("nan")
        r["frac_events_b_in_cleaned_ak4"] = float(np.isin(ev_all, ev_ak4_b).mean()) if len(ev_all) else float("nan")
        r["frac_events_b_in_ak8_only"] = float((np.isin(ev_all, ev_ak8_b) & ~np.isin(ev_all, ev_ak4_b)).mean()) if len(ev_all) else float("nan")
        r["frac_events_loose_ak4_medium_tag"] = float(np.isin(ev_all, ev_ak4_tag).mean()) if len(ev_all) else float("nan")
        if sel.any() and has_b[sel].any() and (~has_b[sel]).any():
            from_b, from_nob = xb[sel & has_b], xb[sel & ~has_b]
            r["ak8_bvsall_eff_at"] = {f"{c}": [float(np.mean(from_b > c)), float(np.mean(from_nob > c))]
                                      for c in (0.1, 0.2, 0.3, 0.5)}
            r["ak8_bvsall_auc_b_vs_nob"] = auc(from_b, from_nob)
        out[s] = r
        say(f"  {s:22s} AK8 with b hadron {r['frac_with_b_hadron']:.3f}; events: b in AK8 "
            f"{r['frac_events_b_in_ak8']:.3f}, b-flav cleaned AK4 {r['frac_events_b_in_cleaned_ak4']:.3f}, "
            f"b in AK8 only {r['frac_events_b_in_ak8_only']:.3f}, loose AK4 medium tag {r['frac_events_loose_ak4_medium_tag']:.3f}"
            + (f"; AK8 b-like AUC (b vs no b) {r['ak8_bvsall_auc_b_vs_nob']:.3f}" if "ak8_bvsall_auc_b_vs_nob" in r else ""))
    return out


def event_table(ak8, ak4, wps):
    """Per categorised event, after the category thresholds bar the lepton counts (implied by the
    categories): the AK4 b-tag summaries and the AK8 b-like maxima of the selected AK8 jets."""
    cat = ak8["category"]
    sel = (cat >= 0) & np.where(cat == 0, True, ak8["in_sel2"])
    a = {k: v[sel] for k, v in ak8.items()}
    rank = np.zeros(len(a["pt"]), int)  # pT rank among the selected jets of the event (tables are pT-ordered)
    _, first = np.unique(a["key"], return_index=True)
    starts = np.zeros(len(a["pt"]), bool)
    starts[first] = True
    idx = np.arange(len(rank))
    rank = idx - np.maximum.accumulate(np.where(starts, idx, 0))
    mlo = np.where(rank == 0, 50.0, 40.0)
    ok_jet = (a["msoftdrop"] > mlo) & (a["msoftdrop"] < 150) & (np.abs(a["eta"]) < 2.4)
    total = sum(a[p] for p in GLOPART)
    total = np.where(total > 0, total, 1.0)
    xb = (a["Xbb"] + a["Xbc"] + a["Xbs"]) / total
    xbb = a["Xbb"] / total
    xbq = (a["Xbc"] + a["Xbs"]) / total
    events, inv = np.unique(a["key"], return_inverse=True)
    n = len(events)
    ok = np.ones(n, bool)
    np.logical_and.at(ok, inv, ok_jet)
    out = {"event": events, "ok": ok}
    for name, v in (("ak8_xb_max", xb), ("ak8_xbb_max", xbb), ("ak8_xbq_max", xbq),
                    ("ak8_has_b", (a["nBHadrons"] > 0).astype(float))):
        m = np.full(n, -1.0)
        np.maximum.at(m, inv, v)
        out[name] = m
    w = np.zeros(n)
    w[inv] = a["genWeight"]
    out["weight"] = np.sign(w)
    c = np.full(n, -1)
    c[inv] = a["category"]
    out["category"] = c
    # AK4: max b-vs-all over the loose (dR > 0.4) jets (the baseline threshold < 0.5) and
    # medium-tag counts among the cleaned (dR > 0.8) jets
    j_cat = ak4["category"]
    dr = np.where(j_cat == 0, ak4["dr_sel3"], ak4["dr_sel2"])
    d = discriminants(ak4)["bvsall"]
    pos = np.searchsorted(events, ak4["key"])
    in_ev = (j_cat >= 0) & (pos < n)
    in_ev[in_ev] &= events[pos[in_ev]] == ak4["key"][in_ev]
    for name, mask in (("ak4_loose_max", in_ev & (dr > 0.4)), ("ak4_cleaned_max", in_ev & (dr > 0.8))):
        m = np.full(n, -99.0)
        np.maximum.at(m, pos[mask], d[mask])
        out[name] = m
    out["baseline"] = ok & (out["ak4_loose_max"] < 0.5)
    return out


def ak8_event_study(ak8, ak4, wps, say, signal=("www", "wwz"), top=("ttbar_semilep", "ttbar_had", "ttbar_2l2nu")):
    """Top rejection of AK4 and AK8 b vetoes at equal signal efficiency, after the baseline
    selection (category thresholds incl. bvsall_max(dR > 0.4) < 0.5), per category."""
    ev = {s: event_table(ak8[s], ak4[s], wps) for s in ak8}
    out = {}
    say("Event-level vetoes after the baseline selection (signal www+wwz, top = ttbar, genWeight signs):")
    for ci, cname in enumerate(("boosted3", "boosted2_resolved", "boosted2_unresolved", "boosted2_leptonic_1lep",
                                "boosted2_leptonic_2lep")):
        def pick(samples):
            parts = [{k: v[(e["category"] == ci) & e["baseline"]] for k, v in e.items()}
                     for s, e in ev.items() if s in samples]
            return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

        sig, bkg = pick(signal), pick(top)
        if len(sig["weight"]) < 50 or len(bkg["weight"]) < 50:
            continue
        eff = lambda t, m: float(np.sum(t["weight"][m]) / np.sum(t["weight"]))  # noqa: E731
        # the baseline threshold itself, relative to the selection without it
        pre = {}
        for name, samples in (("signal", signal), ("top", top)):
            parts = [e for s, e in ev.items() if s in samples]
            w = np.concatenate([np.where((e["category"] == ci) & e["ok"], e["weight"], 0.0) for e in parts])
            b = np.concatenate([e["ak4_loose_max"] for e in parts])
            pre[name] = float(w[b < 0.5].sum() / w.sum())
        r = {"n_signal_events": int(len(sig["weight"])), "n_top_events": int(len(bkg["weight"])),
             "top_frac_b_in_ak8": eff(bkg, bkg["ak8_has_b"] > 0), "baseline_threshold_eff": pre}
        rows = {}
        for wp in ("loose", "medium"):
            rows[f"AK4 loose-jet veto max < {wp} ({wps[wp]:.3f})"] = (
                eff(sig, sig["ak4_loose_max"] < wps[wp]), eff(bkg, bkg["ak4_loose_max"] < wps[wp]))
            rows[f"AK4 cleaned-jet veto max < {wp} ({wps[wp]:.3f})"] = (
                eff(sig, sig["ak4_cleaned_max"] < wps[wp]), eff(bkg, bkg["ak4_cleaned_max"] < wps[wp]))
        # AK8 vetoes at the signal efficiency of the AK4 loose-WP veto, and at 90%
        for target in (rows[f"AK4 loose-jet veto max < loose ({wps['loose']:.3f})"][0], 0.9):
            for name in ("ak8_xb_max", "ak8_xbb_max", "ak8_xbq_max"):
                cut = weighted_quantile(sig[name], sig["weight"], target)
                rows[f"AK8 {name} < {cut:.3f} (signal eff {target:.2f})"] = (
                    eff(sig, sig[name] < cut), eff(bkg, bkg[name] < cut))
        r["vetoes"] = {k: {"signal_eff": v[0], "top_eff": v[1]} for k, v in rows.items()}
        r["auc_top_vs_signal"] = {name: auc(bkg[name], sig[name]) for name in
                                  ("ak4_loose_max", "ak4_cleaned_max", "ak8_xb_max", "ak8_xbb_max", "ak8_xbq_max")}
        out[cname] = r
        say(f"  {cname}: baseline bvsall_max(dR>0.4) < 0.5 keeps signal {pre['signal']:.3f}, top {pre['top']:.3f}")
        say(f"  {cname}: {r['n_signal_events']} signal / {r['n_top_events']} top events; top with b in a selected "
            f"AK8 jet {r['top_frac_b_in_ak8']:.2f}; AUC top vs signal "
            + ", ".join(f"{k} {v:.3f}" for k, v in r["auc_top_vs_signal"].items()))
        for k, v in rows.items():
            say(f"    {k:55s} signal {v[0]:.3f}  top {v[1]:.3f}")
    return out


def weighted_quantile(values, weights, q):
    order = np.argsort(values)
    cw = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cw, q * cw[-1])])


def auc(sig, bkg):
    """P(sig > bkg) by ranks."""
    from scipy.stats import rankdata

    ranks = rankdata(np.concatenate([sig, bkg]))
    return float((ranks[: len(sig)].sum() - len(sig) * (len(sig) + 1) / 2) / (len(sig) * len(bkg)))


def plots(tables, refs, wps, perf, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplhep as hep

    plt.style.use(hep.style.CMS)
    ref = merge(tables, refs)
    flav = np.where((ref["hadronFlavour"] == 0) & (ref["genJetIdx"] < 0), -1, ref["hadronFlavour"])

    # ROC: b efficiency vs mistag, per discriminant
    fig, ax = plt.subplots()
    for (name, d), color in zip(discriminants(ref).items(), ("C0", "C1", "C2", "C3")):
        r = roc(d, flav)
        ax.plot(r["udsg"][0], r["udsg"][1], color=color, label=f"{name} (udsg)")
        ax.plot(r["c"][0], r["c"][1], color=color, ls="--", label=f"{name} (c)")
    for wp, target in TARGETS.items():
        ax.axhline(target, color="grey", lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_xlim(0, 1)
    ax.set_ylim(1e-4, 1)
    ax.set_xlabel("b-jet efficiency")
    ax.set_ylabel("misidentification rate")
    ax.legend(fontsize=13, loc="upper left")
    hep.cms.label("Preliminary", data=False, ax=ax, rlabel=f"{', '.join(refs)}", fontsize=14)
    fig.savefig(out_dir / "roc.png", dpi=110, bbox_inches="tight")
    fig.savefig(out_dir / "roc.pdf", bbox_inches="tight")
    plt.close(fig)

    # discriminant distributions per flavour
    fig, ax = plt.subplots()
    d = discriminants(ref)["bvsall"]
    bins = np.linspace(0, 1, 51)
    for code, label in ((5, "b"), (4, "c"), (0, "udsg"), (-1, "pileup")):
        if (flav == code).any():
            ax.hist(d[flav == code], bins=bins, histtype="step", density=True, label=label, lw=2)
    for wp, thr in wps.items():
        ax.axvline(thr, color="k", ls=":", lw=1)
        ax.text(thr, 0.03, f" {wp[0].upper()}", transform=ax.get_xaxis_transform())
    ax.set_yscale("log")
    ax.set_xlabel("UParT b-vs-all")
    ax.set_ylabel("jets (normalised)")
    ax.legend()
    hep.cms.label("Preliminary", data=False, ax=ax, rlabel=f"{', '.join(refs)}", fontsize=14)
    fig.savefig(out_dir / "bvsall_by_flavour.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    # efficiencies vs pT
    edges = perf["pt_bins"]["edges"]
    centres = 0.5 * (np.array(edges[:-1]) + np.array(edges[1:]))
    fig, axes = plt.subplots(1, 3, figsize=(24, 7))
    for ax, flavour in zip(axes, ("b", "c", "udsg")):
        for wp in wps:
            v = [perf["pt_bins"][wp][k][flavour] for k in perf["pt_bins"][wp]]
            ax.errorbar(centres, [x["eff"] for x in v], yerr=[x["err"] for x in v],
                        xerr=0.5 * np.diff(edges), fmt="o", label=f"{wp} ({wps[wp]:.3g})")
        ax.set_xscale("log")
        if flavour != "b":
            ax.set_yscale("log")
        ax.set_xlabel("AK4 jet $p_T$ [GeV]")
        ax.set_ylabel(f"{flavour} tagging rate")
        ax.legend(fontsize=14)
    fig.savefig(out_dir / "eff_vs_pt.png", dpi=90, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="step", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--samples", nargs="+", required=True, help="sample[:n_files]")
    e.add_argument("--output-dir", type=Path, required=True)
    e.add_argument("--redirector", default="auto")
    e.add_argument("--workers", type=int, default=8)
    d = sub.add_parser("derive")
    d.add_argument("--input-dir", type=Path, required=True)
    d.add_argument("--output-dir", type=Path, required=True)
    d.add_argument("--reference", nargs="+", default=["ttbar_semilep"], help="sample name prefixes")
    d.add_argument("--plots", action="store_true")
    args = p.parse_args()
    extract(args) if args.step == "extract" else derive(args)


if __name__ == "__main__":
    main()
