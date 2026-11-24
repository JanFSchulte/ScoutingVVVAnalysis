#!/usr/bin/env python
"""Lepton-jet overlap: how the categories depend on the lepton subtraction and the overlap priority (MC).

Every variant uses the same event treatment (jet ID, JER, jet veto map, per-category triggers); only the
handling of identified leptons (objects.identified_leptons) inside jets differs:

- nosub_jet:   no lepton subtraction; jet priority (leptons within clean_dr of the V-candidate AK8 jets are
               not analysis leptons) -- the treatment before the lepton subtraction
- sub_jet:     lepton subtraction; jet priority with the subtracted AK8 axes -- the default of the jet treatment
- sub_jet_st:  lepton subtraction; jet priority with the stored (unsubtracted) AK8 axes
- sub_lep:     lepton subtraction; lepton priority (every identified lepton counts; the AK8 jets keep
               their subtracted remainders)
- nosub_lep:   no lepton subtraction; lepton priority
- sub_mix90:   lepton subtraction; mixed priority: tight leptons (WP90 of scripts/lepton_id_tune.py) with
               pT > 20 GeV always count, the other identified leptons keep the jet priority
- sub_mix90_pt30: as sub_mix90 with tight leptons above 30 GeV
- sub_mix80:   as sub_mix90 with the WP80 tight IDs
- sub_mix90_e: as sub_mix90 with the priority for tight electrons only (muons keep the jet priority)
- sub_veto90e: jet priority, but only WP90 tight electrons count (looser electrons are neither analysis
               leptons nor vetoes); muons as in sub_jet
- ab_veto:     every identified lepton subtracted before JEC/JER and added back after (JERC FAQ); jet priority
- ab_tightE:   as ab_veto, subtracting WP90 tight electrons and every identified muon
- ab_tight:    as ab_veto, subtracting WP90 tight electrons and muons
- ab_tight_gf: as ab_tight, with the hybrid JER comparing each subtracted jet to its generator jet minus the
               generator leptons of the subtracted ones (JetCorrectionConfig.jer_subtract_gen_leptons)
For the add-back modes, the subtracted AK4 jets and how many of them the hybrid JER matches to a generator
jet, against the same jets without the subtraction.

Per event and variant: the category (or none). Truth: generator prompt leptons (|pdgId| 11/13, last copy,
isPrompt or isDirectPromptTauDecayProduct, pT > 10 GeV, |eta| < 2.5). For sub_jet, the identified leptons
removed by the jet-priority cleaning ("lost": subtracted from a jet, not an analysis lepton), whether they
match a generator prompt lepton (dR < 0.1), and their pT over the stored pT of the AK8 they lie in.

  python scripts/lepton_overlap_study.py --out DIR --tight-ids tight_ids.json [--files-per-sample N] [--workers N]
Writes DIR/events.parquet (per-event table) and DIR/report.md.
"""

import argparse
import json
import sys
from pathlib import Path

import awkward as ak
import numpy as np
from coffea import processor

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from vvv.config import DEFAULT  # noqa: E402
from vvv.objects import (CATEGORIES, _lepton_charge, build_objects, categories, electron_veto_id,  # noqa: E402
                         kinematic_mask, leptons, min_delta_r, muon_veto_id, sort_by_pt)
from vvv.selection import (EventSelection, category_index, category_triggers, corrected_collections,  # noqa: E402
                           input_collections, preselection)
from vvv.weights import SampleWeights, TOP_PT_SAMPLES  # noqa: E402

VARIANTS = ("nosub_jet", "sub_jet", "sub_jet_st", "sub_lep", "nosub_lep", "sub_mix90", "sub_mix90_pt30", "sub_mix80",
            "sub_mix90_e", "sub_veto90e", "ab_veto", "ab_tightE", "ab_tight",
            "ab_tight_gf")
# name: (tight WP, minimum pT, flavours with the priority: "e", "mu" or "both")
MIXED = {"sub_mix90": ("0.90", 20.0, "both"), "sub_mix90_pt30": ("0.90", 30.0, "both"), "sub_mix80": ("0.80", 20.0, "both"),
         "sub_mix90_e": ("0.90", 20.0, "e")}
BARREL = 1.479
# the variables of scripts/lepton_id_tune.py on awkward records (every cut: value <= cut)
ELE_VARS = {
    "sigmaIetaIeta": lambda e: e.sigmaIetaIeta, "abs_dEtaIn": lambda e: abs(e.dEtaIn),
    "abs_dPhiIn": lambda e: abs(e.dPhiIn), "hOverE": lambda e: e.hOverE, "abs_ooEMOop": lambda e: abs(e.ooEMOop),
    "missingHits": lambda e: e.missingHits, "trackIso_rel": lambda e: e.trackIso / e.pt,
    "ecalIso_rel": lambda e: e.ecalIso / e.pt, "hcalIso_rel": lambda e: e.hcalIso / e.pt,
    "abs_d0": lambda e: abs(e.bestTrack_d0), "abs_dz": lambda e: abs(e.bestTrack_dz),
    "trk_chi2ndf": lambda e: e.bestTrack_chi2overndf,
}
MU_VARS = {
    "trackIso_rel": lambda m: m.trackIso / m.pt, "ecalIso_rel": lambda m: m.ecalIso / m.pt,
    "hcalIso_rel": lambda m: m.hcalIso / m.pt, "abs_dxy": lambda m: abs(m.trk_dxy),
    "sip_dxy": lambda m: abs(m.trk_dxy / m.trk_dxyError), "abs_dz": lambda m: abs(m.trk_dz),
    "normchi2": lambda m: m.normchi2, "neg_nValidPixelHits": lambda m: -m.nValidPixelHits,
    "neg_nTrackerLayers": lambda m: -m.nTrackerLayersWithMeasurement,
    "neg_nMatchedStations": lambda m: -m.nRecoMuonMatchedStations,
}
GROUPS = {
    "VVV": ["www", "wwz", "wzz", "zzz"],
    "ttbar": ["ttbar_semilep", "ttbar_2l2nu", "ttbar_had"],
    "W+jets": ["wlnu_h400to800_m0to120", "wlnu_h800to1500_m0to120", "wjets_h800to1500"],
    "Z+jets": ["dy_h400to800_m50to120", "zjets_h800to1500"],
    "QCD": ["qcd_ht1000to1200", "qcd_ht1500to2000"],
}
LUMI = 255.8
PROMPT_BITS = (0, 5)  # isPrompt, isDirectPromptTauDecayProduct
LAST_COPY_BIT = 13


def gen_prompt_leptons(genpart):
    flags = genpart.statusFlags
    prompt = (((flags >> PROMPT_BITS[0]) & 1) == 1) | (((flags >> PROMPT_BITS[1]) & 1) == 1)
    last = ((flags >> LAST_COPY_BIT) & 1) == 1
    pdg = abs(genpart.pdgId)
    return genpart[((pdg == 11) | (pdg == 13)) & prompt & last]


def _passes(objs, variables, cuts):
    keep = ak.ones_like(objs.pt, dtype=bool)
    for name, cut in cuts.items():
        v = variables[name](objs)
        keep = keep & ~((abs(v) < np.inf) & (v > cut))
    return keep


def tight_flags(electrons, muons, tight_ids, wp):
    barrel = abs(electrons.eta) < BARREL
    ele = ak.where(barrel, _passes(electrons, ELE_VARS, tight_ids["electron"]["barrel"]["working_points"][wp]),
                   _passes(electrons, ELE_VARS, tight_ids["electron"]["endcap"]["working_points"][wp]))
    return ele, _passes(muons, MU_VARS, tight_ids["muon"]["all"]["working_points"][wp])


def tagged_leptons(electrons, muons, cfg, tight_ids):
    """objects.identified_leptons (same leptons, same order) with the fields tight<WP> of the tight IDs."""
    ele = electrons[kinematic_mask(electrons, cfg.ele_min_pt, cfg.ele_max_abs_eta)]
    mu = muons[kinematic_mask(muons, cfg.mu_min_pt, cfg.mu_max_abs_eta)]
    ele = ele[electron_veto_id(ele, cfg)]
    mu = mu[muon_veto_id(mu, cfg)]
    wps = sorted({wp for wp, _, _ in MIXED.values()})
    flags = {wp: tight_flags(ele, mu, tight_ids, wp) for wp in wps}

    def record(objs, is_electron, which):
        fields = {"pt": objs.pt, "eta": objs.eta, "phi": objs.phi, "mass": ak.zeros_like(objs.pt),
                  "charge": _lepton_charge(objs.charge, is_electron, cfg),
                  "is_electron": ak.full_like(objs.pt, is_electron, dtype=bool),
                  "ecalIso": objs.ecalIso, "hcalIso": objs.hcalIso}
        fields.update({f"tight{wp}": flags[wp][which] for wp in wps})
        return ak.zip(fields, with_name="PtEtaPhiMCandidate", behavior=objs.behavior)

    return sort_by_pt(ak.concatenate([record(ele, True, 0), record(mu, False, 1)], axis=1))


def with_axes(jets, eta, phi):
    return ak.with_field(ak.with_field(jets, eta, "eta"), phi, "phi")


def subtracted_from_ak8(ident, ak8, radius):
    """Per identified lepton: lies within radius of a stored AK8 jet that may take it (electrons any jet,
    muons a jet with a muon candidate), i.e. is subtracted from an AK8 jet; and its pT over that (closest)
    jet's stored pT."""
    pairs = ak.cartesian([ident, ak8], axis=1, nested=True)
    dr = pairs["0"].delta_r(pairs["1"])
    ok = (dr < radius) & (pairs["0"].is_electron | (pairs["1"].nMuons > 0))
    dr = ak.where(ok, dr, np.inf)
    best = ak.argmin(dr, axis=2, keepdims=True)
    taken = ak.fill_none(ak.firsts(dr[best], axis=2), np.inf) < radius
    frac = ak.fill_none(ak.firsts((pairs["0"].pt / pairs["1"].pt)[best], axis=2), np.nan)
    return taken, frac


class OverlapProcessor(processor.ProcessorABC):
    def __init__(self, samples, metadata, file_scale, tight_ids):
        self.samples, self.metadata, self.file_scale, self.tight_ids = samples, metadata, file_scale, tight_ids
        self._sel = None

    def process(self, events):
        cfg = DEFAULT
        if self._sel is None:
            self._sel = EventSelection(cfg)
        sel = self._sel
        dataset = events.metadata["dataset"]
        sample = self.samples[dataset]
        events = events[ak.to_numpy(preselection(events, cfg))]
        if len(events) == 0:
            return {}
        top_pt = "sqrt_product" if dataset in TOP_PT_SAMPLES else None
        w = SampleWeights(sample, self.metadata[dataset], top_pt=top_pt).nominal(events) * LUMI * self.file_scale[dataset]
        triggered = category_triggers(events, cfg)
        ak4, ak8, electrons, muons = input_collections(events, cfg)
        ident = tagged_leptons(electrons, muons, cfg.objects, self.tight_ids)
        ak8 = ak.with_field(ak.with_field(ak8, ak8.eta, "eta_st"), ak8.phi, "phi_st")
        out = {"dataset": np.full(len(events), dataset, dtype=object), "weight": w}

        gen = gen_prompt_leptons(events.GenPart)
        gen_acc = gen[(gen.pt > 10) & (abs(gen.eta) < 2.5)]
        out["n_gen_lep"] = ak.to_numpy(ak.num(gen_acc))
        out["n_ident"] = ak.to_numpy(ak.num(ident))

        tight = ident["tight0.90"]
        modes = {"nosub": (ident[:, :0], False, None), "sub": (ident, False, None), "ab_veto": (ident, True, None),
                 "ab_tightE": (ident[~ident.is_electron | tight], True, None), "ab_tight": (ident[tight], True, None),
                 "ab_tight_gf": (ident[tight], True, gen)}
        matched_nosub = None
        for sub, (leps, add_back, gen_leps) in modes.items():
            state = sel.corrector.prepare(ak4, ak8, events.ScoutingMET, events.event, True, leps,
                                          gen_jets=events.GenJet, gen_leptons=gen_leps)
            if sub == "nosub":
                matched_nosub = state.ak4_jer_matched
            k = sel.corrector.apply(state, "nominal", add_back=add_back)
            ak4_c = ak.with_field(ak4, k["ak4_pt"], "pt")
            for f in ("eta", "phi", "mass"):
                ak4_c = ak.with_field(ak4_c, k[f"ak4_{f}"], f)
            ak8_c = ak8
            for f in ("pt", "eta", "phi", "mass", "msoftdrop"):
                ak8_c = ak.with_field(ak8_c, k[f"ak8_{f}"], f)
            if add_back:
                obj = build_objects(ak4_c, ak8_c, ident, cfg.objects)
                kept = ~sel.jet_veto(ak4_c, muons)
                cats = categories(obj, cfg.objects)
                out[f"cat_{sub}"] = category_index({c: ak.to_numpy(m) & kept & triggered[c]
                                                    for c, m in cats.items()}).astype(np.int8)
                out[f"n_lep2_{sub}"] = ak.to_numpy(ak.num(obj["lep_veto_c2"]))
                subj = state.ak4_lepton_p4[:, 3] > 0
                e4 = np.repeat(np.arange(len(events)), state.ak4_counts)
                out[f"nsubjets_{sub}"] = np.bincount(e4, weights=subj, minlength=len(events))
                out[f"nsubmatched_{sub}"] = np.bincount(e4, weights=subj & state.ak4_jer_matched, minlength=len(events))
                out[f"nsubmatched_nosub_{sub}"] = np.bincount(e4, weights=subj & matched_nosub, minlength=len(events))
                continue
            obj = build_objects(ak4_c, ak8_c, ident, cfg.objects)
            kept = ~sel.jet_veto(ak4_c, muons)
            prios = ("jet", "jet_st", "lep", *MIXED, "sub_veto90e") if sub == "sub" else ("jet", "lep")
            for prio in prios:
                o = dict(obj)
                if prio == "jet_st":
                    for key, jets in (("lep_veto", "ak8"), ("lep_veto_c2", "ak8_sel2"), ("lep_veto_c3", "ak8_sel3")):
                        o[key] = leptons(ident, with_axes(obj[jets], obj[jets].eta_st, obj[jets].phi_st), cfg.objects)
                elif prio == "lep":
                    o["lep_veto"] = o["lep_veto_c2"] = o["lep_veto_c3"] = ident
                elif prio == "sub_veto90e":
                    kept_leps = ident[~ident.is_electron | ident["tight0.90"]]
                    for key, jets in (("lep_veto", "ak8"), ("lep_veto_c2", "ak8_sel2"), ("lep_veto_c3", "ak8_sel3")):
                        o[key] = leptons(kept_leps, obj[jets], cfg.objects)
                elif prio in MIXED:
                    wp, min_pt, flavours = MIXED[prio]
                    first = ident[f"tight{wp}"] & (ident.pt > min_pt)
                    if flavours == "e":
                        first = first & ident.is_electron
                    for key, jets in (("lep_veto", "ak8"), ("lep_veto_c2", "ak8_sel2"), ("lep_veto_c3", "ak8_sel3")):
                        rest = leptons(ident[~first], obj[jets], cfg.objects)
                        o[key] = sort_by_pt(ak.concatenate([ident[first], rest], axis=1))
                cats = categories(o, cfg.objects)
                name = prio if (prio in MIXED or prio == "sub_veto90e") else (f"{sub}_{prio}" if prio != "jet_st" else "sub_jet_st")
                out[f"cat_{name}"] = category_index({c: ak.to_numpy(m) & kept & triggered[c]
                                                     for c, m in cats.items()}).astype(np.int8)
                out[f"n_lep2_{name}"] = ak.to_numpy(ak.num(o["lep_veto_c2"]))
            if sub == "sub":
                # identified leptons cleaned away by the jet priority (against the two V candidates)
                lost = min_delta_r(ident, obj["ak8_sel2"]) <= cfg.objects.clean_dr
                taken, frac = subtracted_from_ak8(ident, ak8, cfg.jets.ak8_radius)
                prompt = min_delta_r(ident, gen) < 0.1
                out["n_lost"] = ak.to_numpy(ak.sum(lost, axis=1))
                out["n_lost_subtracted"] = ak.to_numpy(ak.sum(lost & taken, axis=1))
                out["n_lost_prompt"] = ak.to_numpy(ak.sum(lost & prompt, axis=1))
                out["n_ident_prompt"] = ak.to_numpy(ak.sum(prompt, axis=1))
                out["lost_frac_max"] = ak.to_numpy(ak.fill_none(ak.max(ak.where(lost & taken, frac, np.nan), axis=1),
                                                                np.nan)).astype(float)
                out["v_msd2"] = ak.to_numpy(ak.fill_none(ak.pad_none(obj["ak8_sel2"].msoftdrop, 2)[:, 1], np.nan))
        return {dataset: {k: [v] for k, v in out.items()}}

    def postprocess(self, accumulator):
        return accumulator

    def __getstate__(self):
        return {**self.__dict__, "_sel": None}  # correctionlib objects are rebuilt in each worker


def merge(a, b):
    for ds, cols in b.items():
        if ds in a:
            for k, v in cols.items():
                a[ds][k] += v
        else:
            a[ds] = cols
    return a


def run(args):
    from vvv.cli import _drop_excluded, _load_filelist
    from vvv.samples import load_samples
    from vvv.schema import VVVScoutingSchema

    samples = load_samples()
    names = [s for g in GROUPS.values() for s in g]
    metadata = {s: json.loads((REPO / "metadata" / f"{s}.json").read_text()) for s in names}
    fileset, scale = {}, {}
    for s in names:
        files, _ = _drop_excluded(s, _load_filelist(s, "auto"))
        n_all = len(files)
        step = max(n_all // args.files_per_sample, 1)
        use = files[::step][: args.files_per_sample]
        fileset[s] = {"files": {f: "Events" for f in use}}
        scale[s] = n_all / len(use)  # weights for the whole sample (approximately)
    proc = OverlapProcessor(samples, metadata, scale, json.loads(args.tight_ids.read_text()))
    runner = processor.Runner(executor=processor.FuturesExecutor(workers=args.workers, merging=False, compression=None),
                              schema=VVVScoutingSchema, chunksize=args.chunksize, skipbadfiles=True, xrootdtimeout=300)
    # FuturesExecutor merges dict outputs with +, which concatenates the per-chunk lists
    out = runner(fileset, proc, treename="Events")
    import pandas as pd

    frames = []
    for ds, cols in out.items():
        frames.append(pd.DataFrame({k: np.concatenate(v) for k, v in cols.items()}))
    df = pd.concat(frames, ignore_index=True)
    group_of = {s: g for g, ss in GROUPS.items() for s in ss}
    df["group"] = df["dataset"].map(group_of)
    df["dataset"] = df["dataset"].astype(str)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out / "events.parquet")
    (args.out / "files.json").write_text(json.dumps({s: list(v["files"]) for s, v in fileset.items()}, indent=1))
    return df


SHORT = {"boosted3": "b3", "boosted2_resolved": "res", "boosted2_unresolved": "unres",
         "boosted2_leptonic_1lep": "1lep", "boosted2_leptonic_2lep": "2lep"}
COLS = [SHORT[c] for c in CATEGORIES]


def yields(df, var):
    idx = df[f"cat_{var}"].to_numpy()
    w = df["weight"].to_numpy()
    return np.array([w[idx == i].sum() for i in range(len(CATEGORIES))])


def raw_counts(df, var):
    idx = df[f"cat_{var}"].to_numpy()
    return np.array([(idx == i).sum() for i in range(len(CATEGORIES))])


def fmt(x, digits=3):
    return "-" if not np.isfinite(x) else f"{x:.{digits}g}"


def report(df, out):
    lines = ["# Lepton-jet overlap in the categories (MC)", "",
             f"Code: scripts/lepton_overlap_study.py (branch integrate-pr1). {len(df)} preselected events; "
             f"weights x {LUMI} fb^-1, scaled from the files read to the whole sample (approximate).", "",
             "Variants: nosub_jet = no subtraction, jet priority; sub_jet = subtraction, jet priority with the "
             "subtracted AK8 axes (PR default); sub_jet_st = subtraction, jet priority with the stored axes; "
             "sub_lep = subtraction, lepton priority; nosub_lep = no subtraction, lepton priority.", ""]

    lines += ["## 1. Weighted yields per category, relative to nosub_jet", ""]
    for g, sub in df.groupby("group", sort=False):
        ref = yields(sub, "nosub_jet")
        lines += [f"### {g}", "", "| variant | " + " | ".join(COLS) + " |", "|---" * (len(COLS) + 1) + "|",
                  "| nosub_jet (yield, raw events) | " + " | ".join(
                      f"{fmt(y)} ({n})" for y, n in zip(ref, raw_counts(sub, "nosub_jet"))) + " |"]
        for v in VARIANTS[1:]:
            y = yields(sub, v)
            lines.append(f"| {v} | " + " | ".join(fmt(a / b if b else np.nan) for a, b in zip(y, ref)) + " |")
        lines.append("")

    lines += ["## 2. Lost leptons with sub_jet (identified, subtracted from an AK8 jet, cleaned away by the jet "
              "priority)", "",
              "Per category of sub_jet: weighted fraction of events with >= 1 lost lepton; of the lost leptons, the "
              "fraction matched to a generator prompt lepton; median pT(lepton)/pT(stored AK8) of the lost lepton.", "",
              "| group | " + " | ".join(COLS) + " | lost prompt | median pT fraction |",
              "|---" * (len(COLS) + 3) + "|"]
    for g, sub in df.groupby("group", sort=False):
        idx, w = sub["cat_sub_jet"].to_numpy(), sub["weight"].to_numpy()
        has = sub["n_lost_subtracted"].to_numpy() > 0
        fr = [w[(idx == i) & has].sum() / w[idx == i].sum() if w[idx == i].sum() else np.nan
              for i in range(len(CATEGORIES))]
        incat = idx >= 0
        nl, npr = sub["n_lost"].to_numpy(), sub["n_lost_prompt"].to_numpy()
        prompt = (w[incat] * npr[incat]).sum() / (w[incat] * nl[incat]).sum() if (w[incat] * nl[incat]).sum() else np.nan
        frac = sub["lost_frac_max"].to_numpy()[incat & has]
        lines.append(f"| {g} | " + " | ".join(fmt(x, 2) for x in fr) +
                     f" | {fmt(prompt, 2)} | {fmt(np.nanmedian(frac) if frac.size else np.nan, 2)} |")
    lines.append("")

    lines += ["## 3. Truth lepton multiplicity per category (VVV and ttbar)", "",
              "Weighted fraction of the category's events with 0 / 1 / >= 2 generator prompt leptons "
              "(pT > 10 GeV, |eta| < 2.5).", ""]
    for g in ("VVV", "ttbar"):
        sub = df[df.group == g]
        ng = np.minimum(sub["n_gen_lep"].to_numpy(), 2)
        w = sub["weight"].to_numpy()
        lines += [f"### {g}", "", "| variant | " + " | ".join(COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
        for v in VARIANTS:
            idx = sub[f"cat_{v}"].to_numpy()
            cells = []
            for i in range(len(CATEGORIES)):
                m = idx == i
                tot = w[m].sum()
                cells.append("/".join(fmt(w[m & (ng == k)].sum() / tot, 2) if tot else "-" for k in range(3)))
            lines.append(f"| {v} | " + " | ".join(cells) + " |")
        lines.append("")

    lines += ["## 4. Where the events go (VVV and ttbar, weighted fractions of the row)", ""]
    for g in ("VVV", "ttbar"):
        sub = df[df.group == g]
        for a, b in (("nosub_jet", "sub_jet"), ("sub_jet", "sub_lep"), ("sub_jet", "sub_mix90")):
            ia, ib, w = sub[f"cat_{a}"].to_numpy(), sub[f"cat_{b}"].to_numpy(), sub["weight"].to_numpy()
            lines += [f"### {g}: {a} (rows) -> {b} (columns)", "",
                      "| | " + " | ".join(COLS) + " | none |", "|---" * (len(COLS) + 2) + "|"]
            for i in range(len(CATEGORIES)):
                tot = w[ia == i].sum()
                cells = [w[(ia == i) & (ib == j)].sum() / tot if tot else np.nan for j in list(range(len(CATEGORIES))) + [-1]]
                lines.append(f"| {COLS[i]} | " + " | ".join(fmt(c, 2) for c in cells) + " |")
            tot = w[ia == -1].sum()
            cells = [w[(ia == -1) & (ib == j)].sum() / tot for j in range(len(CATEGORIES))]
            lines.append("| none | " + " | ".join(fmt(c, 2) for c in cells) + " | |")
            lines.append("")
    lines += ["## 5. Category-level S/sqrt(B) (crude)", "",
              "VVV against the sum of the other groups, per category before any BDT or SR, and the categories "
              "combined in quadrature. Only a rough guide: the background is a subset of the samples, QCD fake "
              "leptons come from MC, and the BDT changes the picture. Relative to nosub_jet.", "",
              "| variant | " + " | ".join(COLS) + " | leptonic (1lep+2lep) | all |", "|---" * (len(COLS) + 3) + "|"]
    sig, bkg = df[df.group == "VVV"], df[df.group != "VVV"]

    def zs(v):
        s_, b_ = yields(sig, v), yields(bkg, v)
        z = np.where(b_ > 0, s_ / np.sqrt(np.maximum(b_, 1e-9)), 0.0)
        return z, np.hypot(z[3], z[4]), np.sqrt((z ** 2).sum())

    z0 = zs("nosub_jet")
    for v in VARIANTS:
        z = zs(v)
        lines.append(f"| {v} | " + " | ".join(fmt(a / b if b else np.nan) for a, b in zip(z[0], z0[0]))
                     + f" | {fmt(z[1] / z0[1])} | {fmt(z[2] / z0[2])} |")
    lines.append("")
    lines += ["## 6. Hybrid JER of the subtracted AK4 jets (add-back modes)", "",
              "Per group: subtracted AK4 jets per preselected event, and the fraction the hybrid JER matches to a "
              "generator jet, with and without the subtraction of the same jets.", "",
              "| group | mode | subtracted AK4 jets / event | matched (subtracted) | matched (same jets, not subtracted) |",
              "|---|---|---|---|---|"]
    for g, sub in df.groupby("group", sort=False):
        for m in ("ab_veto", "ab_tightE", "ab_tight", "ab_tight_gf"):
            n = sub[f"nsubjets_{m}"].to_numpy()
            if n.sum() == 0:
                continue
            lines.append(f"| {g} | {m} | {fmt(n.mean())} | {fmt(sub[f'nsubmatched_{m}'].sum() / n.sum(), 2)} | "
                         f"{fmt(sub[f'nsubmatched_nosub_{m}'].sum() / n.sum(), 2)} |")
    lines.append("")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tight-ids", type=Path, help="tight_ids.json of scripts/lepton_id_tune.py")
    p.add_argument("--files-per-sample", type=int, default=4)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--chunksize", type=int, default=100_000)
    p.add_argument("--report-only", action="store_true", help="rewrite report.md from events.parquet")
    args = p.parse_args()
    if args.report_only:
        import pandas as pd

        df = pd.read_parquet(args.out / "events.parquet")
    else:
        df = run(args)
    print(report(df, args.out))


if __name__ == "__main__":
    main()
