#!/usr/bin/env python
"""Per-lepton table of the veto-ID electrons and muons (objects.identified_leptons) in preselected MC events,
for deriving a tight ID (scripts/lepton_id_tune.py).

Per lepton: the stored ID/isolation variables, generator truth (prompt: within dR < 0.1 of a last-copy
generator electron (muon) that is isPrompt or isDirectPromptTauDecayProduct, or so matched through genPartIdx;
the genPartIdx match alone mislabels ~17% of Z->ee electrons), deltaR to the
nearest AK8 jet above ak8_min_pt (stored axes), the event weight (x 255.8 fb^-1, scaled to the whole sample)
and the event number (train/test split).

  python scripts/lepton_id_dump.py --out DIR [--files-per-sample N] [--workers N]
Writes DIR/electrons.parquet and DIR/muons.parquet.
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
sys.path.insert(0, str(REPO / "scripts"))

from lepton_overlap_study import GROUPS, LUMI  # noqa: E402
from vvv.config import DEFAULT  # noqa: E402
from vvv.objects import electron_veto_id, kinematic_mask, min_delta_r, muon_veto_id  # noqa: E402
from vvv.selection import input_collections, preselection  # noqa: E402
from vvv.weights import TOP_PT_SAMPLES, SampleWeights  # noqa: E402

ELE_VARS = ["pt", "eta", "phi", "sigmaIetaIeta", "dEtaIn", "dPhiIn", "hOverE", "ooEMOop", "missingHits", "trackIso",
            "ecalIso", "hcalIso", "r9", "sMin", "sMaj", "trackfbrem", "bestTrack_chi2overndf", "bestTrack_d0",
            "bestTrack_dz", "nClusters", "nCrystals"]
MU_VARS = ["pt", "eta", "phi", "trackIso", "ecalIso", "hcalIso", "normchi2", "trk_dxy", "trk_dz", "trk_dxyError",
           "trk_dzError", "nValidPixelHits", "nTrackerLayersWithMeasurement", "nPixelLayersWithMeasurement",
           "nRecoMuonMatchedStations", "nValidStandAloneMuonHits", "nValidStripHits", "type"]
PROMPT_BITS = (0, 5)


def _prompt(objs, genpart, pdg):
    idx = objs.genPartIdx
    valid = (idx >= 0) & (idx < ak.num(genpart))
    safe = ak.where(valid, idx, 0)
    g = genpart[safe]
    flags = g.statusFlags
    prompt = (((flags >> PROMPT_BITS[0]) & 1) == 1) | (((flags >> PROMPT_BITS[1]) & 1) == 1)
    return ak.fill_none(valid & (abs(g.pdgId) == pdg) & prompt, False)


class DumpProcessor(processor.ProcessorABC):
    def __init__(self, samples, metadata, file_scale):
        self.samples, self.metadata, self.file_scale = samples, metadata, file_scale

    def process(self, events):
        cfg = DEFAULT
        dataset = events.metadata["dataset"]
        events = events[ak.to_numpy(preselection(events, cfg))]
        if len(events) == 0:
            return {}
        top_pt = "sqrt_product" if dataset in TOP_PT_SAMPLES else None
        w = SampleWeights(self.samples[dataset], self.metadata[dataset], top_pt=top_pt).nominal(events) \
            * LUMI * self.file_scale[dataset]
        ak4, ak8, electrons, muons = input_collections(events, cfg)
        o = cfg.objects
        ak8 = ak8[(ak8.pt > o.ak8_min_pt) & (abs(ak8.eta) < o.ak8_max_abs_eta)]
        out = {}
        for name, objs, kin, vid, pdg, cols in (
                ("electrons", electrons, (o.ele_min_pt, o.ele_max_abs_eta), electron_veto_id, 11, ELE_VARS),
                ("muons", muons, (o.mu_min_pt, o.mu_max_abs_eta), muon_veto_id, 13, MU_VARS)):
            objs = objs[kinematic_mask(objs, *kin)]
            objs = objs[vid(objs, o)]
            n = ak.to_numpy(ak.num(objs))
            table = {c: ak.to_numpy(ak.flatten(objs[c])).astype(np.float32) for c in cols}
            prompt_idx = ak.to_numpy(ak.flatten(_prompt(objs, events.GenPart, pdg)))
            gen = events.GenPart
            flags = gen.statusFlags
            gen = gen[(abs(gen.pdgId) == pdg) & (((flags >> 13) & 1) == 1)
                      & ((((flags >> PROMPT_BITS[0]) & 1) == 1) | (((flags >> PROMPT_BITS[1]) & 1) == 1))]
            dr_gen = ak.to_numpy(ak.flatten(min_delta_r(objs, gen))).astype(np.float32)
            table["prompt_idx"] = prompt_idx
            table["dr_gen_prompt"] = dr_gen
            table["prompt"] = prompt_idx | (dr_gen < 0.1)
            table["dr_ak8"] = ak.to_numpy(ak.flatten(min_delta_r(objs, ak8))).astype(np.float32)
            table["weight"] = np.repeat(w, n)
            table["event"] = np.repeat(ak.to_numpy(events.event), n)
            table["n_in_event"] = np.repeat(n, n).astype(np.int8)
            table["dataset"] = np.repeat(np.array([dataset], dtype=object), n.sum())
            out[name] = {k: [v] for k, v in table.items()}
        return {dataset: out}

    def postprocess(self, accumulator):
        return accumulator


def main():
    import pandas as pd

    from vvv.cli import _drop_excluded, _load_filelist
    from vvv.samples import load_samples
    from vvv.schema import VVVScoutingSchema

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--files-per-sample", type=int, default=10)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--chunksize", type=int, default=100_000)
    args = p.parse_args()
    names = [s for g in GROUPS.values() for s in g]
    metadata = {s: json.loads((REPO / "metadata" / f"{s}.json").read_text()) for s in names}
    fileset, scale = {}, {}
    for s in names:
        files, _ = _drop_excluded(s, _load_filelist(s, "auto"))
        step = max(len(files) // args.files_per_sample, 1)
        use = files[::step][: args.files_per_sample]
        fileset[s] = {"files": {f: "Events" for f in use}}
        scale[s] = len(files) / len(use)
    runner = processor.Runner(executor=processor.FuturesExecutor(workers=args.workers, compression=None),
                              schema=VVVScoutingSchema, chunksize=args.chunksize, skipbadfiles=True, xrootdtimeout=300)
    out = runner(fileset, DumpProcessor(load_samples(), metadata, scale), treename="Events")
    group_of = {s: g for g, ss in GROUPS.items() for s in ss}
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("electrons", "muons"):
        df = pd.concat([pd.DataFrame({k: np.concatenate(v) for k, v in o[name].items()}) for o in out.values()
                        if name in o], ignore_index=True)
        df["dataset"] = df["dataset"].astype(str)
        df["group"] = df["dataset"].map(group_of)
        df.to_parquet(args.out / f"{name}.parquet")
        print(name, len(df), "prompt fraction", round(df.prompt.mean(), 3))


if __name__ == "__main__":
    main()
