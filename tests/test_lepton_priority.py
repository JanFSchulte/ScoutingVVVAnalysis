"""Tight lepton IDs and the mixed lepton priority (objects.leptons)."""

from dataclasses import replace

import awkward as ak
import numpy as np
import pytest
from coffea.nanoevents.methods import candidate

from vvv.config import DEFAULT
from vvv.objects import electron_tight_id, leptons, muon_tight_id

CFG = DEFAULT.objects


def _cands(rows, **extra):
    """rows: per event, (pt, eta, phi, tight) tuples."""
    fields = {"pt": [[r[0] for r in ev] for ev in rows], "eta": [[r[1] for r in ev] for ev in rows],
              "phi": [[r[2] for r in ev] for ev in rows], "mass": [[0.0 for _ in ev] for ev in rows],
              "charge": [[1 for _ in ev] for ev in rows]}
    if rows and rows[0] and len(rows[0][0]) > 3:
        fields["tight"] = [[r[3] for r in ev] for ev in rows]
    return ak.zip(fields, with_name="PtEtaPhiMCandidate", behavior=candidate.behavior)


def test_mixed_priority():
    jets = _cands([[(400.0, 0.0, 0.0)]])
    # inside the jet: a tight lepton above tight_min_pt, a tight one below it, a loose one; one loose outside
    leps = _cands([[(60.0, 0.3, 0.0, True), (40.0, 2.0, 2.0, False), (15.0, 0.2, 0.1, True), (30.0, -0.3, 0.0, False)]])
    jet_prio = leptons(leps, jets, CFG)
    assert ak.to_list(jet_prio.pt) == [[40.0]]
    mixed = leptons(leps, jets, replace(CFG, lepton_priority="mixed"))
    assert ak.to_list(mixed.pt) == [[60.0, 40.0]]  # pT-sorted
    assert ak.to_list(leptons(leps, jets, replace(CFG, lepton_priority="mixed", tight_min_pt=10.0)).pt) == [[60.0, 40.0, 15.0]]
    with pytest.raises(ValueError, match="lepton_priority"):
        leptons(leps, jets, replace(CFG, lepton_priority="lepton"))


def test_tight_ids():
    def ele(**kw):
        base = dict(pt=50.0, eta=0.5, dEtaIn=0.001, dPhiIn=0.005, ooEMOop=0.005, hOverE=0.01, missingHits=0,
                    sigmaIetaIeta=0.009, trackIso=0.5)
        base.update(kw)
        return ak.zip({k: [[v]] for k, v in base.items()})

    assert ak.to_list(electron_tight_id(ele(), CFG)) == [[True]]
    assert ak.to_list(electron_tight_id(ele(trackIso=5.0), CFG)) == [[False]]  # 0.1 > 0.054 (barrel)
    assert ak.to_list(electron_tight_id(ele(eta=2.0, sigmaIetaIeta=0.02), CFG)) == [[True]]  # endcap cut 0.028
    assert ak.to_list(electron_tight_id(ele(eta=0.5, sigmaIetaIeta=0.02), CFG)) == [[False]]
    mu = ak.zip({"pt": [[50.0, 50.0]], "trackIso": [[0.1, 1.0]], "ecalIso": [[1.0, 1.0]], "trk_dxy": [[0.001, 0.001]]})
    assert ak.to_list(muon_tight_id(mu, CFG)) == [[True, False]]
    # a non-finite value passes, as in the tuning
    assert ak.to_list(muon_tight_id(ak.zip({"pt": [[50.0]], "trackIso": [[0.1]], "ecalIso": [[np.nan]],
                                            "trk_dxy": [[0.0]]}), CFG)) == [[True]]
