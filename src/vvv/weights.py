"""Event weights and weight-based variations.

Nominal MC weight per unit luminosity (fb^-1), as legacy kfold.py / gen_weight.py:

    w = xsec_fb * genWeight / sum(genEventSumw) * w_PU / <w_PU>

where <w_PU> is the mean pileup weight over all generated events. Theory
members are normalised to their generator-level value (Runs-tree sums), so
they change the selection efficiency only; the inclusive cross-section
uncertainty enters the datacards separately.

Top-pT reweighting (ttbar samples, TOP_PT_SAMPLES): per generator top and antitop (last copies,
statusFlags bit 13) SF(pT) = 0.103 exp(-0.0118 pT) - 0.000134 pT + 0.973 (pT in GeV), combined into
the event weight w_top = sqrt(SF(t) SF(tbar)) ("sqrt_product", the CMS TOP convention) or
SF(t) SF(tbar) ("product"), and normalised by its genWeight-weighted mean over all generated events
(metadata top_pt), so it changes the shape only, not the inclusive cross-section. Events without
exactly one last-copy top and one antitop get w_top = 1. Variations: toppt_up = w_top^2 / <w_top^2>,
toppt_down = no reweighting (both as ratios to the nominal w_top / <w_top>).
"""

import awkward as ak
import numpy as np

from vvv.processors.metadata import PU_EDGES

N_PDF = 101
N_SCALE = 9
N_PS = 4
N_ALPHAS = 2

TOP_PT_SAMPLES = ("ttbar_had", "ttbar_semilep", "ttbar_2l2nu")
TOP_PT_MODES = ("sqrt_product", "product")
LAST_COPY_BIT = 13


def top_pt_sf(pt):
    """Per-top data/MC scale factor of the top pT spectrum (pT in GeV)."""
    pt = np.asarray(pt, dtype=np.float64)
    return 0.103 * np.exp(-0.0118 * pt) - 0.000134 * pt + 0.973


def last_copy_top_pts(genpart):
    """(pT of the top, pT of the antitop) per event from the last copies (|pdgId| = 6, statusFlags bit 13);
    NaN for an event without exactly one last-copy top (antitop)."""
    last = ((genpart.statusFlags >> LAST_COPY_BIT) & 1) == 1
    out = []
    for pdg in (6, -6):
        sel = last & (genpart.pdgId == pdg)
        pt = ak.to_numpy(ak.fill_none(ak.firsts(genpart.pt[sel]), np.nan)).astype(np.float64)
        out.append(np.where(ak.to_numpy(ak.sum(sel, axis=1)) == 1, pt, np.nan))
    return tuple(out)


def top_pt_product(pt_top, pt_antitop):
    """SF(t) x SF(tbar) per event; 1 for events without both tops (NaN pT)."""
    product = top_pt_sf(pt_top) * top_pt_sf(pt_antitop)
    return np.where(np.isfinite(product), product, 1.0)


def top_pt_weight(product, mode="sqrt_product"):
    """The unnormalised event weight w_top from SF(t) x SF(tbar)."""
    if mode == "sqrt_product":
        return np.sqrt(product)
    if mode == "product":
        return np.asarray(product, dtype=np.float64)
    raise ValueError(f"top-pT mode must be one of {TOP_PT_MODES}, got {mode!r}")


def top_pt_sums(product, genweight):
    """Metadata sums of one chunk: per mode the genWeight-weighted (sum g w, sum g w^2) and the unweighted
    (sum w, sum w^2) over all events."""
    g = np.asarray(genweight, dtype=np.float64)
    out = {"sum_genweight": float(g.sum()), "n_events": len(g), "weighted": {}, "unweighted": {}}
    for mode in TOP_PT_MODES:
        w = top_pt_weight(product, mode)
        out["weighted"][mode] = np.array([np.sum(g * w), np.sum(g * w * w)])
        out["unweighted"][mode] = np.array([np.sum(w), np.sum(w * w)])
    return out


def top_pt_means(sums):
    """The metadata record of the top-pT normalisation from the summed top_pt_sums: per mode the means
    <w> and <w^2> (genWeight-weighted: used; unweighted: for reference)."""
    n, sg = sums["n_events"], sums["sum_genweight"]
    return {
        "modes": list(TOP_PT_MODES),
        "n_events": int(n),
        "n_with_tops": int(sums["n_with_tops"]),
        "mean": {m: {"w": float(v[0] / sg), "w2": float(v[1] / sg)} for m, v in sums["weighted"].items()},
        "mean_unweighted": {m: {"w": float(v[0] / n), "w2": float(v[1] / n)} for m, v in sums["unweighted"].items()},
    }


def _lookup(edges, values, x):
    """Legacy lookupPileupWeight: [low, high) bins, last upper edge included, 0 outside."""
    x = np.asarray(x, dtype=np.float64)
    idx = np.searchsorted(edges, x, side="right") - 1
    idx = np.where(x == edges[-1], len(values) - 1, idx)
    inside = (idx >= 0) & (idx < len(values))
    return np.where(inside, np.asarray(values)[np.clip(idx, 0, len(values) - 1)], 0.0)


class SampleWeights:
    def __init__(self, sample, metadata, top_pt=None):
        """top_pt: None (no top-pT reweighting) or a TOP_PT_MODES entry, applied to TOP_PT_SAMPLES only;
        it needs the metadata record top_pt (vvv metadata), None there meaning no generator tops."""
        self.sample = sample
        self.metadata = metadata
        self.top_pt = None
        if top_pt not in (None, "none") and top_pt not in TOP_PT_MODES:
            raise ValueError(f"top-pT mode must be one of {TOP_PT_MODES} or None, got {top_pt!r}")
        if sample.is_mc and top_pt not in (None, "none") and sample.name in TOP_PT_SAMPLES:
            if "top_pt" not in metadata:
                raise ValueError(f"{sample.name}: the metadata has no top-pT normalisation; rerun "
                                 f"`vvv metadata {sample.name} --overwrite` (or run without top-pT reweighting)")
            record = metadata["top_pt"]
            if record is not None and record["n_with_tops"] > 0:
                self.top_pt = top_pt
                self.top_pt_mean = record["mean"][top_pt]
        if sample.is_mc:
            runs = metadata["runs"]
            self.norm = sample.xsec_fb / runs["genEventSumw"]
            self.pu = {k: np.asarray(v) for k, v in metadata["pileup_weights"].items()}
            self.pu_mean = metadata["pileup_mean"]
            self.theory_sums = {k: np.asarray(runs[k]) for k in ("LHEScaleSumw", "LHEPdfSumw", "PSSumw") if k in runs}

    def pileup(self, n_true_int, syst="nominal"):
        return _lookup(PU_EDGES, self.pu[syst], n_true_int) / self.pu_mean[syst]

    def top_pt_factors(self, events):
        """(w_top / <w_top>, w_top^2 / <w_top^2>) per event; None without top-pT reweighting."""
        if self.top_pt is None:
            return None
        w = top_pt_weight(top_pt_product(*last_copy_top_pts(events.GenPart)), self.top_pt)
        return w / self.top_pt_mean["w"], w * w / self.top_pt_mean["w2"]

    def nominal(self, events):
        """Per-event weight for 1 fb^-1 (data: 1)."""
        if not self.sample.is_mc:
            return np.ones(len(events))
        gen = ak.to_numpy(events.genWeight).astype(np.float64)
        w = self.norm * gen * self.pileup(ak.to_numpy(events.Pileup.nTrueInt))
        top = self.top_pt_factors(events)
        return w if top is None else w * top[0]

    def variations(self, events):
        """Multiplicative weight ratios to the nominal, per weight systematic.

        Returns {name: array(n_events)} for pileup up/down (and toppt up/down with top-pT
        reweighting) and {name: array(n_events, n_members)} for the theory member sets.
        """
        if not self.sample.is_mc:
            return {}
        n_true = ak.to_numpy(events.Pileup.nTrueInt)
        nominal_pu = self.pileup(n_true)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = {
                f"pileup_{d}": np.where(nominal_pu > 0, self.pileup(n_true, d) / nominal_pu, 0.0)
                for d in ("up", "down")
            }
        top = self.top_pt_factors(events)
        if top is not None:
            out["toppt_up"] = top[1] / top[0]
            out["toppt_down"] = 1.0 / top[0]
        if not self.sample.has_theory_weights:
            return out
        if "LHEScaleWeight" in events.fields and "LHEScaleSumw" in self.theory_sums:
            scale = _standard_scale(ak.to_numpy(ak.fill_none(ak.pad_none(events.LHEScaleWeight, N_SCALE, clip=True), 1.0)), ak.to_numpy(ak.num(events.LHEScaleWeight)))
            stored = self.theory_sums["LHEScaleSumw"][:N_SCALE]
            sums = np.ones((1, N_SCALE))
            sums[0, : len(stored)] = stored
            sums = _standard_scale(sums, np.array([len(stored)]))[0]
            out["LHEScaleWeight"] = scale / sums
        if "LHEPdfWeight" in events.fields and "LHEPdfSumw" in self.theory_sums:
            n_members = N_PDF + N_ALPHAS
            pdf = ak.to_numpy(ak.fill_none(ak.pad_none(events.LHEPdfWeight, n_members, clip=True), 1.0))
            sums = np.ones(n_members)
            stored = self.theory_sums["LHEPdfSumw"][:n_members]
            sums[: len(stored)] = stored
            ratio = pdf / sums
            out["LHEPdfWeight"] = ratio[:, :N_PDF]
            if len(self.theory_sums["LHEPdfSumw"]) >= n_members:
                out["LHEPdfWeightAlphaS"] = ratio[:, N_PDF:]
        if "PSWeight" in events.fields and "PSSumw" in self.theory_sums:
            ps = ak.to_numpy(ak.fill_none(ak.pad_none(events.PSWeight, N_PS, clip=True), 1.0))
            sums = np.ones(N_PS)
            sums[: min(N_PS, len(self.theory_sums["PSSumw"]))] = self.theory_sums["PSSumw"][:N_PS]
            out["PSWeight"] = ps / sums
        return out


def _standard_scale(values, counts):
    """9-member (muR, muF) layout; an 8-member set (nominal omitted) gets 1.0 at index 4."""
    values = np.array(values, dtype=np.float64)
    eight = counts == N_SCALE - 1
    if eight.any():
        shifted = values[eight].copy()
        shifted[:, 5:] = values[eight][:, 4:8]
        shifted[:, 4] = 1.0
        values[eight] = shifted
    return values
