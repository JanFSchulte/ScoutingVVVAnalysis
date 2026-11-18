"""Top-pT reweighting of the ttbar samples (vvv.weights, metadata sums, toppt systematics) on hand-built arrays."""

import awkward as ak
import hist
import numpy as np
import pytest

from vvv.processors.analysis import mass_hist
from vvv.processors.metadata import top_pt_spectrum
from vvv.samples import Sample
from vvv.stats.systematics import HistOutputs, SystConfig, build
from vvv.weights import (TOP_PT_SAMPLES, SampleWeights, last_copy_top_pts, top_pt_means, top_pt_product, top_pt_sf,
                         top_pt_sums, top_pt_weight)

LAST = 1 << 13
TTBAR = Sample("ttbar_semilep", (), "background", 1, process_class="Top", xsec_fb=2.0)
SINGLE_TOP = Sample("twminus_had", (), "background", 2, process_class="Top", xsec_fb=2.0)


def test_sf_values():
    expected = {0.0: 0.103 + 0.973, 100.0: 0.103 * np.exp(-1.18) - 0.0134 + 0.973,
                400.0: 0.103 * np.exp(-4.72) - 0.0536 + 0.973}
    for pt, sf in expected.items():
        assert top_pt_sf(pt) == pytest.approx(sf, rel=1e-14)
    assert top_pt_sf(0.0) == pytest.approx(1.076)
    assert top_pt_sf(100.0) == pytest.approx(0.99125, abs=1e-5)
    assert top_pt_sf(500.0) == pytest.approx(0.90628, abs=1e-5)  # softer spectrum in data


def _genpart(rows):
    """GenPart records from per-event lists of (pdgId, pt, last copy)."""
    return ak.zip({"pdgId": ak.Array([[r[0] for r in ev] for ev in rows]),
                   "pt": ak.Array([[float(r[1]) for r in ev] for ev in rows]),
                   "statusFlags": ak.Array([[LAST if r[2] else 0 for r in ev] for ev in rows])})


GEN_ROWS = [
    [(6, 50.0, False), (-6, 60.0, False), (6, 100.0, True), (-6, 200.0, True), (5, 30.0, True)],  # copies: last ones
    [(-6, 300.0, True), (6, 10.0, True)],
    [(5, 40.0, True)],  # no tops
    [(6, 80.0, True)],  # top only
]


def test_last_copies_and_combination():
    t, tbar = last_copy_top_pts(_genpart(GEN_ROWS))
    np.testing.assert_array_equal(t[:2], [100.0, 10.0])
    np.testing.assert_array_equal(tbar[:2], [200.0, 300.0])
    assert np.isnan(t[2]) and np.isnan(tbar[2]) and t[3] == 80.0 and np.isnan(tbar[3])
    product = top_pt_product(t, tbar)
    assert product[0] == pytest.approx(top_pt_sf(100.0) * top_pt_sf(200.0), rel=1e-14)
    assert product[1] == pytest.approx(top_pt_sf(10.0) * top_pt_sf(300.0), rel=1e-14)
    assert product[2] == 1.0 and product[3] == 1.0  # without a top and an antitop: no reweighting
    assert top_pt_weight(product, "sqrt_product")[0] == pytest.approx(np.sqrt(top_pt_sf(100.0) * top_pt_sf(200.0)))
    np.testing.assert_array_equal(top_pt_weight(product, "product"), product)
    with pytest.raises(ValueError, match="top-pT mode"):
        top_pt_weight(product, "average")


def _metadata(top_pt):
    flat = [1.0] * 200
    return {"runs": {"genEventSumw": 10.0}, "pileup_weights": {"nominal": flat, "up": flat, "down": flat},
            "pileup_mean": {"nominal": 1.0, "up": 1.0, "down": 1.0}, "top_pt": top_pt}


def _events(rows, genweight):
    return ak.zip({"genWeight": ak.Array(genweight),
                   "Pileup": ak.zip({"nTrueInt": ak.Array([30.0] * len(rows))}),
                   "GenPart": _genpart(rows)}, depth_limit=1)


def _record(product, genweight):
    sums = top_pt_sums(product, genweight)
    sums["n_with_tops"] = int(np.sum(product != 1.0))
    return top_pt_means(sums)


def test_normalisation_keeps_the_inclusive_cross_section():
    """Over all generated events, sum genWeight x w / <w> = sum genWeight: shape only."""
    rng = np.random.default_rng(3)
    n = 5000
    pts = rng.exponential(120.0, (n, 2))
    rows = [[(6, a, True), (-6, b, True)] for a, b in pts]
    gen = np.where(rng.random(n) < 0.05, -1.0, 1.0) * 337.0
    product = top_pt_product(pts[:, 0], pts[:, 1])
    rec = _record(product, gen)
    assert rec["n_with_tops"] == n
    for mode in ("sqrt_product", "product"):
        w = top_pt_weight(product, mode)
        assert rec["mean"][mode]["w"] == pytest.approx(np.sum(gen * w) / gen.sum(), rel=1e-12)
        assert rec["mean"][mode]["w2"] == pytest.approx(np.sum(gen * w * w) / gen.sum(), rel=1e-12)
        assert rec["mean_unweighted"][mode]["w"] == pytest.approx(w.mean(), rel=1e-12)
        sw = SampleWeights(TTBAR, _metadata(rec), top_pt=mode)
        ev = _events(rows, gen)
        nominal = sw.nominal(ev)
        plain = SampleWeights(TTBAR, _metadata(rec)).nominal(ev)
        assert nominal.sum() == pytest.approx(plain.sum(), rel=1e-12)  # cross-section unchanged
        np.testing.assert_allclose(nominal / plain, w / rec["mean"][mode]["w"], rtol=1e-12)
        var = sw.variations(ev)
        np.testing.assert_allclose(nominal * var["toppt_down"], plain, rtol=1e-12)  # down = no reweighting
        np.testing.assert_allclose(nominal * var["toppt_up"], plain * w * w / rec["mean"][mode]["w2"], rtol=1e-12)
        assert (nominal * var["toppt_up"]).sum() == pytest.approx(plain.sum(), rel=1e-12)
    # sqrt_product: w^2 is the product, so <w^2> of sqrt_product is <w> of product
    assert rec["mean"]["sqrt_product"]["w2"] == pytest.approx(rec["mean"]["product"]["w"], rel=1e-12)
    # the tops are softer after the reweighting
    spec = top_pt_spectrum(pts[:, 0], pts[:, 1], gen, product)
    centres = np.arange(12.5, 1500.0, 25.0)
    mean_pt = {k: np.sum(v * centres) / np.sum(v) for k, v in spec.items()}
    assert mean_pt["product"] < mean_pt["sqrt_product"] < mean_pt["none"]


def test_other_samples_untouched():
    rows = GEN_ROWS[:2]
    gen = [1.0, 2.0]
    product = top_pt_product(*last_copy_top_pts(_genpart(rows)))
    rec = _record(product, np.array(gen))
    ev = _events(rows, gen)
    plain = SampleWeights(SINGLE_TOP, _metadata(rec)).nominal(ev)
    sw = SampleWeights(SINGLE_TOP, _metadata(rec), top_pt="sqrt_product")
    assert sw.top_pt is None and "twminus_had" not in TOP_PT_SAMPLES
    np.testing.assert_array_equal(sw.nominal(ev), plain)
    assert set(sw.variations(ev)) == {"pileup_up", "pileup_down"}
    # a ttbar sample without top-pT reweighting, or without generator tops (record None): no change either
    for top_pt, record in ((None, rec), ("none", rec), ("sqrt_product", None)):
        sw = SampleWeights(TTBAR, _metadata(record), top_pt=top_pt)
        np.testing.assert_array_equal(sw.nominal(ev), plain)
        assert "toppt_up" not in sw.variations(ev)
    # a ttbar sample whose metadata predates the top-pT sums: refused
    meta = _metadata(rec)
    del meta["top_pt"]
    with pytest.raises(ValueError, match="vvv metadata ttbar_semilep --overwrite"):
        SampleWeights(TTBAR, meta, top_pt="sqrt_product")
    data = Sample("data_2024", (), "data", 0, lumi_fb=1.0)
    np.testing.assert_array_equal(SampleWeights(data, {}, top_pt="sqrt_product").nominal(ev), [1.0, 1.0])


def test_toppt_syst_entries(tmp_path):
    rng = np.random.default_rng(5)
    h = mass_hist(hist.axis.Regular(23, 20.0, 250.0, name="mass"))
    events = {}
    for name in ("ttbar_semilep", "twminus_had"):
        region = rng.choice([0, 1], 3000)
        mass = rng.uniform(20.0, 250.0, 3000)
        w = rng.exponential(1.0, 3000)
        events[name] = (region, mass, w)
        systs = ["nominal", "pileup_up", "pileup_down"] + (["toppt_up", "toppt_down"] if name == "ttbar_semilep" else [])
        for s in systs:
            ratio = {"toppt_up": 1.0 + 0.3 * (mass > 100), "toppt_down": 1.0 - 0.1 * (mass > 100)}.get(s, 1.0)
            h.fill(dataset=name, category="boosted3", region=region, syst=s, mass=mass, weight=w * ratio)
    outputs = HistOutputs({"mass": h}, 10.0)
    csv_path = tmp_path / "sr.csv"
    csv_path.write_text("bin_index,VVV_low,VVV_high\n1,0.5,1.0\n")
    catalogue = {s.name: s for s in (TTBAR, SINGLE_TOP)}
    res = build(outputs, {"boosted3": (csv_path, (50, 150))}, SystConfig(10.0), catalogue, systs=("toppt",),
                log=lambda m: None)
    tt, st = res["toppt"]["ttbar_semilep"]["boosted3"], res["toppt"]["twminus_had"]["boosted3"]
    region, mass, w = events["ttbar_semilep"]
    win = (mass >= 50) & (mass < 150)
    assert tt["toppt_up"] == pytest.approx(np.sum(w[win] * (1 + 0.3 * (mass[win] > 100))) / w[win].sum(), rel=1e-12)
    assert tt["regions"]["1"]["toppt_down"] < 1.0
    # single top: an entry with ratio 1 (nominal sums as the variations), so merged Top kappas are defined
    assert st["toppt_up"] == st["toppt_down"] == 1.0 and st["yield_toppt_up"] == st["yield"]
    assert st["regions"]["1"]["sumw2_toppt_down"] == st["regions"]["1"]["sumw2"]
    # a ttbar sample without toppt histograms (made with --top-pt none): an error, not a silent ratio 1
    h2 = h[{"syst": ["nominal", "pileup_up", "pileup_down"]}]
    with pytest.raises(ValueError, match="leave toppt out"):
        build(HistOutputs({"mass": h2}, 10.0), {"boosted3": (csv_path, (50, 150))}, SystConfig(10.0), catalogue,
              systs=("toppt",), log=lambda m: None)
