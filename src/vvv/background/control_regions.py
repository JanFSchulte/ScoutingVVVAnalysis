"""Control regions of the mass fit defined by score selections instead of the SR CSV.

A control region is a box in the class probabilities, written as a selection string: "Top>=0.95"
(p(Top) >= 0.95, open upper end) or "Top>=0.9,Top<0.95". In the mass-fit inputs (estimate_qcd.py
--control-region, vvv.background.skims.SkimSetup control_regions) each one is a pass region with
bin_index 1, 2, ... in the given order; the events inside any SR box of the signal_region.csv are
dropped from every region (MassfitAccumulator veto_boxes), so the fail region is "outside every SR
box and every control region". The data there is outside the SR boxes and is not blinded.

The top-enriched regions of the top normalisation ("top regions") are "Top>=c".
"""

import hashlib
import json
import re

_TERM = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(>=|<)\s*([0-9.eE+-]+)\s*$")


def parse_control_region(spec, class_names):
    """'Top>=0.9,Top<0.95' -> {"Top": (0.9, 0.95)} (box_mask bounds: [low, high), high 1.0 = open)."""
    bounds = {}
    for term in spec.split(","):
        m = _TERM.match(term)
        if not m:
            raise ValueError(f"control region {spec!r}: cannot parse {term!r} (expected <class>>=<low> or "
                             "<class><<high>)")
        axis, op, value = m[1], m[2], float(m[3])
        if axis not in class_names:
            raise ValueError(f"control region {spec!r}: {axis!r} is not a class ({class_names})")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"control region {spec!r}: {value} is not a probability")
        low, high = bounds.get(axis, (0.0, 1.0))
        if op == ">=":
            low = max(low, value)
        else:
            high = min(high, value)
        bounds[axis] = (low, high)
    for axis, (low, high) in bounds.items():
        if not low < high:
            raise ValueError(f"control region {spec!r}: empty range of {axis}")
    return bounds


def format_control_region(bounds):
    """The selection string of a box (inverse of parse_control_region)."""
    terms = []
    for axis, (low, high) in bounds.items():
        if low > 0.0:
            terms.append(f"{axis}>={low:g}")
        if high < 1.0:
            terms.append(f"{axis}<{high:g}")
    return ",".join(terms)


def control_region_hash(csv_path, regions):
    """metadata/sr_csv_hash of control-region inputs: like qcd_massfit.sr_csv_hash, but of the SR CSV
    bytes plus the control-region boxes, so that SR-region systematics (whose hash is that of the CSV
    alone) are never matched to the control regions by the datacard writer."""
    h = hashlib.sha256(open(csv_path, "rb").read())
    h.update(json.dumps([{k: list(v) for k, v in r.items()} for r in regions], sort_keys=True).encode())
    return float(int(h.hexdigest()[:13], 16))
