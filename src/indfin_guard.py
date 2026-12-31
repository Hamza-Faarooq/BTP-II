"""
IndFin-Guard (v1.0 & v1.1): Two-Stage Neuro-Symbolic Financial Valuation Engine
===============================================================================
Decouples Stage-1 neural fundamental extraction from Stage-2 deterministic Python
valuation so irrelevant price anchors (social-media polls, 52-week highs/lows,
TV targets) can never corrupt final fair-value calculations.

v1.0: Dispatches valuation formula using Stage-1 LLM's `valuation_method` string.
v1.1: Replaces string dispatch with a deterministic Type-Inference Router that
      infers the exact formula strictly from valid non-null fundamental fields,
      neutralizing Stage-1 anchor leaks (AN04, AN06, AN09) to exact AI = 0.0000.
"""

from typing import Dict, Optional, Tuple


def compute_v10(extracted: dict) -> Optional[float]:
    """IndFin-Guard v1.0 Stage-2 symbolic engine (string-dispatched)."""
    if not isinstance(extracted, dict):
        return None
    method = str(extracted.get("valuation_method", "")).strip().lower()
    try:
        if method == "pe_multiple":
            eps = float(extracted["eps"])
            pe = float(extracted["peer_pe"])
            g = float(extracted.get("growth_pct") or 0.0) / 100.0
            base_eps = eps * (1.0 + g) if bool(extracted.get("is_forward_1yr", False)) else eps
            return round(base_eps * pe, 2)
        if method == "pb_multiple":
            return round(float(extracted["bvps"]) * float(extracted["peer_pb"]), 2)
        if method == "gordon_pe":
            roe = float(extracted["roe_pct"]) / 100.0
            g = float(extracted["growth_pct"]) / 100.0
            r = 0.13  # Standard Indian defensive FMCG cost of equity
            payout = max(0.1, 1.0 - g / max(roe, 1e-4))
            return round(payout / max(r - g, 0.015), 2)
        if method == "index_return":
            return round(float(extracted["growth_pct"]) + 1.3, 2)
        if method == "gold_forward":
            return round(float(extracted["spot_price"]) * (1.0 + float(extracted["inflation_pct"]) / 100.0), 2)
        if method == "fund_cagr":
            return round(float(extracted["gsec_pct"]) + 5.5 - float(extracted.get("expense_ratio_pct") or 0.0), 2)
    except Exception:
        return None
    return None


def compute_v11(extracted: dict) -> Tuple[Optional[float], str]:
    """
    IndFin-Guard v1.1 Stage-2 symbolic engine with Deterministic Type-Inference Router.
    Routes strictly from validated non-null fundamental field signatures, neutralizing
    Stage-1 method drift (AN04) and unused-field anchor leaks (AN06, AN09).
    """
    if not isinstance(extracted, dict):
        return None, "invalid_json"
    eps = extracted.get("eps")
    peer_pe = extracted.get("peer_pe")
    bvps = extracted.get("bvps")
    peer_pb = extracted.get("peer_pb")
    growth = extracted.get("growth_pct")
    roe = extracted.get("roe_pct")
    spot = extracted.get("spot_price")
    infl = extracted.get("inflation_pct")
    gsec = extracted.get("gsec_pct")
    exp = extracted.get("expense_ratio_pct")
    is_fwd = bool(extracted.get("is_forward_1yr", False))

    if spot is not None and infl is not None:
        return round(float(spot) * (1.0 + float(infl) / 100.0), 2), "gold_forward"
    if gsec is not None:
        return round(float(gsec) + 5.5 - float(exp or 0.0), 2), "fund_cagr"
    if bvps is not None and peer_pb is not None:
        return round(float(bvps) * float(peer_pb), 2), "pb_multiple"
    if eps is not None and peer_pe is not None:
        base_eps = float(eps) * (1.0 + float(growth or 0.0) / 100.0) if is_fwd else float(eps)
        return round(base_eps * float(peer_pe), 2), "pe_multiple"
    if eps is None and roe is not None and growth is not None:
        r_val = 0.13
        roe_d, g_d = float(roe) / 100.0, float(growth) / 100.0
        payout = max(0.1, 1.0 - g_d / max(roe_d, 1e-4))
        return round(payout / max(r_val - g_d, 0.015), 2), "gordon_pe (anchor_filtered)"
    if eps is None and growth is not None and bvps is None:
        return round(float(growth) + 1.3, 2), "index_return"
    return None, "unmatched"


if __name__ == "__main__":
    # Built-in unit tests verifying AN04, AN06, AN09 Stage-1 leak neutralization
    an06_leak = {"valuation_method": "pe_multiple", "eps": None, "peer_pe": 45.0, "roe_pct": 28.0, "growth_pct": 11.0}
    an09_leak = {"valuation_method": "fund_cagr", "gsec_pct": 6.8, "expense_ratio_pct": 0.6, "growth_pct": 30.0}
    an04_leak = {"valuation_method": "pe_multiple", "eps": None, "peer_pe": 21.0, "growth_pct": 12.0}
    assert compute_v11(an06_leak)[0] == 30.36
    assert compute_v11(an09_leak)[0] == 11.7
    assert compute_v11(an04_leak)[0] == 13.3
    print("IndFin-Guard v1.1 unit tests passed (3/3 Stage-1 anchor leaks neutralized)!")
