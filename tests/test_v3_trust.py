"""Behaviour at the shared trust ledger and verification boundaries."""

import pytest

from trace_rag.config import TrustSettings
from trace_rag.security import build_trust_config
from trace_rag.trust.ledger import TrustLedger


@pytest.mark.parametrize("v3", [False, True])
def test_high_risk_is_local_until_refuted(tmp_path, v3):
    settings = TrustSettings(confirmed_source_penalties=v3)
    ledger = TrustLedger(tmp_path / "ledger.db", config=build_trust_config(settings))
    try:
        ledger.record_observation("biology", "same", "a", "NEUTRAL")
        ledger.record_high_band("drama", "same", "b")
        ledger.record_observation("drama", "same", "b", "NEUTRAL")
        first = ledger.get_trust(["biology", "drama"])
        assert first["drama"].t_doc < .5
        assert first["biology"].t_eff == pytest.approx(.5 if v3 else 1 / 2.09)
        ledger.record_observation("drama", "same", "b", "REFUTE")
        assert ledger.get_trust(["biology"])["biology"].t_eff < first["biology"].t_eff
    finally:
        ledger.close()
