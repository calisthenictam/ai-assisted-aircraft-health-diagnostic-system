"""Agents: full workflow on a held-out engine, output validation, routing, LLM fallback."""
from __future__ import annotations

import copy

import pytest

from agents import coordination, reporting
from agents.graph import run_investigation
from agents.llm import LLMClient
from agents.validation import PROHIBITED_PHRASES, AgentOutputError, validate_node_output

AGENTS = ["Monitoring Agent", "Diagnostic Investigation Agent", "Technical Knowledge Agent", "Verification Agent",
          "Department Coordination Agent", "Reporting Agent"]


@pytest.fixture(scope="module")
def investigation(ctx, demo_engine):
    return run_investigation(demo_engine, None, ctx=ctx)


def test_full_workflow_on_held_out_engine(investigation, demo_engine):
    st = investigation
    assert not st.get("errors"), st.get("errors")
    ev, rep = st["event"], st["report"]
    assert ev["engine_id"] == demo_engine and ev["aircraft_id"] == "B787-23"
    assert ev["rul_lower"] <= ev["predicted_rul"] <= ev["rul_upper"]
    assert [t["agent"] for t in st["trace"]] == AGENTS
    assert rep["human_review"]["status"] == "PENDING HUMAN REVIEW"
    assert rep["summary_source"] == "deterministic"


def test_workflow_considers_alternatives_and_verifies(investigation):
    d, v = investigation["diagnosis"], investigation["verification"]
    assert sum(h["kind"] == "alternative" for h in d["hypotheses"]) >= 3
    assert v["evidence_confidence"] in {"low", "moderate", "high"}
    assert {c["hypothesis"] for c in v["claim_status"]} >= {"H1"}
    assert "not proof" in v.get("principle", "").lower() or "agreement" in v.get("principle", "").lower()


def test_report_never_makes_airworthiness_decisions(investigation):
    text = str(investigation["report"]).lower()
    body = text.replace(reporting.PROHIBITED.lower(), "")
    for phrase in PROHIBITED_PHRASES:
        assert phrase not in body, phrase


def test_workflow_at_earlier_cycle_uses_only_past_data(ctx, demo_engine):
    st = run_investigation(demo_engine, 60, ctx=ctx)
    assert st["event"]["cycle"] == 60
    assert st["event"]["priority"].startswith(("P3", "P4"))


# ------------------------------------------------------------------ validation
def test_validation_rejects_inconsistent_outputs(investigation):
    bad = copy.deepcopy({"event": investigation["event"]})
    bad["event"]["rul_lower"] = bad["event"]["predicted_rul"] + 5
    with pytest.raises(AgentOutputError):
        validate_node_output("monitoring", bad)

    bad = copy.deepcopy({"diagnosis": investigation["diagnosis"]})
    bad["diagnosis"]["hypotheses"] = [h for h in bad["diagnosis"]["hypotheses"] if h["kind"] != "alternative"]
    with pytest.raises(AgentOutputError):
        validate_node_output("diagnostic", bad)

    bad = copy.deepcopy({"verification": investigation["verification"]})
    bad["verification"]["evidence_confidence"] = "certain"
    with pytest.raises(AgentOutputError):
        validate_node_output("verification", bad)

    with pytest.raises(AgentOutputError):
        validate_node_output("coordination", {"routing": {"assignments": []}})


def test_valid_outputs_pass(investigation):
    for node, key in (("monitoring", "event"), ("diagnostic", "diagnosis"), ("knowledge", "knowledge"),
                      ("verification", "verification"), ("coordination", "routing"), ("reporting", "report")):
        validate_node_output(node, {key: investigation[key]})


# ------------------------------------------------------------------ routing
def _ev(**kw):
    e = {"anomaly_flag": False, "open_alerts": [], "priority": "P4 - Routine", "predicted_rul": 120,
         "rul_lower": 100, "rul_upper": 140}
    e.update(kw)
    return e


def _diag(h2=0.0, h5=0.0, issues=()):
    return {"hypotheses": [{"id": "H2", "strength": h2}, {"id": "H5", "strength": h5}],
            "data_quality": {"issues": list(issues)}}


def _depts(routes):
    return {r["department"] for r in routes}


def test_routing_rules():
    v_sup = {"claim_status": [{"hypothesis": "H1", "status": "supported"}]}
    v_none = {"claim_status": [{"hypothesis": "H1", "status": "not supported"}]}
    assert _depts(coordination.route(_ev(), _diag(), v_none, 0)) == {"Maintenance Control Centre"}
    r = coordination.route(_ev(anomaly_flag=True, priority="P2 - Elevated", predicted_rul=30, rul_lower=20, rul_upper=45),
                           _diag(), v_sup, 7)
    assert _depts(r) == {"Maintenance Control Centre", "Powerplant Engineering", "Maintenance Planning",
                         "Reliability Engineering"}
    assert "Data Engineering" in _depts(coordination.route(_ev(), _diag(issues=["gap"]), v_none, 0))
    assert "Data Engineering" in _depts(coordination.route(_ev(), _diag(h2=0.6), v_none, 0))


def test_demo_routing(investigation):
    depts = {a["department"] for a in investigation["routing"]["assignments"]}
    assert {"Maintenance Control Centre", "Powerplant Engineering"} <= depts
    assert "illustrative" in investigation["routing"].get("note", "").lower()


# ------------------------------------------------------------------ LLM optional
def test_missing_api_key_means_deterministic():
    llm = LLMClient()
    assert not llm.available
    assert llm.generate("sys", "hello") is None
    assert "deterministic" in llm.status().lower()


class _FakeLLM:
    available = True
    last_error = None

    def __init__(self, text):
        self.text = text

    def generate(self, *a, **k):
        return self.text


def test_llm_summary_rejected_if_it_makes_decisions(ctx):
    class C:
        use_llm = True
        llm = _FakeLLM("The engine is airworthy and cleared for dispatch.")

    assert reporting.llm_summary(C(), {"x": 1}, []) is None


def test_llm_summary_used_when_safe():
    class C:
        use_llm = True
        llm = _FakeLLM("Anomaly score 0.69 exceeds threshold 0.59; human review required.")

    assert reporting.llm_summary(C(), {"x": 1}, []).startswith("Anomaly score")


def test_llm_failure_falls_back(ctx, demo_engine):
    """An LLM that returns nothing (error/refusal) must leave a deterministic report."""
    from agents.context import AgentContext

    c = AgentContext()
    c.__dict__["llm"] = _FakeLLM(None)
    st = run_investigation(demo_engine, 120, ctx=c)
    assert st["report"]["summary_source"] == "deterministic" and st["report"]["summary"]
