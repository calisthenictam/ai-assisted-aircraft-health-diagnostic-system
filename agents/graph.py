"""LangGraph orchestration of the six investigation agents.

    Monitoring -> Diagnostic -> Knowledge -> Verification -> Coordination -> Reporting

Every node validates its output (``agents.validation``) before the graph moves on.
"""
from __future__ import annotations

from functools import partial

from langgraph.graph import END, START, StateGraph

from agents import coordination, diagnostic, knowledge, monitoring, reporting, verification
from agents.context import AgentContext
from agents.state import InvestigationState
from agents.validation import validate_node_output

NODES = [
    ("monitoring_agent", monitoring.run),
    ("diagnostic_agent", diagnostic.run),
    ("knowledge_agent", knowledge.run),
    ("verification_agent", verification.run),
    ("coordination_agent", coordination.run),
    ("reporting_agent", reporting.run),
]


def _wrap(name, fn, ctx):
    def node(state: InvestigationState) -> dict:
        out = fn(state, ctx)
        validate_node_output(name.removesuffix("_agent"), out)
        return out
    return node


def build_graph(ctx: AgentContext):
    g = StateGraph(InvestigationState)
    for name, fn in NODES:
        g.add_node(name, _wrap(name, fn, ctx))
    g.add_edge(START, NODES[0][0])
    for (a, _), (b, _) in zip(NODES[:-1], NODES[1:]):
        g.add_edge(a, b)
    g.add_edge(NODES[-1][0], END)
    return g.compile()


_graphs: dict[int, object] = {}


def run_investigation(engine_id: int, cycle: int | None = None, ctx: AgentContext | None = None) -> dict:
    ctx = ctx or AgentContext()
    key = id(ctx)
    if key not in _graphs:
        _graphs[key] = build_graph(ctx)
    return _graphs[key].invoke({"engine_id": int(engine_id), "cycle": cycle, "trace": [], "errors": []})
