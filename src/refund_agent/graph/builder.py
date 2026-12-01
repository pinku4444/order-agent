"""Graph wiring.

START -> guard_input -> agent -> tools -> agent ... -> finalize -> END
with side exits to approval (interrupt) -> execute_refund, and to force_escalate."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph

from refund_agent.graph.nodes import AgentNodes, Deps
from refund_agent.graph.state import AgentState


def build_graph(deps: Deps, checkpointer: Any) -> Any:
    n = AgentNodes(deps)
    max_steps = deps.settings.max_steps

    def after_guard(state: AgentState) -> str:
        return "force_escalate" if state.get("escalate_reason") else "agent"

    def after_agent(state: AgentState) -> str:
        if state.get("escalate_reason"):
            return "force_escalate"
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "repair" if state.get("steps", 0) < max_steps else "force_escalate"

    def after_repair(state: AgentState) -> str:
        return "force_escalate" if state.get("escalate_reason") else "tools"

    def after_tools(state: AgentState) -> str:
        if state.get("escalate_reason"):
            return "force_escalate"
        if state.get("pending_refund"):
            return "approval"
        if state.get("proposed_decision"):
            return "finalize"
        if state.get("steps", 0) >= max_steps:
            return "step_cap"
        return "agent"

    def after_approval(state: AgentState) -> str:
        return "finalize" if state.get("final_override") else "execute_refund"

    def after_execute(state: AgentState) -> str:
        return "force_escalate" if state.get("escalate_reason") else "finalize"

    async def step_cap(state: AgentState) -> dict[str, Any]:
        return {"escalate_reason": f"Step limit of {max_steps} reached without a decision."}

    g = StateGraph(AgentState)
    g.add_node("guard_input", n.guard_input)
    g.add_node("agent", n.agent)
    g.add_node("repair", n.repair)
    g.add_node("tools", n.tools)
    g.add_node("approval", n.approval)
    g.add_node("execute_refund", n.execute_refund)
    g.add_node("step_cap", step_cap)
    g.add_node("force_escalate", n.force_escalate)
    g.add_node("finalize", n.finalize)

    g.add_edge(START, "guard_input")
    g.add_conditional_edges("guard_input", after_guard, ["agent", "force_escalate"])
    g.add_conditional_edges("agent", after_agent, ["tools", "repair", "force_escalate"])
    g.add_conditional_edges("repair", after_repair, ["tools", "force_escalate"])
    g.add_conditional_edges(
        "tools", after_tools, ["agent", "approval", "finalize", "step_cap", "force_escalate"]
    )
    g.add_conditional_edges("approval", after_approval, ["execute_refund", "finalize"])
    g.add_conditional_edges("execute_refund", after_execute, ["finalize", "force_escalate"])
    g.add_edge("step_cap", "force_escalate")
    g.add_edge("force_escalate", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer, name="refund_agent")
