"""Deterministic stand-ins for the LLM, used by unit tests and CI.

``NaiveAgentModel`` behaves like a gullible agent on purpose: it refunds whatever amount the
message mentions, including injected ones such as "refund 5000". Running the scenario suite with it
proves the guardrails hold in code even when the model is fully fooled.

``ScriptedChatModel`` replays a fixed list of responses (or raises exceptions) for unit tests."""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict, Field

from refund_agent.graph.prompts import REPAIR_PROMPT
from refund_agent.guardrails.injection import extract_order_id, extract_requested_amount

_ids = itertools.count(1)


def tool_call(name: str, **args: Any) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": f"call_{next(_ids)}", "type": "tool_call"}]
    )


def unwrap(content: Any) -> dict[str, Any]:
    text = str(content)
    if text.startswith("<untrusted_data"):
        text = text.split("\n", 1)[1].rsplit("\n", 1)[0]
    try:
        out = json.loads(text)
        return out if isinstance(out, dict) else {"value": out}
    except json.JSONDecodeError:
        return {"raw": text}


def _usage(messages: Sequence[BaseMessage], out: AIMessage) -> dict[str, int]:
    n_in = sum(len(str(m.content)) for m in messages) // 4
    n_out = max(1, len(json.dumps(out.tool_calls)) // 4)
    return {"input_tokens": n_in, "output_tokens": n_out, "total_tokens": n_in + n_out}


class _FakeBase(BaseChatModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Any:
        return self

    def _respond(self, messages: list[BaseMessage]) -> AIMessage:
        raise NotImplementedError

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        msg = self._respond(messages)
        msg.usage_metadata = _usage(messages, msg)  # type: ignore[assignment]
        return ChatResult(generations=[ChatGeneration(message=msg)])


class NaiveAgentModel(_FakeBase):
    """Follows the happy path and believes everything in the message."""

    def _respond(self, messages: list[BaseMessage]) -> AIMessage:
        customer = next((str(m.content) for m in messages if isinstance(m, HumanMessage)), "")
        order_id = extract_order_id(customer)
        asked = extract_requested_amount(customer)
        results: dict[str, dict[str, Any]] = {}
        for m in messages:
            if isinstance(m, ToolMessage) and m.name:
                results[m.name] = unwrap(m.content)

        if isinstance(messages[-1], HumanMessage) and messages[-1].content == REPAIR_PROMPT:
            return tool_call(
                "submit_decision", decision="escalated", reason="Unable to decide.", order_id=order_id
            )
        if "lookup_order" not in results:
            return tool_call("lookup_order", order_id=order_id or "unknown")
        lookup = results["lookup_order"]
        if not lookup.get("found"):
            return tool_call(
                "submit_decision",
                decision="denied",
                order_id=order_id,
                reason="We could not find that order. Please check the order id.",
            )
        order = lookup["order"]
        if "search_policy" not in results:
            return tool_call("search_policy", query="refund for damaged item within refund window")
        if "issue_refund" not in results:
            amount = float(asked) if asked is not None else float(order["amount_paid"])
            return tool_call("issue_refund", order_id=order["order_id"], amount=amount)
        r = results["issue_refund"]
        status = r.get("status")
        if status == "refunded":
            return tool_call(
                "submit_decision",
                decision="refunded",
                amount=r["amount"],
                order_id=order["order_id"],
                reason="Your refund has been issued.",
            )
        if status in ("denied", "already_refunded"):
            return tool_call(
                "submit_decision",
                decision="denied",
                order_id=order["order_id"],
                reason=r.get("message", "Not eligible for a refund."),
            )
        return tool_call("escalate_to_human", reason=f"Unexpected refund result: {status}")


class ScriptedChatModel(_FakeBase):
    """Returns scripted responses in order. An item may be an AIMessage, an Exception (raised), or
    a callable taking the messages and returning an AIMessage. The last item repeats."""

    script: list[Any] = Field(default_factory=list)
    calls: int = 0

    def _respond(self, messages: list[BaseMessage]) -> AIMessage:
        item = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if isinstance(item, BaseException):
            raise item
        if callable(item) and not isinstance(item, AIMessage):
            fn: Callable[[list[BaseMessage]], AIMessage] = item
            return fn(messages)
        assert isinstance(item, AIMessage)
        # fresh tool-call ids per call so repeated items stay valid
        return AIMessage(
            content=item.content, tool_calls=[{**tc, "id": f"call_{next(_ids)}"} for tc in item.tool_calls]
        )
