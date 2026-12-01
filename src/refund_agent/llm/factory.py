"""Chat-model factory. Ollama locally; any OpenAI-compatible server (vLLM, llama.cpp-server) in
production. Switching is configuration only."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from refund_agent.config import Settings


def build_chat_model(settings: Settings) -> BaseChatModel:
    if settings.llm_provider == "naive":
        from refund_agent.evals.fake_models import NaiveAgentModel

        return NaiveAgentModel()
    if settings.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            temperature=settings.llm_temperature,
            seed=settings.llm_seed,
            num_ctx=settings.llm_num_ctx,
            reasoning=False,  # Qwen3: skip the thinking phase; tool calls are what we need
            keep_alive="30m",
            client_kwargs={"timeout": settings.llm_timeout_s},
        )
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        temperature=settings.llm_temperature,
        seed=settings.llm_seed,
        timeout=settings.llm_timeout_s,
        max_retries=0,  # retries are ours (bounded, traced)
    )
