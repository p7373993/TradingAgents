from tradingagents.graph.trading_graph import TradingAgentsGraph


def test_openai_codex_receives_openai_reasoning_effort():
    graph = TradingAgentsGraph.__new__(TradingAgentsGraph)
    graph.config = {
        "llm_provider": "openai-codex",
        "openai_reasoning_effort": "medium",
    }

    assert graph._get_provider_kwargs() == {"reasoning_effort": "medium"}
