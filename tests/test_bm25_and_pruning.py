"""Unit tests for zero-regex `RouterBuilder.from_tools()`, BM25 index, and MCP tool pruning."""

from llm_tool_router import (
    RouteDecision,
    RouteMode,
    RouterBuilder,
    prune_tools_by_decision,
)

SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "query_orders",
            "description": "Query SQL database orders table and count rows, 统计 订单 数据库",
            "parameters": {"type": "object", "properties": {"date": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "restart_service",
            "description": "Restart production microservice pod, 重启 服务",
            "parameters": {"type": "object", "properties": {"service": {"type": "string"}}},
        },
    },
    {
        "name": "create_ticket",
        "description": "Create support Jira ticket, 提工单 创建工单",
        "inputSchema": {"type": "object", "properties": {"title": {"type": "string"}}},
    },
]

TOOL_MAP = {
    "query_orders": "database",
    "restart_service": "ops_action",
    "create_ticket": "ticketing",
}


def test_from_tools_zero_regex_cold_start_with_suppression_gates():
    router = RouterBuilder.from_tools(
        SAMPLE_TOOLS,
        tool_to_category=TOOL_MAP,
        bm25_threshold=0.8,
    ).build()

    d_pos = router.route("Please query orders in the database")
    assert d_pos.mode is RouteMode.PLANNER
    assert "database" in d_pos.categories

    # Negation & knowledge suppression still protect cold-start BM25!
    assert router.route("Don't restart the production service").target_lane == "fast"
    assert router.route("千万别重启服务").target_lane == "fast"
    assert router.route("Explain how database replication works").target_lane == "fast"

    # Clause-scoped recovery also works on cold-start BM25 matches!
    mixed = router.route("帮我统计订单数据库，千万别重启服务")
    assert mixed.mode is RouteMode.PLANNER
    assert "database" in mixed.categories
    assert "ops_action" not in mixed.categories
    assert "clause_scoped_recovery" in mixed.reason_codes


def test_prune_tools_by_decision_narrows_mcp_schemas_and_fails_open():
    decision_narrow = RouteDecision(mode=RouteMode.PLANNER, categories=frozenset({"database"}))
    pruned = prune_tools_by_decision(SAMPLE_TOOLS, decision_narrow, TOOL_MAP)
    assert len(pruned) == 1
    assert pruned[0]["function"]["name"] == "query_orders"

    # Asymmetric fail-open: empty categories -> pass all tools safely
    decision_empty = RouteDecision(mode=RouteMode.PLANNER, categories=frozenset())
    assert len(prune_tools_by_decision(SAMPLE_TOOLS, decision_empty, TOOL_MAP)) == 3
