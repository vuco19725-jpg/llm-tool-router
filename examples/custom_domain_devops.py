"""Example: Defining a completely custom domain (DevOps / SQL / Ticketing) with RouterBuilder.

Demonstrates that llm-tool-router has ZERO coupling to voice-assistant tools —
the exact same gate chain, negation suppression, and clause recovery work on any
enterprise or MCP toolset.
"""

from __future__ import annotations

from llm_tool_router import RouterBuilder, SignalKind


def build_ops_router():
    return (
        RouterBuilder(rule_version="ops-custom-v1")
        # 1. Domain-specific action signals
        .add_signal(
            "sql_query",
            r"(查一下表|跑个\s*sql|select\s+|统计.*订单|query.*db|count.*rows)",
        )
        .add_signal("service_restart", r"(重启.*服务|restart.*service|reboot.*pod|滚动发布)")
        .add_signal("ticket_create", r"(提个工单|建个工单|create.*ticket|open.*jira)")
        # 2. Constructive suppression signals (domain-agnostic negative evidence)
        .add_signal(
            "negated_action",
            r"(别|不要|先别|千万别|don'?t|do not|never).{0,10}(重启|restart|跑|提工单|create)",
            kind=SignalKind.SUPPRESSION,
        )
        .add_signal(
            "knowledge_question",
            r"(原理|是什么|怎么工作|how does|what is|explain)",
            kind=SignalKind.SUPPRESSION,
        )
        # 3. Map signals to your own custom categories
        .add_rule("sql-v1", category="database", require_all=["sql_query"], priority=80)
        .add_rule(
            "ops-restart-v1",
            category="ops_action",
            require_all=["service_restart"],
            priority=90,
        )
        .add_rule("ticket-v1", category="ticketing", require_all=["ticket_create"], priority=75)
        .build()
    )


def main() -> None:
    router = build_ops_router()
    samples = [
        "帮我统计一下昨天的失败订单数",
        "千万别重启生产服务",
        "MySQL 主从复制的原理是什么？",
        "帮我提个工单，先别重启订单服务",
        "Don't restart the payment service right now",
    ]
    for text in samples:
        d = router.route(text)
        print(
            f"Text: {text}\n"
            f"  -> lane={d.target_lane} categories={sorted(d.categories)} "
            f"reasons={d.reason_codes} ({d.latency_ms:.3f}ms)"
        )


if __name__ == "__main__":
    main()
