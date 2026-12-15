"""Core unit tests for signals, rules, suppression gates, clause recovery, and capability gate."""

from llm_tool_router import (
    CapabilityGateMode,
    RouteMode,
    RoutingContext,
    build_bilingual_assistant_router,
)


def test_direct_tool_requests_route_to_planner():
    router = build_bilingual_assistant_router()
    for text, expected_cat in (
        ("帮我查一下北京明天的天气", "weather"),
        ("播放一首轻音乐", "media"),
        ("把音量调大一点", "device_control"),
        ("帮我拍一张照片", "camera"),
        ("网上搜一下今天最新新闻", "web_search"),
    ):
        d = router.route(text)
        assert d.mode is RouteMode.PLANNER
        assert d.target_lane == "planner"
        assert expected_cat in d.categories


def test_negation_hypothetical_and_knowledge_are_suppressed_to_fast():
    router = build_bilingual_assistant_router()
    for text in (
        "别放歌了",
        "先别拍照",
        "如果现在拍照会怎么样",
        "昨天已经查过天气了",
        "拍照的成像原理是什么",
        "你会拍照吗",
        "Don't play music right now",
        "How does a camera sensor work?",
    ):
        d = router.route(text)
        assert d.target_lane == "fast", f"Expected fast for {text!r}, got {d}"


def test_clause_scoped_recovery_rescues_positive_clause_in_mixed_sentence():
    router = build_bilingual_assistant_router()
    d = router.route("播放一首轻音乐，先别联网搜索")
    assert d.mode is RouteMode.PLANNER
    assert "media" in d.categories
    assert "web_search" not in d.categories
    assert "clause_scoped_recovery" in d.reason_codes


def test_capability_gate_strict_vs_fail_open():
    router = build_bilingual_assistant_router()
    # Strict mode filters out camera when session only exposes weather
    strict_ctx = RoutingContext(
        available_categories=frozenset({"weather"}),
        has_unclassified_tools=True,
        capability_gate_mode=CapabilityGateMode.STRICT,
    )
    d_strict = router.route("帮我拍一张照片", strict_ctx)
    assert d_strict.target_lane == "fast"
    assert "capability_gate_suppressed" in d_strict.reason_codes

    # Fail-open mode bypasses gate when unclassified tools exist
    open_ctx = RoutingContext(
        available_categories=frozenset({"weather"}),
        has_unclassified_tools=True,
        capability_gate_mode=CapabilityGateMode.FAIL_OPEN,
    )
    d_open = router.route("帮我拍一张照片", open_ctx)
    assert d_open.mode is RouteMode.PLANNER
