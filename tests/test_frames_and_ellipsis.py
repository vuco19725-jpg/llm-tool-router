"""Tests for bounded TTL ToolFrameStore, active pruning, and bilingual ellipsis rescue."""

from datetime import datetime

from llm_tool_router import (
    RouteMode,
    RoutingContext,
    ToolFrameStore,
    build_bilingual_assistant_router,
    looks_like_ellipsis,
)


def test_frame_store_normalizes_time_prunes_expired_and_invalidates():
    store = ToolFrameStore(max_frames=2, ttl_seconds=60.0)
    wall = datetime(2026, 12, 15, 10, 0, 0)

    f1 = store.record("get_weather", "weather", {"day": "明天"}, now=100.0, wall_now=wall)
    assert f1.slots_dict()["day"] == "2026-12-16"

    store.record("play_music", "media", {"genre": "jazz"}, now=110.0, wall_now=wall)
    assert len(store.active_frames(now=120.0)) == 2

    # Event-driven invalidation removes playback frame immediately
    assert store.deactivate_by_tool("play_music") == 1
    assert len(store.active_frames(now=120.0)) == 1

    # TTL expiration prunes frame cleanly
    assert len(store.active_frames(now=161.0)) == 0


def test_bilingual_ellipsis_rescue_keeps_followup_on_fast_lane_with_hint():
    assert looks_like_ellipsis("那明天呢")
    assert looks_like_ellipsis("What about tomorrow?")

    store = ToolFrameStore()
    store.record("get_weather", "weather", {"city": "Shanghai"}, now=10.0)
    ctx = RoutingContext(recent_tool=store.to_recent_context(now=20.0))

    router = build_bilingual_assistant_router()
    for utterance in ("那明天呢", "What about tomorrow?"):
        d = router.route(utterance, ctx)
        assert d.mode is RouteMode.ABSTAIN
        assert d.target_lane == "fast"
        assert "frame_ellipsis_rescue" in d.reason_codes
        assert d.frame_hint is not None
        assert "get_weather" in d.frame_hint
