"""General-purpose bilingual assistant preset (weather, web_search, media, device_control).

Demonstrates declarative signals, rules, suppression gates, category vetoes,
knowledge exemptions, and context-dependent follow-up rules — completely
decoupled from any proprietary hardware or product.
"""

from __future__ import annotations

from llm_tool_router.presets.assistant_en import open_set_english_lexical_filter
from llm_tool_router.router import RouterBuilder, ToolEligibilityRouter
from llm_tool_router.semantic import SemanticLayer
from llm_tool_router.signals import SignalKind


def build_bilingual_assistant_router(
    *,
    semantic_layer: SemanticLayer | None = None,
) -> ToolEligibilityRouter:
    """Build a ready-to-use bilingual (ZH lexical + EN open-set) assistant router."""
    builder = RouterBuilder(rule_version="preset-bilingual-v1")

    # ---- Action / Query Signals ----
    builder.add_signal(
        "media_play",
        r"(播放|放一首|点一首|来一首|放歌|听歌|打开歌单|放首)",
        kind=SignalKind.ACTION,
    )
    builder.add_signal(
        "volume_control",
        r"((音量|声音).{0,6}(调大|调小|调高|调低|调到|加大|减小|静音|大一点|小一点)"
        r"|(调大|调小|调高|调低).{0,4}(音量|声音))",
        kind=SignalKind.ACTION,
    )
    builder.add_signal(
        "camera_capture",
        r"(拍张照|拍一张|拍照|拍个照|用摄像头拍|启动摄像头)",
        kind=SignalKind.ACTION,
    )
    builder.add_signal(
        "weather_topic",
        r"(天气|气温|温度|降雨|下雨|下雪|多少度|空气质量|湿度|台风|预报)",
        kind=SignalKind.ACTION,
    )
    builder.add_signal(
        "weather_query_verb",
        r"(查一下|查查|告诉我|怎么样|如何|下雨了吗|会下雨吗|多少|对比一下|明天|今天|后天|周末)",
        kind=SignalKind.ACTION,
    )
    builder.add_signal(
        "weather_life",
        r"(需要带伞|要带伞吗|冷不冷|热不热|穿外套|适合洗车|晒被子)",
        kind=SignalKind.ACTION,
    )
    builder.add_signal(
        "web_search",
        r"(网上搜|搜一下|百度一下|搜索|查新闻|今日头条|热搜|最新消息|查一下.{0,12}(股价|汇率|航班|比分))",
        kind=SignalKind.ACTION,
    )
    builder.add_signal(
        "relative_media",
        r"(再来一遍|重播|再放一遍|下一首|换一首|继续播放)",
        kind=SignalKind.ACTION,
    )
    builder.add_signal(
        "relative_volume",
        r"^(大一点|小一点|再大一点|再小一点|声音太大了|声音太小了)$",
        kind=SignalKind.ACTION,
    )

    # ---- Suppression Signals (Negative Evidence) ----
    builder.add_signal(
        "completed_or_reported",
        r"(已经.{0,4}(拍|放|调|搜|查)|昨天.{0,6}(拍|放|查)|电影里|书上说|刚才手动)",
        kind=SignalKind.SUPPRESSION,
    )
    builder.add_signal(
        "conditional_or_hypothetical",
        r"^(如果|假如|假设|要是|除非|只是测试|假装|开玩笑)",
        kind=SignalKind.SUPPRESSION,
    )
    builder.add_signal(
        "negated_action",
        r"(别|不要|不用|不需要|先别|算了别|取消).{0,10}(播放|放歌|放一首|拍照|调大|调小|音量|搜|联网|查)",
        kind=SignalKind.SUPPRESSION,
    )
    builder.add_signal(
        "knowledge_question",
        r"(原理|是什么意思|是什么|为什么|怎么工作|技巧有哪些|介绍一下)",
        kind=SignalKind.SUPPRESSION,
    )
    builder.add_signal(
        "capability_question",
        r"(你会不会|你会.{0,4}吗|你能不能(?!帮|把|给))",
        kind=SignalKind.SUPPRESSION,
    )

    # ---- Vetoes & Exemptions ----
    builder.add_signal("no_web", r"(不要联网|别联网|不用联网|离线回答)", kind=SignalKind.VETO)
    builder.add_signal("screen_brightness", r"(屏幕亮度|亮度)", kind=SignalKind.VETO)
    builder.add_signal(
        "timely_news",
        r"(今天|最新|最近).{0,6}(新闻|头条|消息)",
        kind=SignalKind.EXEMPTION,
    )

    # ---- Declarative Routing Rules ----
    builder.add_rule("media-play-v1", category="media", require_all=["media_play"], priority=80)
    builder.add_rule(
        "volume-control-v1", category="device_control", require_all=["volume_control"], priority=80
    )
    builder.add_rule(
        "camera-capture-v1", category="camera", require_all=["camera_capture"], priority=85
    )
    builder.add_rule(
        "weather-query-v1",
        category="weather",
        require_all=["weather_topic", "weather_query_verb"],
        priority=70,
    )
    builder.add_rule(
        "weather-life-v1", category="weather", require_all=["weather_life"], priority=68
    )
    builder.add_rule(
        "web-search-v1", category="web_search", require_all=["web_search"], priority=90
    )
    builder.add_rule(
        "recent-media-ref-v1",
        category="media",
        require_all=["relative_media"],
        priority=62,
        requires_context=True,
        context_categories=["media"],
    )
    builder.add_rule(
        "recent-volume-ref-v1",
        category="device_control",
        require_all=["relative_volume"],
        priority=62,
        requires_context=True,
        context_categories=["device_control"],
    )

    # ---- Vetoes & Knowledge Exemptions ----
    builder.add_category_veto("no_web", ["web_search"])
    builder.add_category_veto("screen_brightness", ["device_control"])
    builder.add_knowledge_exemption("timely_news")

    builder.with_open_set_lexical_filter(open_set_english_lexical_filter)
    if semantic_layer is not None:
        builder.with_semantic_layer(semantic_layer)

    return builder.build()
