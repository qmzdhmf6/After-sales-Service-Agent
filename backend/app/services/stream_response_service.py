"""
流式响应处理服务

处理 LangGraph astream_events 事件流，转换为 SSE StreamPacket 格式。
替代原有基于 openai-agents RunResultStreaming 的实现。

事件映射：
  on_chat_model_stream + chunk.content         → ContentKind.ANSWER
  on_chat_model_stream + reasoning_content     → ContentKind.THINKING
  on_tool_start                                → ContentKind.PROCESS
"""
from collections.abc import AsyncGenerator
from typing import List

from utils.response_util import ResponseFactory
from utils.text_util import format_tool_call_html, format_agent_update_html
from schemas.response import ContentKind

# =============================================================================
# 子 Agent 工具名 → 显示名映射（用于触发 Agent 切换通知）
# =============================================================================
SUB_AGENT_TOOLS = {
    "consult_technical_expert": "资讯与技术专家",
    "query_service_station_and_navigate": "全能业务智能体",
}


async def process_stream_response(
    events_generator: AsyncGenerator,
    answer_collector: List[str] | None = None,
) -> AsyncGenerator:
    """
    处理 LangGraph astream_events 输出，转换为 SSE StreamPacket 格式。

    Args:
        events_generator: graph.astream_events() 返回的异步生成器
        answer_collector: 可选列表，用于收集最终回答文本（避免二次调用 graph）

    Yields:
        SSE 格式字符串: "data: <JSON>\n\n"
    """
    seen_tool_call_ids: set = set()

    async for event in events_generator:
        kind = event.get("event")
        name = event.get("name", "")
        data = event.get("data", {})

        # ------------------------------------------------------------------
        # 1. LLM token 流 → ANSWER 或 THINKING
        # ------------------------------------------------------------------
        if kind == "on_chat_model_stream":
            chunk = data.get("chunk")

            if chunk is None:
                continue

            # 1a. 推理内容 (QwQ / DeepSeek-R1 的思考 token)
            #     非 OpenAI 原生推理模型通常把推理内容放在 additional_kwargs 中
            reasoning = None
            if hasattr(chunk, "additional_kwargs") and chunk.additional_kwargs:
                reasoning = chunk.additional_kwargs.get("reasoning_content")
            if not reasoning and hasattr(chunk, "reasoning_content"):
                reasoning = chunk.reasoning_content

            if reasoning:
                yield "data: " + ResponseFactory.build_text(
                    str(reasoning), ContentKind.THINKING
                ).model_dump_json() + "\n\n"

            # 1b. 常规文本输出
            content = getattr(chunk, "content", "")
            if content:
                content_str = str(content)
                if answer_collector is not None:
                    answer_collector.append(content_str)
                yield "data: " + ResponseFactory.build_text(
                    content_str, ContentKind.ANSWER
                ).model_dump_json() + "\n\n"

        # ------------------------------------------------------------------
        # 2. 工具调用事件 → PROCESS
        # ------------------------------------------------------------------
        elif kind == "on_tool_start":
            tool_name = name
            run_id = event.get("run_id", "")

            # 去重：同一个工具调用可能触发多次事件
            if run_id in seen_tool_call_ids:
                continue
            seen_tool_call_ids.add(run_id)

            # 2a. 子 Agent 调用 → Agent 切换通知
            if tool_name in SUB_AGENT_TOOLS:
                agent_display_name = SUB_AGENT_TOOLS[tool_name]
                text = format_agent_update_html(agent_display_name)
                yield "data: " + ResponseFactory.build_text(
                    text, ContentKind.PROCESS
                ).model_dump_json() + "\n\n"

            # 2b. 所有工具调用 → 工具调用 HTML 卡片
            text = format_tool_call_html(tool_name)
            yield "data: " + ResponseFactory.build_text(
                text, ContentKind.PROCESS
            ).model_dump_json() + "\n\n"

    # ------------------------------------------------------------------
    # 3. 流结束信号
    # ------------------------------------------------------------------
    yield "data: " + ResponseFactory.build_finish().model_dump_json() + "\n\n"
