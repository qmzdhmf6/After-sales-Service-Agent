"""
全能业务 Agent — 处理线下服务站查询、位置查找和地图导航

使用 LangGraph create_react_agent 替代 openai-agents Agent。
MCP 工具（百度地图）在 lifespan 中异步加载。
"""
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import SystemMessage

from infrastructure.ai.openai_client import sub_model
from infrastructure.tools.local.service_station import (
    resolve_user_location_from_text,
    query_nearest_repair_shops_by_coords
)
from infrastructure.ai.langchain_mcp_manager import get_baidu_mcp_tools
from infrastructure.ai.prompt_loader import load_prompt


async def _build_service_agent_graph():
    """
    构建全能业务 Agent Graph。

    必须在 MultiServerMCPClient 上下文活跃时调用，
    因为 get_baidu_mcp_tools() 需要活跃的 MCP 会话。
    """
    baidu_tools = await get_baidu_mcp_tools()
    all_tools = [
        resolve_user_location_from_text,
        query_nearest_repair_shops_by_coords,
    ] + baidu_tools

    system_prompt_str = load_prompt("comprehensive_service_agent")

    # max_tokens=2048 通过 bind 注入
    constrained_model = sub_model.bind(max_tokens=2048)

    return create_react_agent(
        model=constrained_model,
        tools=all_tools,
        prompt=SystemMessage(content=system_prompt_str),
    )


# 模块级占位，在 lifespan 中通过 init_service_agent() 异步初始化
comprehensive_service_agent_graph = None


async def init_service_agent():
    """在应用启动时初始化全能业务 Agent Graph。"""
    global comprehensive_service_agent_graph
    comprehensive_service_agent_graph = await _build_service_agent_graph()


# =============================================================================
# 测试代码
# =============================================================================
async def run_single_test(case_name: str, input_text: str):
    print(f"\n{'=' * 80}")
    print(f"测试用例: {case_name}")
    print(f"输入: \"{input_text}\"")
    print("-" * 80)

    await init_service_agent()

    try:
        print("思考中...")
        # 使用流式处理
        events = comprehensive_service_agent_graph.astream_events(
            {"messages": [HumanMessage(content=input_text)]},
            config={"recursion_limit": 10},
            version="v2",
        )

        async for event in events:
            kind = event.get("event")
            if kind == "on_tool_start":
                tool_name = event.get("name", "")
                tool_input = event.get("data", {}).get("input", "")
                print(f"\n调用工具名:{tool_name}--->工具参数:{tool_input}")
            elif kind == "on_tool_end":
                tool_output = event.get("data", {}).get("output", "")
                print(f"调用工具结果:{tool_output}")

        # 获取最终输出
        result = await comprehensive_service_agent_graph.ainvoke(
            {"messages": [HumanMessage(content=input_text)]},
            config={"recursion_limit": 10},
        )
        messages = result.get("messages", [])
        final_output = ""
        for m in reversed(messages):
            if hasattr(m, "type") and m.type == "ai":
                final_output = m.content if isinstance(m.content, str) else str(m.content)
                break
        print(f"\n\nAgent的最终输出: {final_output}")
    except Exception as e:
        print(f"\n Error: {e}\n")


async def main():
    test_cases = [
        # ("Case 1服务站 - 起点不明确 终点明确", "我想去小米之家修电脑"),
        # ("Case 1服务站 - 起点不明确 终点明确", "我想去最近的服务站"),
        # ("Case 2服务站 - 起点不明确 终点明确", "我想去联想thinkpad电脑售后维修服务中心"),
        # ("Case 3服务站 - 起点 终点明确", "从昌平区回龙观到联想thinkpad电脑售后维修服务中心如何走"),
        # ("Case 4服务站 - 起点不明确 终点不明确 ", "附近有官方维修点吗？"),
        # ("Case 5普通 POI - 起点不明确 终点明确", "怎么去天安门广场？"),
        # ("Case 5普通 POI - 起点不明确 终点明确", "安门广场都有哪些商场？"),
        # ("Case 6普通 POI - 起点不明确 终点明确", "昌平区温都水城怎么走？"),
        # ("Case 6普通 POI - 起点不明确 终点明确", "附近有哪些商场?"),
        # ("Case 7普通 POI - 起点 终点都明确", "从昌平区回龙观到天安门广场怎么走"),
        # ("Case 7技术问题", "电脑蓝屏了怎么办？"),  # 应拒绝
        ("Case 8闲聊", "你好啊"),  # 应拒绝
    ]

    for name, question in test_cases:
        await run_single_test(name, question)


if __name__ == "__main__":
    import asyncio
    from langchain_core.messages import HumanMessage
    asyncio.run(main())
