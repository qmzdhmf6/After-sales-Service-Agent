"""
主调度 Agent (Orchestrator) — 智能调度专家

负责将用户请求路由到对应的子 Agent：
- consult_technical_expert → 技术专家
- query_service_station_and_navigate → 业务专家

使用 LangGraph create_react_agent 替代 openai-agents Agent。
"""
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import SystemMessage

from infrastructure.ai.openai_client import sub_model
from infrastructure.ai.prompt_loader import load_prompt
from multi_agent.agent_factory import AGENT_TOOLS


async def _build_orchestrator_graph():
    """
    构建主调度 Agent Graph。

    orchestrator 只有两个子 Agent 工具（不含 MCP 工具），
    因此不需要 MCP 上下文即可初始化。
    """
    system_prompt_str = load_prompt("orchestrator_v1")

    return create_react_agent(
        model=sub_model,
        tools=AGENT_TOOLS,
        prompt=SystemMessage(content=system_prompt_str),
    )


# 模块级占位，在 lifespan 中通过 init_orchestrator() 异步初始化
orchestrator_graph = None


async def init_orchestrator():
    """在应用启动时初始化主调度 Agent Graph。"""
    global orchestrator_graph
    orchestrator_graph = await _build_orchestrator_graph()


# =============================================================================
# 测试代码
# =============================================================================
async def run_single_test(case_name: str, input_text: str):
    from langchain_core.messages import HumanMessage
    from multi_agent.technical_agent import init_technical_agent
    from multi_agent.service_agent import init_service_agent

    print(f"\n{'=' * 80}")
    print(f"测试用例: {case_name}")
    print(f"输入: \"{input_text}\"")
    print("-" * 80)

    try:
        print("连接 MCP 服务中...")
        # 初始化所有 Agent Graph
        await init_technical_agent()
        await init_service_agent()
        await init_orchestrator()
        print("思考中...")

        # 使用流式处理
        events = orchestrator_graph.astream_events(
            {"messages": [HumanMessage(content=input_text)]},
            config={"recursion_limit": 15},
            version="v2",
        )

        async for event in events:
            kind = event.get("event")
            name = event.get("name", "")

            # 工具调用事件
            if kind == "on_tool_start":
                tool_input = event.get("data", {}).get("input", "")
                print(f"\n调用工具名:{name}--->工具参数:{tool_input}")

            elif kind == "on_tool_end":
                tool_output = event.get("data", {}).get("output", "")
                print(f"调用工具结果:{tool_output}")

        # 获取最终输出
        result = await orchestrator_graph.ainvoke(
            {"messages": [HumanMessage(content=input_text)]},
            config={"recursion_limit": 15},
        )
        messages = result.get("messages", [])
        last_agent_name = "orchestrator"
        final_output = ""
        for m in reversed(messages):
            if hasattr(m, "type") and m.type == "ai":
                final_output = m.content if isinstance(m.content, str) else str(m.content)
                break

        print(f"\n最终输出（来自 {last_agent_name}）:")
        print(f"{final_output}")

    except Exception as e:
        print(f"\n 异常原因 {e}\n")


async def main():
    print("\n" + "=" * 80)
    print("测试协调Agent (Orchestrator)")
    print("=" * 80)

    test_cases = [
        # A:咨询技术智能体
        # ("单个任务（实时问题）", "今天AI圈发生了些什么事儿"),
        # ("单个任务（技术问题）", "为什么 Windows 7 中删除文件之后，在回收站找不到呢？"),
        # ("组合任务（1.技术问题 2.资讯）", "为什么 Windows 7 中删除文件之后，在回收站找不到呢？，顺便准备看一下今天天气怎么样"),
        # ("组合任务（1.资讯 2.技术问题 ）", "先准备看一下今天天气怎么样，顺手在问一下我最近电脑总是不能开机，怎么解决?")

        # 服务站与导航智能体
        # ("单个任务（服务站查询）", "帮我找个最近的维修站"),
        # ("单个任务（POI导航）", "天安门广场都有哪些商场"),
        # ("组合任务（1.服务站 2.POI）", "帮我导航到最近的小米之家？，顺便准备看一下它附近都有哪些商场"),
        # ("组合任务（1.POI 2.服务站）", "昌平区温都水城有哪些健身房，然后再看一下附近有哪些维修站，我准备维修电脑")
    ]

    for name, inp in test_cases:
        await run_single_test(name, inp)

    print("\n所有测试完成！\n")


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
