"""
技术专家 Agent — 处理技术咨询、设备故障、维修建议以及实时资讯

使用 LangGraph create_react_agent 替代 openai-agents Agent。
MCP 工具（百炼搜索）在 lifespan 中异步加载。
"""
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import SystemMessage

from infrastructure.ai.openai_client import sub_model
from infrastructure.tools.local.knowledge_base import query_knowledge
from infrastructure.ai.langchain_mcp_manager import get_search_mcp_tools
from infrastructure.ai.prompt_loader import load_prompt


async def _build_technical_agent_graph():
    """
    构建技术专家 Agent Graph。

    必须在 MultiServerMCPClient 上下文活跃时调用，
    因为 get_search_mcp_tools() 需要活跃的 MCP 会话。
    """
    search_tools = await get_search_mcp_tools()
    all_tools = [query_knowledge] + search_tools
    system_prompt_str = load_prompt("technical_agent")

    return create_react_agent(
        model=sub_model,
        tools=all_tools,
        prompt=SystemMessage(content=system_prompt_str),
    )


# 模块级占位，在 lifespan 中通过 init_technical_agent() 异步初始化
technical_agent_graph = None


async def init_technical_agent():
    """在应用启动时初始化技术专家 Agent Graph。"""
    global technical_agent_graph
    technical_agent_graph = await _build_technical_agent_graph()


# =============================================================================
# 测试代码
# =============================================================================
async def run_single_test(case_name: str, input_text: str):
    print(f"\n{'=' * 80}")
    print(f"测试用例: {case_name}")
    print(f"输入: \"{input_text}\"")
    print("-" * 80)

    await init_technical_agent()

    try:
        print("思考中...")
        result = await technical_agent_graph.ainvoke(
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
        # ("Case 1: 技术问题", "如何使用U盘安装Windows 7操作系统"),
        # ("Case 2: 实时问题", "今天北京的天气怎么样，出行的时候需要多穿厚衣服嘛?"),
        # ("Case 3  技术问题", "导航去昌平区温都水城"),  # 应拒绝
        # ("Case 3  技术问题", "请帮我查下一下最近的服务站有哪些"),  # 应拒绝
        # ("Case 3  技术问题", "1+1等于多少?"),  # 应拒绝
        ("Case 4  闲聊", "你好啊，我今天真的很不开心,你有什么想对我说"),  # 应拒绝
    ]

    for name, question in test_cases:
        await run_single_test(name, question)


if __name__ == "__main__":
    import asyncio
    from langchain_core.messages import HumanMessage
    asyncio.run(main())
