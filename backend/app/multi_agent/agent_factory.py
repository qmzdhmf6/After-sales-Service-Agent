from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

from infrastructure.logging.logger import logger


# =============================================================================
# 1. 技术专家智能体工具
# =============================================================================
@tool
async def consult_technical_expert(
        query: str,
) -> str:
    """
    【咨询与技术专家】处理技术咨询、设备故障、维修建议以及实时资讯（如股价、新闻、天气）。
    当用户询问：
    1. "怎么修"、"为什么坏了"、"如何操作"等技术问题。
    2. "今天股价"、"现在天气"等实时信息。
    请调用此工具。

    Args:
    query: 用户的原始问题或完整指令。
    """
    try:
        logger.info(f"[Route] 转交技术专家: {query[:30]}...")

        # 延迟导入以避免循环依赖（graph 在 lifespan 中异步初始化）
        from multi_agent.technical_agent import technical_agent_graph

        result = await technical_agent_graph.ainvoke(
            {"messages": [HumanMessage(content=query)]},
            config={"recursion_limit": 10},
        )
        # 提取最后一条 AI 消息作为最终输出
        messages = result.get("messages", [])
        final_output = ""
        for m in reversed(messages):
            if hasattr(m, "type") and m.type == "ai":
                final_output = m.content if isinstance(m.content, str) else str(m.content)
                break
        return final_output or "技术专家未返回结果"
    except Exception as e:
        return f"技术专家暂时无法回答: {str(e)}"


# =============================================================================
# 2. 全能业务智能体工具
# =============================================================================
@tool
async def query_service_station_and_navigate(
        query: str,
) -> str:
    """
        【服务站专家】处理线下服务站查询、位置查找和地图导航需求。
        当用户询问：
        1. "附近的维修点"、"找小米之家"（服务站查询）。
        2. "怎么去XX"、"导航到XX"（路径规划）。
        3. 任何涉及地理位置和线下门店的请求。
        请调用此工具。
        Args:
            query: 用户的原始问题（包含隐含的位置信息）。
    """
    try:
        logger.info(f"[Route] 转交业务专家: {query[:30]}...")

        from multi_agent.service_agent import comprehensive_service_agent_graph

        result = await comprehensive_service_agent_graph.ainvoke(
            {"messages": [HumanMessage(content=query)]},
            config={"recursion_limit": 10},
        )
        messages = result.get("messages", [])
        final_output = ""
        for m in reversed(messages):
            if hasattr(m, "type") and m.type == "ai":
                final_output = m.content if isinstance(m.content, str) else str(m.content)
                break
        return final_output or "业务专家未返回结果"
    except Exception as e:
        return f"业务专家暂时无法回答: {str(e)}"


# =============================================================================
# 3. 暴露工具列表（供 orchestrator 使用）
# =============================================================================
AGENT_TOOLS = [
    consult_technical_expert,
    query_service_station_and_navigate
]


# =============================================================================
# 测试函数（适配新的 LangGraph 架构）
# =============================================================================
async def run_technical_tool():
    """测试技术专家工具"""
    from multi_agent.technical_agent import init_technical_agent

    print("\n" + "=" * 80)
    print("测试技术专家Agent Tool")
    print("=" * 80)
    await init_technical_agent()

    test_cases = ["今天小米股价多少"]

    for query in test_cases:
        print(f"\n 查询: {query}")
        print("-" * 0)
        result = await consult_technical_expert.ainvoke({"query": query})
        print(f"回答: {result}\n")


async def run_service_tool():
    """测试业务服务工具"""
    from multi_agent.service_agent import init_service_agent

    print("\n" + "=" * 80)
    print("测试业务服务Agent Tool")
    print("=" * 80)
    await init_service_agent()

    test_cases = [
        "怎么去颐和园",
    ]

    for query in test_cases:
        print(f"\n查询: {query}")
        print("-" * 80)
        result = await query_service_station_and_navigate.ainvoke({"query": query})
        print(f"回答: {result}\n")


async def main():
    # 1. 测试技术智能体工具
    # await run_technical_tool()

    # 2. 测试全能业务智能体工具
    await run_service_tool()
    # print("\n所有测试完成！\n")


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
