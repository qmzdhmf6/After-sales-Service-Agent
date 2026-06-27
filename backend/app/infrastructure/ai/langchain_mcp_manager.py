"""
LangChain MCP 管理器

使用 langchain_mcp_adapters.client.MultiServerMCPClient 替代 agents.mcp.MCPServerSse。
管理百度地图和百炼搜索两个 MCP 连接。

提供三套接口：
1. get_mcp_client()        — 全局单例，管理 MCP 生命周期
2. get_baidu_mcp_tools()   — 百度地图的 LangChain 工具列表（供 Agent 使用）
3. get_search_mcp_tools()  — 百炼搜索的 LangChain 工具列表（供 Agent 使用）
4. baidu_mcp_direct_call() — 直接调用百度 MCP 工具（供 service_station 内部使用）
"""
from langchain_mcp_adapters.client import MultiServerMCPClient
from config.settings import settings
from infrastructure.logging.logger import logger
from typing import Any, Dict

# =============================================================================
# 服务端标识名称
# =============================================================================
BAIDU_SERVER_NAME = "baidu_map"
SEARCH_SERVER_NAME = "bailian_search"

# =============================================================================
# 模块级 MCP 客户端实例
# =============================================================================
_mcp_client: MultiServerMCPClient | None = None


def get_mcp_client() -> MultiServerMCPClient:
    """
    获取全局 MCP 客户端单例。

    注意：返回的客户端需要在 lifespan 中通过 async with 进入上下文后
    才能正常使用。MCP 工具加载和直接调用都依赖活跃的会话。
    """
    global _mcp_client
    if _mcp_client is None:
        _mcp_client = MultiServerMCPClient(
            connections={
                BAIDU_SERVER_NAME: {
                    "transport": "sse",
                    "url": f"https://mcp.map.baidu.com/sse?ak={settings.BAIDUMAP_AK}",
                    "headers": {},
                    "timeout": 60,
                    "sse_read_timeout": 60 * 30,
                },
                SEARCH_SERVER_NAME: {
                    "transport": "http",
                    "url": settings.DASHSCOPE_BASE_URL,
                    "headers": {
                        "Authorization": f"Bearer {settings.AL_BAILIAN_API_KEY}"
                    },
                    "timeout": 60,
                    "sse_read_timeout": 60 * 30,
                },
            }
        )
    return _mcp_client


# =============================================================================
# MCP 工具获取（供 Agent Graph 使用）
# =============================================================================

async def get_baidu_mcp_tools():
    """
    获取百度地图 MCP 服务的 LangChain 工具列表。

    必须在 MultiServerMCPClient 上下文活跃时调用。
    返回的工具可直接传入 create_react_agent(tools=[...])。
    """
    client = get_mcp_client()
    try:
        tools = await client.get_tools(server_name=BAIDU_SERVER_NAME)
        logger.info(f"百度地图 MCP 工具加载完成: {len(tools)} 个工具")
        return tools
    except Exception as e:
        logger.error(f"加载百度地图 MCP 工具失败: {e}")
        return []


async def get_search_mcp_tools():
    """
    获取百炼搜索 MCP 服务的 LangChain 工具列表。

    必须在 MultiServerMCPClient 上下文活跃时调用。
    返回的工具可直接传入 create_react_agent(tools=[...])。
    """
    client = get_mcp_client()
    try:
        tools = await client.get_tools(server_name=SEARCH_SERVER_NAME)
        logger.info(f"百炼搜索 MCP 工具加载完成: {len(tools)} 个工具")
        return tools
    except Exception as e:
        logger.error(f"加载百炼搜索 MCP 工具失败: {e}")
        return []


# =============================================================================
# 直接 MCP 调用（供 tool 函数内部使用）
# =============================================================================

async def baidu_mcp_direct_call(tool_name: str, arguments: Dict[str, Any]):
    """
    直接调用百度地图 MCP 工具。

    用于 resolve_user_location_from_text 等工具内部，
    在不经过 Agent 工具列表的情况下直接访问 MCP 服务。

    Args:
        tool_name: MCP 工具名（如 "map_geocode", "map_ip_location"）
        arguments: 工具参数字典

    Returns:
        MCP 调用结果（通常 result.content[0].text 包含 JSON 字符串）
    """
    client = get_mcp_client()
    return await client.call_tool(
        server_name=BAIDU_SERVER_NAME,
        tool_name=tool_name,
        arguments=arguments,
    )


async def search_mcp_direct_call(tool_name: str, arguments: Dict[str, Any]):
    """
    直接调用百炼搜索 MCP 工具。

    Args:
        tool_name: MCP 工具名（如 "bailian_web_search"）
        arguments: 工具参数字典

    Returns:
        MCP 调用结果
    """
    client = get_mcp_client()
    return await client.call_tool(
        server_name=SEARCH_SERVER_NAME,
        tool_name=tool_name,
        arguments=arguments,
    )
