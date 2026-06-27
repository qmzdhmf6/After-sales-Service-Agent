"""
MCP 连接管理 — 已迁移至 LangChain MultiServerMCPClient

生命周期管理现已集成到 api/main.py 的 lifespan 处理器中。
此文件保留为向后兼容的空壳重导出。
"""
from infrastructure.logging.logger import logger


async def mcp_connect():
    """
    [已废弃] MCP 连接建立。
    现在由 api/main.py lifespan 中的 async with get_mcp_client() 统一管理。
    """
    logger.debug("mcp_connect called (no-op — managed by lifespan)")


async def mcp_cleanup():
    """
    [已废弃] MCP 连接清理。
    现在由 api/main.py lifespan 中的 MultiServerMCPClient 上下文管理器自动清理。
    """
    logger.debug("mcp_cleanup called (no-op — managed by lifespan)")
