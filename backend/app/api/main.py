import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from api.routers import router
from infrastructure.logging.logger import logger
from infrastructure.ai.langchain_mcp_manager import get_mcp_client
from multi_agent.technical_agent import init_technical_agent
from multi_agent.service_agent import init_service_agent
from multi_agent.orchestrator_agent import init_orchestrator


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI 应用生命周期管理

    - 启动时：创建 MCP 客户端 → 初始化 Agent Graph
    - 关闭时：清理 MCP 连接
    """
    logger.info("应用启动，建立 MCP 连接并初始化 Agent Graph...")

    # 1. 创建 MCP 客户端（0.3.0 不需要 async with，内部自动管理会话）
    mcp_client = get_mcp_client()
    logger.info("MCP 客户端已创建")

    # 2. 初始化 Agent Graph（MCP 工具在首次调用时懒加载）
    try:
        await init_technical_agent()
        logger.info("技术专家 Agent 初始化完成")
    except Exception as e:
        logger.error(f"技术专家 Agent 初始化失败: {e}")

    try:
        await init_service_agent()
        logger.info("全能业务 Agent 初始化完成")
    except Exception as e:
        logger.error(f"全能业务 Agent 初始化失败: {e}")

    try:
        await init_orchestrator()
        logger.info("主调度 Agent 初始化完成")
    except Exception as e:
        logger.error(f"主调度 Agent 初始化失败: {e}")

    logger.info("所有 Agent Graph 初始化完成，应用就绪")

    yield  # 应用运行期间

    # 应用关闭，清理 MCP 连接
    logger.info("应用关闭，清理 MCP 连接...")
    try:
        if hasattr(mcp_client, 'close'):
            await mcp_client.close()
    except Exception as e:
        logger.warning(f"MCP 清理时出现非致命错误: {e}")
    logger.info("MCP 连接已清理")


def create_fast_api() -> FastAPI:
    """创建 FastAPI 应用实例"""
    app = FastAPI(title="ITS API", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router=router)

    return app


if __name__ == '__main__':
    print("1.准备启动Web服务器")
    try:
        uvicorn.run(app=create_fast_api(), host="127.0.0.1", port=8000)
        logger.info("2.启动Web服务器成功...")
    except KeyboardInterrupt as e:
        logger.error(f"2.启动Web服务器失败: {str(e)}")
