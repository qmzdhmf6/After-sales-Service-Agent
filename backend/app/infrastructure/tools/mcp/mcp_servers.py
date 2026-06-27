"""
MCP 服务端定义 — 已迁移至 langchain_mcp_adapters

向后兼容重导出。MCP 生命周期管理现在由 MultiServerMCPClient 统一管理。
"""
import asyncio
import json
from typing import Dict, Any

from infrastructure.ai.langchain_mcp_manager import (
    get_mcp_client,
    get_baidu_mcp_tools,
    get_search_mcp_tools,
    baidu_mcp_direct_call,
    search_mcp_direct_call,
)

# 向后兼容别名（旧代码可能引用）
search_mcp_client = None   # 不再使用 MCPServerSse，改用 get_mcp_client()
baidu_mcp_client = None    # 不再使用 MCPServerSse，改用 get_mcp_client()


# ==============================================================================
# 测试函数 — 适配新的 MultiServerMCPClient
# ==============================================================================
async def run_mcp_call(
        server_name: str,
        tool_name: str,
        tool_args: Dict[str, Any]
):
    """
    执行流程：列出所有工具(看参数) -> 调用指定工具 -> 打印结果
    适配 langchain_mcp_adapters 的 MultiServerMCPClient。
    """
    server_display = {"baidu_map": "百度地图", "bailian_search": "通用联网搜索"}.get(server_name, server_name)
    print(f"\n{'=' * 60}")
    print(f" [测试启动] 服务: {server_display}")
    print(f"{'=' * 60}")

    try:
        client = get_mcp_client()

        # --- 1. 列出工具 ---
        print(f"\n [列表] 正在获取工具列表及参数定义...")
        tools_list = await client.get_tools(server_name=server_name)

        if tools_list:
            print(f"   发现 {len(tools_list)} 个工具：")
            for i, tool in enumerate(tools_list, 1):
                print(f"\n    [{i}] 工具名: {tool.name}")
                print(f"       描述: {tool.description}")
                if hasattr(tool, 'args_schema') and tool.args_schema:
                    print(f"       参数定义 (Schema):")
                    print(json.dumps(tool.args_schema.schema() if hasattr(tool.args_schema, 'schema') else {}, indent=2, ensure_ascii=False))
        else:
            print("    未获取到工具列表")

        print(f"\n{'-' * 40}")

        # --- 2. 调用工具 ---
        print(f"    发送参数: {json.dumps(tool_args, ensure_ascii=False)}")
        result = await client.call_tool(
            server_name=server_name,
            tool_name=tool_name,
            arguments=tool_args,
        )
        print(f"\n [响应] 服务器返回结果:")

        for content in result.content:
            if hasattr(content, 'text'):
                json_res = content.text
                print(json_res)
            else:
                print(f" [Non-Text]: {content}")

    except Exception as e:
        print(f"\n [异常] 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()

    print(f" {server_display} 测试结束\n")


async def test_bailian_search():
    """测试百炼搜索"""
    await run_mcp_call(
        server_name="bailian_search",
        tool_name="bailian_web_search",
        tool_args={"query": "小米公司今天的股价如何?"}
    )


async def test_baidu_map():
    """测试百度地图"""
    await run_mcp_call(
            server_name="baidu_map",
            tool_name="map_uri",
            tool_args={"service": "direction"}
        )


async def main():
    # await test_bailian_search()
    await test_baidu_map()


if __name__ == '__main__':
    asyncio.run(main())
