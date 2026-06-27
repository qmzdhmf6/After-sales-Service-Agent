import re
from collections.abc import AsyncGenerator

import multi_agent.orchestrator_agent as orch_mod
from schemas.request import ChatMessageRequest
from services.session_service import session_service
from services.stream_response_service import process_stream_response
from utils.response_util import ResponseFactory
from utils.message_util import dict_list_to_messages
from infrastructure.logging.logger import logger
import traceback
from schemas.response import ContentKind


class MultiAgentService:
    """
    多智能体业务服务类

    使用 LangGraph orchestrator graph 替代 openai-agents Runner。
    """

    @classmethod
    async def process_task(cls, request: ChatMessageRequest, flag: bool) -> AsyncGenerator:
        """
        多智能体处理任务入口

        Args:
            request: 请求上下文
            flag: 是否允许自动重试

        Returns:
            AsyncGenerator：异步生成器对象
        """
        try:
            # 1. 获取请求上下文的信息
            user_id = request.context.user_id
            session_id = request.context.session_id
            user_query = request.query

            # 2. 准备历史对话
            chat_history = session_service.prepare_history(user_id, session_id, user_query)

            # 3. 转换为 LangChain 消息格式
            messages = dict_list_to_messages(chat_history)

            # 4. 运行 Orchestrator Graph（流式）
            #    recursion_limit=15 对应旧 max_turns=5（每轮 LLM+Tool≈3步）
            events_generator = orch_mod.orchestrator_graph.astream_events(
                {"messages": messages},
                config={"recursion_limit": 15},
                version="v2",
            )

            # 5. 处理流式事件 → SSE，同时累积最终回答文本
            answer_collector: list[str] = []

            async for chunk in process_stream_response(
                events_generator,
                answer_collector=answer_collector,
            ):
                yield chunk

            # 6. 从流式事件中获取最终回答（不再二次调用 ainvoke）
            agent_result = "".join(answer_collector)
            format_agent_result = re.sub(r'\n+', '\n', agent_result) if agent_result else ""

            # 7. 存储历史对话
            chat_history.append({"role": "assistant", "content": format_agent_result})
            session_service.save_history(user_id, session_id, chat_history)

        except Exception as e:
            # 记录错误日志
            logger.error(f"AgentService.process_query执行出错: {str(e)}")
            logger.debug(f"异常详情: {traceback.format_exc()}")

            text = f"❌ 系统错误: {str(e)}"
            yield "data: " + ResponseFactory.build_text(
                text, ContentKind.PROCESS
            ).model_dump_json() + "\n\n"

            # 如果允许重试，则启动重试流程
            if flag:
                text = f"🔄 正在尝试自动重试..."
                yield "data: " + ResponseFactory.build_text(
                    text, ContentKind.PROCESS
                ).model_dump_json() + "\n\n"

                # 递归调用进行重试
                async for item in MultiAgentService.process_task(request, flag=False):
                    yield item
