"""
消息格式转换工具

项目内部使用 List[Dict[str, Any]] 格式存储对话历史（session_service）,
LangChain/LangGraph 使用 List[BaseMessage] 格式。
此模块提供两种格式之间的双向转换。
"""
from typing import List, Dict, Any
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage,
    BaseMessage,
)


def dict_list_to_messages(dicts: List[Dict[str, Any]]) -> List[BaseMessage]:
    """
    将项目内部格式的对话历史转换为 LangChain 消息对象列表。

    Args:
        dicts: [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}, ...]

    Returns:
        [HumanMessage(...), AIMessage(...), SystemMessage(...), ...]
    """
    role_map = {
        "user": HumanMessage,
        "assistant": AIMessage,
        "system": SystemMessage,
    }
    result = []
    for d in dicts:
        role = d.get("role", "user")
        content = d.get("content", "")
        cls = role_map.get(role, HumanMessage)
        result.append(cls(content=content))
    return result


def messages_to_dict_list(messages: List[BaseMessage]) -> List[Dict[str, Any]]:
    """
    将 LangChain 消息对象列表转换回项目内部格式。

    Args:
        messages: [HumanMessage(...), AIMessage(...), ...]

    Returns:
        [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}, ...]
    """
    role_map = {
        "human": "user",
        "ai": "assistant",
        "system": "system",
    }
    result = []
    for m in messages:
        role = role_map.get(m.type, "user")
        content = m.content if isinstance(m.content, str) else str(m.content)
        result.append({"role": role, "content": content})
    return result
