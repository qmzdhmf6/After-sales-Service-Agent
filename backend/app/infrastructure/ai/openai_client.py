"""
LLM 模型层 — 已迁移至 LangChain

向后兼容重导出：其他文件仍可通过 from infrastructure.ai.openai_client import sub_model
获取模型实例（现在是 ChatOpenAI 而非 OpenAIChatCompletionsModel）。
"""
from infrastructure.ai.langchain_client import (
    main_langchain_model as main_model,
    sub_langchain_model as sub_model,
)

# 旧代码中可能引用的别名（保留以支持渐进式迁移）
main_model_client = main_model
sub_model_client = sub_model
