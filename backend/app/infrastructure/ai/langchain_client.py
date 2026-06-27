"""
LangChain LLM 客户端层

使用 ChatOpenAI 对接硅基流动和阿里百炼的 OpenAI 兼容 API。
替代原有的 openai.AsyncOpenAI + agents.OpenAIChatCompletionsModel。
"""
from langchain_openai import ChatOpenAI
from config.settings import settings


# =============================================================================
# 硅基流动 - 主模型 (Qwen/Qwen3-32B)
# =============================================================================
main_langchain_model = ChatOpenAI(
    model=settings.MAIN_MODEL_NAME,
    base_url=settings.SF_BASE_URL,
    api_key=settings.SF_API_KEY,
    temperature=0,
    streaming=True,
)

# =============================================================================
# 阿里百炼 - 子模型 (qwen3-max)
# =============================================================================
sub_langchain_model = ChatOpenAI(
    model=settings.SUB_MODEL_NAME,
    base_url=settings.AL_BAILIAN_BASE_URL,
    api_key=settings.AL_BAILIAN_API_KEY,
    temperature=0,
    streaming=True,
)
