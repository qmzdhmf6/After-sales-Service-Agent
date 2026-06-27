from setuptools import setup, find_packages

setup(
    name="its_app",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "fastapi",
        "uvicorn",
        "python-dotenv",
        "pydantic",
        "pydantic-settings",
        # LangChain / LangGraph
        "langchain>=0.3.0",
        "langchain-openai>=0.3.0",
        "langchain-core>=0.3.0",
        "langgraph>=0.4.0",
        "langchain-mcp-adapters>=0.1.0",
        "httpx",
        "pymysql",
        "dbutils",
        "pystun3"
    ],
)
