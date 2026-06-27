# ITS 多智能体系统

基于 OpenAI Agents SDK 构建的 ITS（IT 服务）多智能体对话系统，支持智能问答、服务站查询、POI 导航、知识库管理等场景，前后端分离架构，流式 SSE 响应。

---

## 1. 项目架构

```
its_multi_agent/
├── backend/                              # Python 后端
│   ├── app/                              # 主应用 (FastAPI, :8000)
│   │   ├── api/                          # API 路由层
│   │   │   ├── main.py                   # FastAPI 工厂 + 生命周期 (MCP 连接管理)
│   │   │   └── routers.py                # 对话接口 + 会话管理接口
│   │   ├── config/                       # 配置管理 (pydantic-settings, .env)
│   │   ├── multi_agent/                  # 多智能体核心
│   │   │   ├── orchestrator_agent.py     # 主调度智能体 (任务拆解与路由)
│   │   │   ├── technical_agent.py        # 资讯与技术专家智能体
│   │   │   ├── service_agent.py          # 全能业务智能体 (服务站+导航)
│   │   │   └── agent_factory.py          # Agent Tool 注册 + 路由定义
│   │   ├── services/                     # 业务服务层
│   │   │   ├── agent_service.py          # 多 Agent 编排服务 (含自动重试)
│   │   │   ├── stream_response_service.py# 流式事件处理器
│   │   │   └── session_service.py        # 会话历史管理 (加载/裁剪/保存)
│   │   ├── infrastructure/               # 基础设施
│   │   │   ├── ai/                       # AI 客户端 & Prompt 加载器
│   │   │   ├── database/                 # MySQL 连接池 (DBUtils)
│   │   │   ├── logging/                  # 日志模块
│   │   │   └── tools/                    # Agent 工具集
│   │   │       ├── local/                # 本地工具 (服务站查询、知识库检索)
│   │   │       └── mcp/                  # MCP 远程工具 (搜索、百度地图)
│   │   ├── prompts/                      # Agent 系统提示词 (Markdown)
│   │   ├── schemas/                      # 请求/响应 Pydantic 模型
│   │   ├── repositories/                 # 数据访问层 (会话文件持久化)
│   │   ├── utils/                        # 工具函数 (响应构建、文本格式化)
│   │   └── tests/                        # 单元测试
│   ├── knowledge/                        # 知识库服务 (FastAPI, :8001)
│   │   ├── api/                          # 知识库 API 路由
│   │   ├── services/                     # 检索、查询、爬虫、文档摄入
│   │   ├── repositories/                 # 文件存储 & 向量存储
│   │   └── cli/                          # CLI 上传 & 爬虫工具
│   └── openai-agents-tutorial/           # OpenAI Agents SDK 教程示例
│       ├── 01_models/                    # 模型使用 (基础/结构化输出)
│       ├── 02_tools/                     # 工具调用
│       ├── 03_agents/                    # Agent 创建
│       ├── 04_output_items/              # 输出项处理
│       ├── 05_stream_events/             # 流式事件
│       ├── 06_mcp&multi_agent/           # MCP & 多 Agent
│       └── 07_projects/                  # 项目集成示例
│
└── front/                                # 前端
    ├── agent_web_ui/                     # 对话界面 (Vue3 + Element Plus + Vite)
    │   └── src/
    │       ├── components/               # UI 组件
    │       └── assets/styles/            # GitHub Markdown 样式
    └── knowlege_platform_ui/             # 知识平台界面 (Vue3 + Element Plus + Vite)
        └── src/
            ├── views/                    # 页面 (Chat.vue, Knowledge.vue)
            ├── api/                      # HTTP 请求封装 (Axios)
            ├── layout/                   # 布局组件
            └── router/                   # 路由配置
```

---

## 2. 核心架构：三层 Agent 体系

```
                          ┌───────────────────────┐
                          │      用  户  输  入     │
                          └───────────┬───────────┘
                                      │
                                      ▼
                     ┌────────────────────────────────┐
                     │    主调度智能体 (Orchestrator)    │
                     │    模型: 通用模型 (Qwen3-32B)     │
                     │    温度: 0  |  最大轮数: 5        │
                     │    职责: 意图识别 → 任务拆解 → 路由 │
                     └──────────┬──────────┬──────────┘
                                │          │
                    ┌───────────┘          └───────────┐
                    ▼                                  ▼
     ┌──────────────────────────┐    ┌──────────────────────────┐
     │  资讯与技术专家 Agent      │    │  全能业务 Agent            │
     │  (Technical Agent)       │    │  (Service Agent)         │
     ├──────────────────────────┤    ├──────────────────────────┤
     │ 工具:                     │    │ 工具:                     │
     │  • 知识库检索 (本地)       │    │  • 位置智能解析 (本地)      │
     │  • 联网搜索 MCP (百炼)     │    │  • 最近服务站查询 (本地)    │
     │                          │    │  • 百度地图 MCP (导航/POI) │
     ├──────────────────────────┤    ├──────────────────────────┤
     │ 擅长:                     │    │ 擅长:                     │
     │  • 技术问答 / 故障诊断      │    │  • 服务站查询              │
     │  • 实时资讯 (股价/天气)    │    │  • POI 搜索               │
     │  • 闲聊拒答               │    │  • 路径规划 / 导航          │
     └──────────────────────────┘    └──────────────────────────┘
```

### 关键设计决策

| 决策 | 说明 |
|------|------|
| **主模型 vs 子模型** | 主模型 (硅基流动) 用于 Orchestrator，子模型 (阿里百炼) 用于执行 Agent，按能力分离 |
| **Temperature = 0** | 所有 Agent 均设温度 0，禁止模型自由发挥，确保路由和回答的确定性 |
| **Max Turns = 5** | Orchestrator 最多 5 轮 CoT (思考→行动→观察)，防止无限循环 |
| **自动重试 1 次** | 出错后自动递归重试一次，第二次失败才报错 |
| **MCP 协议** | 搜索和地图能力通过 MCP SSE 协议接入，生命周期由 FastAPI lifespan 管理 |
| **会话裁剪** | 保留最近 3 轮对话 (6 条消息) + 系统指令，控制上下文长度 |

---

## 3. 数据流详解

### 3.1 请求处理流程

```
用户 Web UI (SSE)
    │  POST /api/query  { query, context: {user_id, session_id}, flag }
    ▼
FastAPI Router
    │
    ▼
MultiAgentService.process_task()
    │
    ├─ 1. 加载历史会话 (SessionService) → 裁剪到最近 3 轮
    ├─ 2. 调用 Runner.run_streamed(orchestrator_agent, input=chat_history, context=user_query)
    │      │
    │      ├─ Orchestrator 分析意图
    │      ├─ 调用 consult_technical_expert() → Technical Agent → MCP 搜索 / 知识库
    │      ├─ 调用 query_service_station_and_navigate() → Service Agent → MCP 地图
    │      └─ 汇总结果 → final_output
    │
    ├─ 3. 流式处理 (process_stream_response)
    │      ├─ 文本/推理内容 → SSE event (kind: THINKING / ANSWER)
    │      ├─ 工具调用事件 → SSE event (kind: PROCESS)
    │      └─ Agent 切换事件 → SSE event (kind: PROCESS)
    │
    ├─ 4. 保存历史 (SessionService)
    └─ 5. 失败自动重试 (flag=True 时递归一次)
```

### 3.2 SSE 事件类型

| ContentKind | 含义 | 前端渲染位置 |
|-------------|------|-------------|
| `THINKING` | 模型推理过程 (CoT) | 折叠区域 |
| `PROCESS` | 工具调用 / Agent 切换 | 折叠区域 |
| `ANSWER` | 最终文本回答 | 主聊天气泡 |

### 3.3 位置解析流程 (Service Agent)

```
用户输入 "附近的服务站"
       │
       ▼
resolve_user_location_from_text()
       │
       ├─ 包含明确地名? → 百度 Geocode API → 经纬度
       │
       ├─ 仅相对词 "附近/这里"? → STUN 获取公网 IP → 百度 IP 定位
       │                           → BD09MC → BD09LL 坐标转换
       │
       └─ 均失败 → 兜底: 北京天安门 (39.9042, 116.4074)
       │
       ▼
query_nearest_repair_shops_by_coords(lat, lng)
       │
       ├─ MySQL Haversine 公式计算球面距离
       └─ 返回最近 N 家维修站 (含地址/电话/评分/服务品牌)
```

---

## 4. 外部依赖

| 服务 | 用途 | 配置项 |
|------|------|--------|
| **硅基流动** | 主模型 API (推理型) | `SF_API_KEY`, `SF_BASE_URL` |
| **阿里百炼** | 子模型 API (通用型) | `AL_BAILIAN_API_KEY`, `AL_BAILIAN_BASE_URL` |
| **通义千问 DashScope** | 联网搜索 MCP | `DASHSCOPE_BASE_URL`, `DASHSCOPE_API_KEY` |
| **百度地图 MCP** | Geocode / IP定位 / POI / 导航 | `BAIDUMAP_AK` |
| **MySQL** | 维修站数据存储 | `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_DATABASE` 等 |

---

## 5. 本地运行

### 环境要求

- Python 3.10+
- Node.js 18+
- MySQL 8.0+
- 配置 `.env` 文件于 `backend/app/.env`

### .env 配置示例

```env
# 硅基流动
SF_API_KEY=sk-xxxxxxxxxxxx
SF_BASE_URL=https://api.siliconflow.cn/v1

# 阿里百炼
AL_BAILIAN_API_KEY=sk-xxxxxxxxxxxx
AL_BAILIAN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

# 模型
MAIN_MODEL_NAME=Qwen/Qwen3-32B
SUB_MODEL_NAME=qwen3-max

# 百度地图
BAIDUMAP_AK=xxxxxxxxxxxx

# 通义千问搜索
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/sse/v1
DASHSCOPE_API_KEY=sk-xxxxxxxxxxxx

# MySQL
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=xxxxxxxx
MYSQL_DATABASE=its_db
```

### 启动后端

```bash
# 主应用 (端口 8000)
cd backend/app
python api/main.py

# 知识库服务 (端口 8001)
cd backend/knowledge
python api/main.py
```

### 启动前端

```bash
# 对话界面
cd front/agent_web_ui
npm install
npm run dev

# 知识平台界面
cd front/knowlege_platform_ui
npm install
npm run dev
```

---

## 6. 项目特色

1. **OpenAI Agents SDK 原生集成** — 充分利用 SDK 的 Agent、Runner、MCP、流式事件等能力
2. **MCP 协议** — 联网搜索和地图能力通过 MCP SSE 远程工具接入，与 Agent 无缝配合
3. **双模型策略** — 推理模型负责拆解，通用模型负责执行，按能力分离降低成本
4. **流式 SSE** — 推理过程、工具调用、Agent 切换全程可见，用户体验透明
5. **会话记忆** — 文件持久化 + 智能裁剪，支持多轮对话上下文
6. **自动重试** — 异常自动递归重试，提升系统鲁棒性
7. **坐标系适配** — 百度墨卡托→经纬度转换，IP 定位→Geocode 多级降级策略
8. **Haversine 空间查询** — MySQL 球面距离计算，精准匹配最近服务站
9. **黑名单机制** — 相对位置词 ("附近"/"这里") 拦截，避免 Geocode 解析到城市中心点
