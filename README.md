# ShopGuard 智能电商售后多智能体平台

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-SSE%20Async-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent%20%2B%20HITL-1C3C3C)
![Milvus](https://img.shields.io/badge/Milvus-3.0%20Hybrid%20RAG-00A1EA)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%20Checkpointer-4169E1?logo=postgresql&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-Lock%20%2B%20Stream-DC382D?logo=redis&logoColor=white)
![RAGAS](https://img.shields.io/badge/RAGAS-0.4.4%20Eval-0F766E)
![License](https://img.shields.io/badge/License-MIT-green)

面向电商售后政策咨询、订单物流核查与客诉工单处理的企业级多 Agent 协作平台。项目基于 **FastAPI + LangGraph + Milvus + PostgreSQL + Redis + MCP** 构建，完整实现了多智能体动态路由、多轮业务上下文恢复、读写分离与人工二次确认（Human-in-the-loop）、真实多 PDF 父子分块混合检索、分布式会话并发锁、Outbox 异步工单闭环以及 **RAGAS 0.4.4** 离线自动化评测。

---

## 核心架构

```mermaid
flowchart LR
    UI["Web 工作台 (SSE + HITL 确认)"] --> API["FastAPI /chat"]
    API --> LOCK["Redis 分布式会话锁 (SET NX PX + Lua 解锁)"]
    LOCK --> GRAPH["LangGraph 主图 (Command 路由)"]

    GRAPH -->|"安全护栏"| HANDOFF["human_handoff (高危人工交接摘要)"]
    GRAPH -->|"规则直返"| END1["greeting -> END (0 LLM)"]
    GRAPH -->|"闲聊子图"| CHAT["chitchat (连续轮次熔断 MAX=2)"]
    GRAPH -->|"只读 ReAct 子图"| ADV["after_sales_advisor (agent <-> tools <=3轮)"]
    GRAPH -->|"查单"| ORD["order_agent"]
    GRAPH -->|"写入护栏"| HITL["support_agent (interrupt -> 人工确认)"]

    ADV --> MCP["stdio MCP Server (lookup_order / create_ticket)"]
    ORD --> MCP
    HITL -->|"Command(resume)"| MCP

    ADV --> RAG["Hybrid Retriever (Dense + BM25 + RRF / Rerank)"]
    RAG --> MILVUS["Milvus 3.0 (子块双向量)"]
    RAG --> PG["PostgreSQL 16 (parent_chunks / checkpoints / orders / tickets)"]
    MCP --> PG
    PG -->|"Outbox 轮询"| STREAM["Redis Stream (消费者组 + Pending 重试)"]
    STREAM --> INBOX["本地收件箱 (幂等落库)"]
```

---

## 核心技术亮点

### 1. 多智能体编排、三层意图路由与上下文恢复
- **6 级防御式意图路由**（`app/agents/intent_router.py`）：`高危安全/12315/起火冒烟`（最高优先级，绝不被取消词截胡） → `寒暄规则直返`（0 模型调用直接 `Command(goto=END)`） → `否定/取消工单拦截` → `明确建单与待补单号` → `Pydantic with_structured_output(RouteResult)` 大模型结构化分类（带规则降级）。
- **多轮业务上下文防丢失**（`app/agents/schemas.py`、`app/agents/orchestrator.py`）：在 `ShopGuardState` 中维护 `active_workflow`、`last_business_workflow`（穿插寒暄/闲聊时不覆盖）与结构化 `order`，结合最近 6 条过滤掉内部工具消息的有效对话历史完成指代消解。
- **连续闲聊次数熔断**（`app/agents/chitchat.py`）：独立闲聊子图通过 `chitchat_count` 统计连续轮次，达到上限（默认 2 次）自动熔断返回业务引导语，切回业务分支后计数自动清零。

### 2. 读写分离安全架构、MCP 工具解耦与 HITL 人工二次确认
- **读写分离**：只读查询（订单查询 + 条款检索）交由显式 LangGraph **ReAct 子图**（`agent ↔ tools`，受 `MAX_TOOL_ROUNDS=3` 与 `recursion_limit=10` 双重防死循环保护）自主多步联动；写库工具（创建工单）不暴露给自由 ReAct 循环。
- **Human-in-the-loop 二次确认**：写入工单前通过 LangGraph 原生 **`interrupt()` + `Command(resume=...)`** 挂起图执行并持久化草稿，前端弹出「确认提交 / 取消」操作按钮（也支持自然语言回复确认或切换话题自动静默清理），所有写库副作用严格置于 `interrupt()` 之后保证断点重入幂等。
- **stdio MCP 协议**：通过独立子进程 MCP 服务端（`app/agents/tools.py`）与客户端会话（`app/infra/mcp_client.py`）解耦业务工具与编排引擎。

### 3. 真实多 PDF 知识库、父子分块与混合检索重排
- **真实长文档语料**（`data/raw/kb/`，共 4 份 PDF、23 页、2.2 万+字）：
  - 《ShopGuard 电商平台售后服务与三包退换货规范手册》
  - 《网络购买商品七日无理由退货暂行办法》（市场监管总局令第 31 号）
  - 《中华人民共和国消费者权益保护法实施条例》（国务院令第 778 号）
  - 《快递市场管理办法》（交通运输部令 2023 年第 22 号）
- **结构化父子分块**（`app/rag/pipeline.py`）：`pypdf` 逐页解析并追踪页码锚点 → Markdown 标题切父块（超长法规章节自动按“第 X 条”边界聚合成 ≤1150 字父块，共 **52 父块**存入 PostgreSQL `parent_chunks`） → `RecursiveCharacterTextSplitter(320, overlap=50)` 递归切分并拼接文档与章节上下文（共 **102 子块**存入 Milvus）。
- **四路混合检索与降级**（`app/rag/retriever.py`、`app/rag/fusion.py`）：支持 `bm25` / `dense` / `hybrid_rrf`（手写 RRF, `k=60`） / `hybrid_rerank`（Milvus 服务端 Ali `qwen3-vl-rerank` Cross-Encoder 重排，异常自动降级 RRF）与 `category` 标量过滤，回查 PostgreSQL 父块后严格恢复重排相关性顺序。

### 4. 高并发控制、防重写入与异步通知闭环
- **按 `thread_id` 的 Redis 分布式会话锁**（`app/infra/lock.py`）：使用 `SET sg:lock:thread:{id} <uuid> NX PX 120000` + **Lua 脚本原子校验释放**（Redis 异常自动降级至进程内分片锁），保障同一会话串行状态安全、跨会话完全并行。
- **PostgreSQL 部分唯一索引防重**（`app/infra/database.py`、`app/modules/ticket/repository.py`）：对 `tickets(order_id) WHERE status='待处理'` 建立部分唯一索引，单条 `INSERT ... SELECT ... WHERE buyer=%s ON CONFLICT DO NOTHING RETURNING id` 原子完成归属校验与并发防重。
- **Outbox + Redis Stream 异步投递**（`app/infra/notify.py`）：工单入库标记 `published=false`，后台中继推送至 Redis Stream，消费者组重启优先重读 Pending List (`"0"`) 补偿未确认消息，配合下游 `inbox` 主键幂等落库实现至少一次可靠投递。
- **Checkpointer 断连自愈**（`app/infra/checkpointer.py`）：对 `aget_state` 实施指数退避重试，自动恢复数据库重启后的瞬时坏连接。

---

## 离线评测与消融实验结果

基于 4 份 PDF 构建 50 题电商售后评测集（`evaluation/dataset_50.json`，含 46 道库内题 + 4 道库外拒答题），实测结果如下：

### 1. 46 题 × 4 种检索策略 × TopK 消融对比（`evaluation/benchmark_retrieval.py`）

| TopK | 检索策略 | Hit@1 | Hit@K | MRR | 关键词覆盖率 | 平均检索耗时 |
|---:|---|---:|---:|---:|---:|---:|
| 2 | BM25 稀疏检索 | 78.26% | 91.30% | 0.8478 | 90.94% | 48.7 ms |
| 2 | Dense 稠密检索 | 84.78% | 91.30% | 0.8804 | 90.94% | 284.4 ms |
| 2 | Hybrid + RRF | **91.30%** | **95.65%** | **0.9348** | 94.57% | 236.1 ms |
| 2 | Hybrid + Cross-Encoder Rerank | **91.30%** | **95.65%** | **0.9348** | **95.29%** | 960.4 ms |
| 3 | BM25 稀疏检索 | 78.26% | 95.65% | 0.8623 | 94.57% | **20.4 ms** |
| 3 | Dense 稠密检索 | 84.78% | 91.30% | 0.8804 | 90.94% | 240.3 ms |
| **3** | **Hybrid + RRF** | **91.30%** | **95.65%** | **0.9348** | 94.57% | **244.2 ms** |
| **3** | **Hybrid + Cross-Encoder Rerank** | **91.30%** | **95.65%** | **0.9348** | **95.29%** | 1046.8 ms |
| 5 | Dense 稠密检索 | 84.78% | 95.65% | 0.8902 | 95.29% | 287.3 ms |
| 5 | Hybrid + RRF / Rerank | 91.30% | 95.65% | 0.9348 | 95.29% | 260.4 / 970.0 ms |

> **关键发现**：混合检索 + RRF 较纯 BM25 将 Hit@1 提升 **+13.04pp**，较纯向量将 Hit@1 提升 **+6.52pp**、MRR 达 **0.9348**；且在 `TopK=3` 时已达召回饱和，兼顾精度与 Token 成本；Cross-Encoder 重排可进一步提升关键词覆盖率，线上可通过 `ENABLE_RERANK` 按延迟预算灵活开关。

### 2. 官方 RAGAS 0.4.4 全量评测（`evaluation/run_ragas.py`）

配置：`mode=hybrid_rerank`，`TopK=3`，回答模型 `qwen4-max`，裁判模型 `qwen3.7-plus`，Embedding 本地 Ollama `qwen3-embedding:0.6b`（46/46 全部有效完成）：

| 评测指标 | 均值（46 题） |
|---|---:|
| **Context Recall（上下文召回率）** | **0.9819** |
| **Context Precision（上下文精确度）** | **0.9855** |
| **Faithfulness（忠实度）** | **0.9109** |
| **Answer Relevancy（回答相关性）** | **0.7693** |

---

## 项目目录结构

```text
ShopGuard/
├── app/
│   ├── main.py                     # FastAPI 应用入口与 lifespan 生命周期编排
│   ├── core/                       # config.py (Pydantic Settings) / llm.py (百炼 & Ollama 统一工厂)
│   ├── common/                     # session.py (会话线程隔离)
│   ├── infra/                      # database.py / checkpointer.py / lock.py / mcp_client.py / notify.py
│   ├── agents/                     # schemas.py / intent_router.py / orchestrator.py / chitchat.py / after_sales_advisor.py / tools.py
│   ├── rag/                        # models.py / pipeline.py / fusion.py / retriever.py / repository.py
│   └── modules/                    # chat / chat_thread / order / ticket 业务模块
├── data/raw/kb/                    # 4 份真实售后手册与电商法规 PDF
├── deploy/milvus/                  # user.yaml.example (Milvus 服务端重排配置模板)
├── docs/                           # 项目源码深度解析与技术原理教程
├── evaluation/                     # dataset_50.json / benchmark_retrieval.py / run_ragas.py / reports/
├── frontend/index.html             # 轻量流式工作台（支持 HITL 二次确认与 PDF 页码依据展示）
├── scripts/                        # ingest_rag.py / check.py (全链路回归与并发测试)
├── compose.yaml                    # 完全独立的 7 容器 Docker Compose 编排
└── Dockerfile
```

---

## 快速启动（完全独立 Docker Compose 部署）

### 1. 准备本地 Embedding 模型与配置文件

1. 安装并启动 [Ollama](https://ollama.com/)，拉取本地向量模型（免费、低显存）：
   ```bash
   ollama pull qwen3-embedding:0.6b
   ```
2. 复制配置模板并填入你的密钥（若需纯本地运行，可将 `.env` 中 `LLM_PROVIDER` 改为 `ollama` 并拉取本地对话模型）：
   ```bash
   cp .env.example .env
   cp deploy/milvus/user.yaml.example deploy/milvus/user.yaml
   ```

### 2. 一键启动独立 7 容器栈

```bash
docker compose up -d --build --wait
```
Windows 用户也可以直接双击根目录下的 `启动ShopGuard.cmd` 启动、`停止ShopGuard.cmd` 停止。

| 服务 | 访问地址 / 端口 | 说明 |
|---|---|---|
| **售后工作台** | http://127.0.0.1:8099/ | 流式对话、模拟订单、工单收件箱与 PDF 来源依据 |
| **Swagger 文档** | http://127.0.0.1:8099/docs | FastAPI 自动交互式接口文档 |
| **Attu (Milvus UI)** | http://127.0.0.1:3001/ | 可视化查看向量集合 Schema、子块与 BM25 索引 |
| **PostgreSQL 16** | `127.0.0.1:5433` | `parent_chunks`、`orders`、`tickets`、`inbox`、`checkpoints` |
| **Milvus 3.0** | `127.0.0.1:19531` | 独立向量检索服务 |
| **Redis 7** | `127.0.0.1:6380` | 分布式会话锁与 `tickets` Stream 队列 |

### 3. 常用验证与评测命令

```bash
# 查看后端实时日志
docker compose logs -f app

# 运行全链路端到端回归（路由边界、上下文恢复、闲聊熔断、HITL 二次确认、MCP+RAG、双会话并发）
docker compose exec -T app python -m scripts.check

# 手动重建 PDF 父子分块知识库
docker compose exec -T app python -m scripts.ingest_rag --force

# 运行 4 路检索消融对照实验
docker compose exec -T app python -m evaluation.benchmark_retrieval --ks 2 3 5

# 运行官方 RAGAS 0.4.4 自动化评测（--limit 0 跑全量库内题）
docker compose exec -T app python -m evaluation.run_ragas --limit 10 --k 3 --mode hybrid_rerank
```

---

## License

本项目采用 [MIT License](LICENSE) 许可协议。
