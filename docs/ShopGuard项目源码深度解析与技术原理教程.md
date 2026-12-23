# ShopGuard 智能电商售后多智能体平台 — 源码精细解析与技术原理教程

> **适用对象**：配合 `E:\download\agent\ShopGuard` 项目源码逐行精读、深入理解生产级 Agent + RAG + 后端工程设计思想，以及准备 Java 后端 / AI Agent 应用开发岗位面试。  
> **技术栈全景**：Python 3.12 · FastAPI (SSE) · LangGraph (`Command` / 子图 / `interrupt`) · LangChain · MCP (stdio) · PostgreSQL 16 (Checkpointer + 父块 + 部分唯一索引) · Milvus 3.0 (稠密向量 + 中文 BM25 + Cross-Encoder Rerank) · Redis 7 (分布式锁 + Stream 异步队列) · 阿里云百炼 / Ollama · 官方 RAGAS 0.4.4 · Docker Compose。

---

## 目录

1. [项目全景与 7 容器独立架构地图](#第-1-章项目全景与-7-容器独立架构地图)
2. [一次请求的完整生命周期（浏览器 → FastAPI SSE → LangGraph）](#第-2-章一次请求的完整生命周期)
3. [高并发控制：基于 `thread_id` 的 Redis 分布式会话锁与 Lua 原子解锁](#第-3-章高并发控制redis-分布式会话锁)
4. [多智能体大脑：三层意图路由、上下文防丢失与 `Command` 动态编排](#第-4-章多智能体大脑意图路由与动态编排)
5. [读写分离安全架构：ReAct 只读子图与 stdio MCP 协议解耦](#第-5-章读写分离安全架构react-子图与-mcp)
6. [写入护栏闭环：工单 `interrupt` 人工确认 + PG 防重 + Redis Stream 异步投递](#第-6-章写入护栏闭环hitl-二次确认与异步工单)
7. [真实多 PDF 知识库构建与父子分块混合检索链路](#第-7-章真实多-pdf-知识库与父子分块-rag)
8. [持久化记忆容错自愈与统一模型工厂](#第-8-章持久化记忆容错自愈与统一模型工厂)
9. [可量化评测闭环：46 题检索消融实验与官方 RAGAS 0.4.4 复盘](#第-9-章可量化评测闭环检索消融与官方-ragas)
10. [对照源码精读路线 & 面试高频 12 问应答骨架](#第-10-章对照源码精读路线与面试高频-12-问)

---

## 第 1 章：项目全景与 7 容器独立架构地图

### 1.1 为什么要这样分层？

ShopGuard 对齐了企业级 FastAPI + LangGraph 项目的清晰分层结构，把**“业务接口（modules）”、“基础设施（infra）”、“智能体编排（agents）”、“知识库检索（rag）”和“全局配置/模型工厂（core）”**彻底解耦：

```text
ShopGuard/
├── app/
│   ├── main.py                      # FastAPI 入口 + lifespan 生命周期编排
│   ├── core/
│   │   ├── config.py                # Pydantic Settings 全局配置（.env 驱动）
│   │   └── llm.py                   # 统一模型工厂（百炼 / Ollama 一键切换）+ SSE 推流封装
│   ├── common/
│   │   └── session.py               # 线程 ID 命名空间隔离（buyer-{id}:{thread}）
│   ├── infra/
│   │   ├── database.py              # PostgreSQL 建表（业务表 + parent_chunks + 部分唯一索引）
│   │   ├── checkpointer.py          # AsyncPostgresSaver 连接池 + 断连指数退避自愈
│   │   ├── lock.py                  # 基于 thread_id 的 Redis 分布式锁 + Lua 原子解锁
│   │   ├── mcp_client.py            # stdio MCP 客户端生命周期管理
│   │   └── notify.py                # 本地消息表 Outbox 轮询 + Redis Stream 异步消费与补偿
│   ├── agents/
│   │   ├── schemas.py               # ShopGuardState 共享状态 + RouteResult 结构化输出
│   │   ├── intent_router.py         # 三层混合意图路由（安全 > 寒暄 > 取消/建单 > LLM）
│   │   ├── orchestrator.py          # LangGraph 主图（Command 动态跳转 + interrupt 工单确认）
│   │   ├── chitchat.py              # 闲聊独立子图（连续轮次上限熔断）
│   │   ├── after_sales_advisor.py   # 售后顾问 ReAct 子图（自主调用只读 MCP + RAG）
│   │   └── tools.py                 # 独立进程运行的 stdio MCP 服务端（lookup_order / create_ticket）
│   ├── rag/
│   │   ├── models.py                # ParentChunk 模型 + PDF 业务分类映射
│   │   ├── pipeline.py              # PDF 解析 -> Markdown -> 父子分块 -> 双库入库
│   │   ├── fusion.py                # 手写 RRF 倒数排名融合算法
│   │   ├── retriever.py             # 4 模式检索（BM25/Dense/RRF/Cross-Encoder Rerank）
│   │   └── repository.py            # PostgreSQL 父块入库与按相关性保序回查
│   └── modules/
│       ├── chat/                    # POST /chat SSE 流式接口、interrupt 恢复调度
│       ├── chat_thread/             # GET /history/{thread} 历史查询（过滤内部工具消息）
│       ├── order/                   # GET /overview + 订单归属校验查询
│       └── ticket/                  # 工单防重写入 + 收件箱投递状态查询
├── data/raw/kb/                     # 4 份真实多页 PDF（23 页、2.2 万+字）
├── deploy/milvus/user.yaml          # 独立 Milvus Ali Cross-Encoder 重排配置
├── evaluation/                      # 50 题评测集、4 路检索消融脚本、官方 RAGAS 0.4.4 脚本
├── frontend/index.html              # 零构建单文件工作台（SSE 增量渲染 + HITL 确认按钮）
├── scripts/                         # ingest_rag.py（重建知识库）、check.py（全链路回归测试）
└── compose.yaml                     # 完全独立的 7 容器 Docker Compose 编排
```

### 1.2 独立 7 容器拓扑与端口分工（[compose.yaml](file:///E:/download/agent/ShopGuard/compose.yaml)）

ShopGuard 已彻底脱离外部环境，使用独立 Docker 网络与 6 个持久化数据卷，每个容器各司其职：

| 服务名 | 镜像 | 本机端口 | 核心职责 |
|---|---|---:|---|
| `app` | `shopguard-local:3` | `127.0.0.1:8099` | FastAPI 后端、LangGraph 引擎、MCP 客户端、RAG 检索、官方 RAGAS 环境 |
| `db` | `postgres:16` | `127.0.0.1:5433` | 业务表（订单/工单/收件箱）、RAG 父块表 `parent_chunks`、LangGraph Checkpointer |
| `redis` | `redis:7-alpine` | `127.0.0.1:6380` | 按 `thread_id` 的分布式会话锁 + 工单异步通知 Redis Stream（AOF 持久化） |
| `milvus` | `milvusdb/milvus:v3.0.0` | `127.0.0.1:19531` | 存储 PDF 子块稠密向量 + 内置中文 BM25 稀疏向量 + 服务端 Ali Rerank |
| `etcd` | `quay.io/coreos/etcd:v3.5.13` | 仅容器内 | Milvus 元数据协调存储 |
| `minio` | `milvusdb/minio` | 仅容器内 | Milvus 向量段与索引对象存储 |
| `attu` | `zilliz/attu:v3.0.0-beta.6` | `127.0.0.1:3001` | Milvus 可视化 Web 控制台（自动预置连接 `milvus:19530`） |

> **关键设计思想（启动顺序编排）**：在 `compose.yaml` 中，`milvus` 通过 `depends_on: condition: service_healthy` 等待 `etcd` 和 `minio` 健康后才启动；`app` 等待 `db` 和 `milvus` 均 `service_healthy` 后才启动，避免应用冷启动时连不上向量库或数据库直接崩溃。同时 `./app`、`./frontend`、`./evaluation` 通过挂载卷映射进容器，改代码后只需 `docker compose restart app` 即可生效。

---

## 第 2 章：一次请求的完整生命周期

当你点击前端「发送」按钮后，一次消息是如何流经整个系统的？

### 2.1 应用启动期：FastAPI `lifespan`（[app/main.py](file:///E:/download/agent/ShopGuard/app/main.py#L27-L46)）

```python
@asynccontextmanager
async def lifespan(app):
    setup()                                    # 1. PostgreSQL 建表与演示订单初始化
    async with checkpoint_pool() as pool:      # 2. 打开异步连接池（AsyncConnectionPool）
        saver = await init_checkpointer(pool)  # 3. 初始化 LangGraph AsyncPostgresSaver 表结构
        async with open_tools() as tools:      # 4. 启动独立子进程 stdio MCP Server 并握手
            app.state.graph = create_graph(saver, tools)  # 5. 编译多智能体主图挂到 app.state
            worker = asyncio.create_task(deliver(pool))   # 6. 后台协程：Outbox -> Redis Stream 投递
            warm = asyncio.create_task(prepare())         # 7. 后台预热 PDF 知识库（不阻塞 /health）
            try:
                yield
            finally:
                worker.cancel()                # 优雅停机：取消后台任务、关闭 Redis 锁和 Milvus 连接
                ...
                await session_locks.close()
                if rag.client:
                    rag.client.close()
```

**为什么要这样写（核心思想）？**
1. **全局单实例复用**：数据库连接池、Checkpointer、MCP 长连接进程、编译好的 LangGraph 主图都在 `lifespan` 启动时**一次性初始化**并存到 `app.state`，而不是每次 HTTP 请求进来都重新建连接、重新编译 Graph，极大降低单次请求延迟。
2. **后台非阻塞预热**：`prepare()` 使用 `asyncio.to_thread(rag.initialize)` 在工作线程里执行同步的 PDF 解析与 Ollama Embedding，避免卡死 FastAPI 主事件循环导致健康检查超时。
3. **优雅停机（Graceful Shutdown）**：`try ... finally` 确保容器停止时自动释放子进程、连接池和句柄，防止僵尸进程或连接泄漏。

### 2.2 接入层：SSE 流式响应（[app/modules/chat/router.py](file:///E:/download/agent/ShopGuard/app/modules/chat/router.py#L10-L16)）

```python
@router.post("/chat")
async def chat(body: Ask, request: Request):
    return StreamingResponse(
        chat_stream(request.app.state.graph, body),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
```

- **为什么用 SSE 而不是 WebSocket？** 大模型问答本质上是“客户端发 1 条问题 → 服务端单向持续推送 token 和状态”，SSE 基于标准 HTTP/1.1，天然兼容鉴权、反向代理和断线重连，代码比 WebSocket 简单得多。
- **`X-Accel-Buffering: no` 有什么用？** 防止 Nginx 等反向代理缓冲流式响应导致前端“卡很久最后一下子全蹦出来”，这是生产环境 SSE 的经典必配响应头。
- **自定义结构化事件协议**：后端通过 `data: <JSON>\n\n` 向前端推送 6 种精细事件：
  - `{"progress": "..."}`：阶段进度提示（如“正在通过 MCP 查询订单 SG1001…”）
  - `{"stage": "..."}`：当前命中工作流标签（驱动前端右上角状态徽章）
  - `{"sources": [...]}`：检索到的 PDF 父块列表（驱动右侧“本轮政策依据”栏）
  - `{"text": "..."}`：大模型流式输出的增量文本片段
  - `{"interrupt": {...}}`：触发人工二次确认（驱动前端弹出确认/取消按钮）
  - `{"done": true}` / `{"error": "..."}`：流结束或异常通知

### 2.3 调度层：`chat_stream()` 的完整流转（[app/modules/chat/service.py](file:///E:/download/agent/ShopGuard/app/modules/chat/service.py#L36-L108)）

1. **会话并发加锁**：先检查 `session_locks.is_locked(thread_str)`，若同一会话上一条还在跑则先发排队提示；随后 `async with session_locks.acquire(thread_str):` 获取该会话的 Redis 分布式锁。
2. **中断状态探测**：读取 PostgreSQL Checkpointer 快照 `snap = await aget_state_retry(graph, run_cfg)`，判断当前会话是否正停在 `interrupt()` 工单确认点：
   - 若用户确认 → 构造 `Command(resume={"approved": True})`；
   - 若用户取消 → 构造 `Command(resume={"approved": False})`；
   - 若用户突然切话题（如问物流/报安全事故）→ 先静默取消旧草稿，再正常路由新问题！
3. **双通道流式消费**：调用 `graph.astream(payload, run_cfg, stream_mode=["custom", "updates"], subgraphs=True)`：
   - `mode == "custom"` 接收各节点通过 `get_stream_writer()` 主动推送的进度、来源、token；
   - `mode == "updates"` 专门捕获 LangGraph 框架抛出的 `"__interrupt__"` 挂起事件并转化为前端确认指令。
4. **耗时可观测日志**：用单调时钟 `monotonic()` 记录首字延迟（TTFT）、召回父块数、总字数和总耗时，直接在 VS Code 终端通过 `docker compose logs -f app` 实时观察。

---

## 第 3 章：高并发控制：Redis 分布式会话锁

### 3.1 为什么全局 `asyncio.Lock()` 是严重瓶颈？

早期单人演示版在 `chat/service.py` 写了模块级 `lock = asyncio.Lock()`。这会导致**张三在会话 A 问一个耗时 10 秒的售后问题时，李四在会话 B 查个 0.1 秒的订单也要干等 10 秒**。

但在多轮 Agent 系统里，又**不能完全不加锁**！因为如果同一个用户在同一个 `thread_id` 下手抖连点两次发送，两个协程同时读写 PostgreSQL Checkpointer 的同一条线程状态，就会发生状态覆盖和消息乱序。

**正确解法**：**同 `thread_id` 串行，不同 `thread_id` 并行！**

### 3.2 `SessionLockManager` 源码逐行解析（[app/infra/lock.py](file:///E:/download/agent/ShopGuard/app/infra/lock.py#L14-L82)）

1. **加锁原子性 + 防死锁（`SET NX PX`）**：
   ```python
   key = f"sg:lock:thread:{thread_id}"
   token = str(uuid4())
   ok = await r.set(key, token, nx=True, px=self._ttl_ms)  # 120s 兜底过期
   ```
   - `nx=True` 保证互斥（只有 key 不存在时才成功）；
   - `px=120_000` 设置 TTL 防止进程异常宕机后锁永久不释放（防死锁）；
   - `token = str(uuid4())` 标记锁归属，只有加锁者自己才有权释放。

2. **Lua 脚本原子解锁（防误删他人锁）**：
   ```lua
   if redis.call("GET", KEYS[1]) == ARGV[1] then
       return redis.call("DEL", KEYS[1])
   else
       return 0
   end
   ```
   - **为什么必须用 Lua？** 如果用 Python 先 `GET` 判断再 `DEL`，两步之间不是原子的：若请求 A 刚通过 `GET` 校验后发生 GC 停顿导致锁过期，请求 B 拿到新锁，接着请求 A 恢复执行 `DEL`，就会把请求 B 的锁误删！把“比对 token + 删除”放进一段 Lua 脚本交由 Redis 单线程原子执行，彻底消除该竞态条件（与 Java 中 Redisson 分布式锁释放原理完全一致）。

3. **优雅降级（高可用思想）**：
   - 当 Redis 临时不可用时，`except Exception` 会平滑回退到按 `thread_id` 分片的进程内字典锁 `self._local_locks[thread_id]`，保证单实例下聊天核心链路依然可用而不崩溃。

---

## 第 4 章：多智能体大脑：意图路由与动态编排

### 4.1 共享状态 `ShopGuardState` 设计（[app/agents/schemas.py](file:///E:/download/agent/ShopGuard/app/agents/schemas.py#L28-L39)）

```python
class ShopGuardState(MessagesState):
    previous_workflow: str        # 上一轮执行的工作流
    active_workflow: str          # 本轮激活的工作流
    last_business_workflow: str   # 最近一次有效业务工作流（核心亮点！）
    chitchat_count: int           # 连续闲聊轮次计数器
    order: str                    # 当前关联的订单号（如 SG1002）
    topic: str                    # 最近咨询的售后政策主题
    pending: str                  # 等待补充订单号的待建工单诉求
    sources: list[dict]           # 本轮召回的 PDF 父块依据
```

**为什么要专门设计 `last_business_workflow`？**  
设想这个经典多轮对话场景：
- 第 1 轮：`查询 SG1002` → `active_workflow="order"`, `last_business_workflow="order"`, `order="SG1002"`
- 第 2 轮：`谢谢你` → `active_workflow="greeting"`, **`last_business_workflow` 保持 `"order"` 不被覆盖！**
- 第 3 轮：`今天天气真不错` → `active_workflow="chitchat"`, **`last_business_workflow` 依然保持 `"order"`！**
- 第 4 轮：`对了，它现在到哪了？` → 路由把 `last_business_workflow="order"`、`order="SG1002"` 和最近 6 条对话一起交给意图模型，精准识别出“它”指代 `SG1002`，无缝路由回 `order` 查出“已到达苏州分拨中心”！

### 4.2 三层防御式意图路由（[app/agents/intent_router.py](file:///E:/download/agent/ShopGuard/app/agents/intent_router.py#L140-L220)）

意图识别绝不能只靠写死正则，也不能完全放任大模型自由发挥。ShopGuard 采用了**6 级严格优先级的混合路由架构**：

| 优先级 | 层级 | 匹配逻辑 | 解决什么生产问题 |
|---:|---|---|---|
| **1** | **最高安全护栏** | `HIGH_RISK_SAFETY_RE`（起火/冒烟/触电/过敏/12315/起诉/媒体曝光）+ 未被否定的“转人工” | **绝对优先**！即使用户说“不要提交工单，耳机冒烟了”，也绝不会被取消规则截胡，立刻转 `human_handoff` |
| **2** | **寒暄直返规则** | `normalize_message()` 去标点 + `SOCIAL_PATTERNS` 精确匹配 `greeting/thanks/goodbye` | 0 次模型调用、毫秒级响应、省 Token，且不破坏业务上下文 |
| **3** | **否定/取消拦截** | `CANCEL_TICKET_RE`（“我不想提交工单 SG1002”“不要提交”） | 在建单规则之前拦截，彻底杜绝否定句误进写库节点 |
| **4** | **明确建单规则** | 命中 `TICKET_CMD_RE` 且**排除** `TICKET_QUESTION_RE`（“可以提交工单吗/怎么提交”） | 区分“我要建工单”与“咨询能不能建工单” |
| **5** | **待补单号续接** | `mentioned_order and pending` 且**排除** `TOPIC_SWITCH_RE`（查询/物流/保修等） | 既支持两步补单号建单，又允许用户中途切换话题查物流 |
| **6** | **LLM 结构化分类** | `with_structured_output(RouteResult)` + 刚结束的 `active_workflow` + `last_business_workflow` + 近 6 条对话 + 否定/疑问二次纠偏防线 | 解决复杂口语、指代消解；并用 Pydantic 强约束输出 `intent / reason / order_id`；异常时自动触发 `_fallback_rule` 降级 |

> **踩坑复盘（面试好素材）**：最初路由 Prompt 里传的是 `state.get("previous_workflow")`，但在 `route_node` 尚未更新状态前，`state["active_workflow"]` 才是刚结束的那一轮工作流，`previous_workflow` 其实是上上轮的值（off-by-one 偏差）。经过代码审查发现并修正为读取 `state["active_workflow"]`。

### 4.3 主图编排：LangGraph `Command` 动态跳转（[app/agents/orchestrator.py](file:///E:/download/agent/ShopGuard/app/agents/orchestrator.py#L36-L88)）

对比传统的 `add_conditional_edges`（路由函数只能返回目标节点名，不能同时改状态），ShopGuard 使用 LangGraph 的 **`Command(update=..., goto=...)`** 一步完成**状态更新 + 路由跳转**：
- 命中寒暄时直接返回 `Command(update={...messages: [AIMessage(res)]}, goto=END)`，根本不进入任何子 Agent；
- 命中业务意图时，在 `update` 中同步更新 `order`、`last_business_workflow` 并显式清零 `chitchat_count = 0`，然后 `goto=intent`。

### 4.4 连续闲聊次数熔断子图（[app/agents/chitchat.py](file:///E:/download/agent/ShopGuard/app/agents/chitchat.py#L35-L75)）

```python
max_count = settings.max_chitchat_count  # 默认 2
count = state.get("chitchat_count", 0)
if state.get("previous_workflow") != "chitchat":
    count = 0                            # 非连续闲聊自动清零
if count >= max_count:
    return {**answer(LIMIT_REPLY), "chitchat_count": count + 1}  # 熔断：不调 LLM！
```

- **实现思想**：客服系统如果放任用户一直聊天气、讲笑话，不仅消耗大量 Token，还会偏离业务定位。通过 `chitchat_count` 记录连续闲聊轮次，第 1、2 次友好回应并引导，第 3 次起直接触发熔断返回固定引导语（0 Token 消耗）；一旦用户切回查单/问售后，计数器归零恢复。

---

## 第 5 章：读写分离安全架构：ReAct 子图与 MCP

### 5.1 为什么必须做“读写分离”？

让大模型自主调用工具（ReAct / Tool Calling）非常强大，但在企业级电商系统里，**绝不能把“写数据库/创建工单/发起退款”这类有副作用的工具直接交给自由 ReAct 循环**——否则一次幻觉或 Prompt 注入就可能造成误建单或资金损失。

ShopGuard 采用了严格的**读写分离安全架构**：
- **只读查询工具（`lookup_order` + `retrieve_after_sales_policy`）**：放进 `after_sales_advisor` ReAct 子图，让大模型根据问题复杂度**自主决定**调 1 个工具还是串联调 2 个工具！
  - 例如问：`SG1001 降噪耳机进水坏了，能免费保修吗？`
  - 大模型先自主调用 MCP `lookup_order("SG1001")` 确认商品是“降噪耳机、实付 ¥399、已签收”，再调用 `retrieve_after_sales_policy` 查出《平台售后手册》第 6.2 条“进水不在免费保修范围”，最后综合生成精准回复。
- **写入类操作工具（`create_ticket`）**：完全不暴露给 ReAct 子图，只能走主图确定性节点 `support_agent`，且必须经过 **Human-in-the-loop 二次确认**！

### 5.2 手写可控 ReAct 子图（[app/agents/after_sales_advisor.py](file:///E:/download/agent/ShopGuard/app/agents/after_sales_advisor.py#L75-L246)）

相比黑盒封装，显式用 `StateGraph` 搭建 `START → agent ↔ tools → END` 有三大工程优势：
1. **流式输出与工具调用兼容**：`agent_node` 用 `model.astream()` 接收 `AIMessageChunk` 并累加 `merged = merged + chunk`。当模型决定调工具时，`chunk.tool_call_chunks` 有值而 `content` 为空，不会向前端输出乱码；当工具返回结果进入最终回答轮时，`chunk.content` 实时通过 `get_stream_writer()({"text": part})` 推流给用户。
2. **双重防死循环保护**：
   - 子图内统计本轮 `tool_rounds`，达到 `MAX_TOOL_ROUNDS = 3` 后强制切换为**不绑定工具的纯文本模型**做最终汇总；
   - 主图运行时额外配置 `recursion_limit = 10`（[chat/service.py](file:///E:/download/agent/ShopGuard/app/modules/chat/service.py#L54)）作为框架级兜底。
3. **上下文精准裁剪**：`_select_advisor_messages()` 保留本轮完整的 `AIMessage(tool_calls) + ToolMessage` 链路，同时对历史轮次只取最近 6 条纯文本对话并把当前 `order` 注入系统提示词，既不丢记忆又防止旧工具长文本撑爆上下文窗口。

### 5.3 stdio MCP 协议解耦（[tools.py](file:///E:/download/agent/ShopGuard/app/agents/tools.py) & [mcp_client.py](file:///E:/download/agent/ShopGuard/app/infra/mcp_client.py)）

```python
# mcp_client.py：由 FastAPI lifespan 启动独立子进程，通过标准输入输出（stdio）建立 JSON-RPC 会话
params = StdioServerParameters(
    command=sys.executable,
    args=["-m", "app.agents.tools"],
    env={"DSN": settings.dsn},
)
async with stdio_client(params) as pipes, ClientSession(*pipes) as tools:
    await tools.initialize()
    yield tools
```

- **实现思想**：MCP（Model Context Protocol）将“工具定义与执行环境”从主 Agent 进程中解耦出来。`app/agents/tools.py` 用 `@server.tool()` 暴露标准化工具描述，主服务通过统一的 `tools.call_tool(name, args)` 协议调用，未来要把查单/建工单拆成远程微服务（切为 Streamable HTTP / SSE 传输）时，Agent 编排层代码几乎不用改。

---

## 第 6 章：写入护栏闭环：HITL 二次确认与异步工单

### 6.1 Human-in-the-loop 人工二次确认（[orchestrator.py](file:///E:/download/agent/ShopGuard/app/agents/orchestrator.py#L99-L139)）

```python
async def support_agent(state: ShopGuardState) -> dict:
    ...
    draft = {
        "type": "ticket_confirm",
        "order_id": order_id,
        "reason": reason,
        "message": "已为您生成售后工单草稿，请确认是否提交...",
    }
    # 1. 挂起图执行并持久化当前快照到 PostgreSQL Checkpointer
    decision = interrupt(draft)

    # 2. 只有用户显式确认后，代码才会往下走到真正的写库 MCP 调用
    if not isinstance(decision, dict) or not decision.get("approved"):
        if isinstance(decision, dict) and decision.get("silent"):
            return {"pending": ""}
        return {**answer("已取消创建工单，未执行任何写入操作。"), "pending": ""}

    result = await tools.call_tool("create_ticket", {"order_id": order_id, "reason": reason})
    return {**answer(result.content[0].text), "pending": ""}
```

**必须懂的底层原理（面试必问！）**：
- **断点重入幂等原则**：LangGraph 在收到 `Command(resume={"approved": True})` 恢复执行时，会**从 `support_agent` 节点第一行重新执行**，运行到 `interrupt(draft)` 时直接取出外部注入的 `{"approved": True}` 返回而不再次暂停。因此，**`interrupt()` 之前绝不能有任何数据库写入、外部调用或重复推流副作用**！ShopGuard 严格把 `tools.call_tool("create_ticket", ...)` 放在 `interrupt()` 之后，保证 100% 幂等安全。
- **中途切话题自愈**：在 `chat/service.py` 中，如果系统发现会话正挂起在 `interrupt` 上，而用户既没点确认也没点取消，而是问了一个新问题（如“先查 SG1002 物流”），服务端会自动先执行 `Command(resume={"approved": False, "silent": True})` 安全清理旧中断，再路由新问题，防止图永久卡死。

### 6.2 一条 SQL 完成“防越权 + 防重建单”（[ticket/repository.py](file:///E:/download/agent/ShopGuard/app/modules/ticket/repository.py#L7-L22)）

先看建表时的**PostgreSQL 部分唯一索引**（[database.py](file:///E:/download/agent/ShopGuard/app/infra/database.py#L36-L37)）：
```sql
CREATE UNIQUE INDEX IF NOT EXISTS one_open
    ON tickets(order_id) WHERE status='待处理';
```

再看写入时的单条原子 SQL：
```sql
INSERT INTO tickets(order_id, reason)
SELECT id, %s FROM orders WHERE id=%s AND buyer=%s
ON CONFLICT (order_id) WHERE status='待处理' DO NOTHING
RETURNING id
```

**这段 SQL 蕴含三个极佳的数据库工程思想**：
1. **SQL 层防越权**：通过 `SELECT ... FROM orders WHERE id=%s AND buyer=%s` 确保只能给自己名下真实存在的订单建工单（`SG9999` 属于买家 2，直接查不到、插不进）。
2. **部分唯一索引（Partial Unique Index）**：不同于普通唯一索引（建完一张工单以后该订单一辈子不能再建），带 `WHERE status='待处理'` 的部分唯一索引**只限制同一订单同时最多存在 1 张未完结工单**；工单处理完结改成“已完成”后，将来出现新故障仍可正常再建！
3. **数据库兜底防并发重复**：即便两笔确认请求同时打到数据库，`ON CONFLICT DO NOTHING` 也保证了绝对不会插出重复待处理工单。

### 6.3 Outbox 本地消息表 + Redis Stream 异步投递（[app/infra/notify.py](file:///E:/download/agent/ShopGuard/app/infra/notify.py#L10-L46)）

为什么不在建工单接口里直接同步发通知/告警邮件？因为外部通知慢或抖动会阻塞 FastAPI 聊天响应，甚至导致工单已落库但消息丢失。ShopGuard 实现了经典的**本地消息表（Outbox）+ Redis Stream 消费者组**模式：

1. **事务内落库标记**：工单写入 `tickets` 表时默认 `published = false`。
2. **后台中继发布**：`deliver()` 协程定时扫描 `WHERE NOT published LIMIT 20`，通过 `XADD` 写入 Redis Stream `tickets`，再将 `published` 置为 `true`。
3. **消费者组消费 + Pending 故障补偿**：
   ```python
   for cursor in ("0", ">"):  # 先重读本消费者尚未 ACK 的 Pending 消息("0")，再读新消息(">")
       batch = await queue.xreadgroup("support", "local", {"tickets": cursor}, count=20, block=1500)
       for _, entries in batch:
           for key, data in entries:
               # 幂等写入收件箱：即使重复投递也不报错、不重复记录
               await db.execute("INSERT INTO inbox VALUES (%s) ON CONFLICT DO NOTHING", (int(data["id"]),))
               await queue.xack("tickets", "support", key)
   ```
   - **至少一次投递（At-Least-Once）+ 消费端幂等**：先写库再 `XACK`；如果写完库还没来得及 `XACK` 进程就崩了，重启后 `cursor="0"` 会重读 Pending List 补偿重试，而下游 `inbox` 主键 `ON CONFLICT DO NOTHING` 保证了重试不会产生脏数据！

---

## 第 7 章：真实多 PDF 知识库与父子分块 RAG

### 7.1 为什么要用“父子分块”？

RAG 切块一直存在一对经典矛盾：
- **切得太短**（如 200 字）：向量语义聚焦、检索准，但交给大模型时缺少上下文条件（例如漏掉了“免责例外条款”）。
- **切得太长**（如 1500 字）：上下文完整，但一段里混杂了多个主题，向量被稀释导致检索召回率下降。

**父子分块（Parent-Child Chunking）完美化解矛盾**：**用短子块（320 字）做精准检索，命中的子块通过 `parent_id` 回查 PostgreSQL 取出完整父块（完整章节/条文组）交给大模型生成！**

### 7.2 PDF 解析与结构化分块流水线（[app/rag/pipeline.py](file:///E:/download/agent/ShopGuard/app/rag/pipeline.py#L64-L202)）

1. **PDF 逐页解析 + 页码锚点保留（`pdf_to_markdown`）**：
   - 使用 `pypdf.PdfReader` 逐页提取文本，并在每页开头埋入 `<!-- PAGE:n -->` 注释；
   - 识别法规的“第 X 章”转为 `# `，“第 X 节 / 2.1”转为 `## `，还原结构化 Markdown。
2. **父块切分 + 长章条文分组（`_split_long_section_by_articles`）**：
   - 先用 `MarkdownHeaderTextSplitter` 按 `# / ## / ###` 切出父章节，并自动提取 `section_path`（如 `["第六章 3C 数码商品保修与维修政策", "6.2 免责与非保修情形"]`）与起始页码 `page_start`；
   - **关键细节**：国家法规如《消保法实施条例》第二章长达 3000+ 字且无二级节标题。若直接整章当父块，单次召回 3 个父块会超过 9000 字造成严重噪声！因此超过 `MAX_PARENT_CHARS = 1150` 的长章节，代码会自动按正则 `(?=第[一二三四五六七八九十百零两]+条\b)` 将完整法条聚合成 800–1150 字的父块，既不劈断任何一条法规，又把父块长度控制在最佳范围。
   - 最终 4 份 23 页 PDF 产出 **52 个结构完整父块**，写入 PostgreSQL `parent_chunks` 表。
3. **子块切分 + 上下文路径增强（`chunk_pdf`）**：
   - 使用 `RecursiveCharacterTextSplitter(chunk_size=320, chunk_overlap=50, separators=["\n\n", "\n", "。", "；", ";", "，", ","], keep_separator="end")` 切出 **102 个子块**；
   - 每个子块正文前拼接 `f"{doc_stem} {' '.join(sec_path)}\n"`，让短子块在向量化和 BM25 检索时也携带文档名和章节主题词。
4. **双向量 Schema + 指纹幂等复用（`build_index`）**：
   - 对 4 份 PDF 内容 + 嵌入模型计算 SHA-256 指纹生成集合名 `shopguard_kb_5e6d67666f`：文档不变且双库行数一致时启动直接复用，0 秒就绪；更新 PDF 后指纹变化自动重建！
   - Milvus 集合同时定义 `dense`（Ollama `qwen3-embedding:0.6b` 1024 维 `COSINE`）和 `sparse`（Milvus 内置中文分析器 `FunctionType.BM25` + `SPARSE_INVERTED_INDEX`），以及 `category` 标量过滤字段。

### 7.3 四路检索、手写 RRF 与 Cross-Encoder 重排（[fusion.py](file:///E:/download/agent/ShopGuard/app/rag/fusion.py) & [retriever.py](file:///E:/download/agent/ShopGuard/app/rag/retriever.py)）

- **为什么需要混合检索？**
  - **Dense（稠密向量）**擅长理解口语同义词（如用户问“东西寄坏了邮费谁掏”能匹配“运输破损运费由店铺承担”），但容易漏掉精确数字和法条专有名词（如“12315”“48小时”“第二十八条”）；
  - **BM25（稀疏关键词）**精准锁定专业术语和数字，但对口语化改写表现弱。
- **RRF（Reciprocal Rank Fusion）数学公式（[fusion.py](file:///E:/download/agent/ShopGuard/app/rag/fusion.py#L14-L33)）**：
  $$\text{Score}_{\text{RRF}}(d) = \sum_{r \in \{\text{dense}, \text{bm25}\}} \frac{1}{k + \text{rank}_r(d)}, \quad k = 60$$
  **为什么用 RRF 而不是直接把余弦相似度和 BM25 分数相加？** 因为两路分数的量纲完全不同（COSINE 在 `[0, 1]`，BM25 可以是 `15.8`），直接相加会被 BM25 统治；RRF 只依赖**排名位次**，无需调归一化权重就能稳定融合，且两路同时排靠前的文档得分最高！
- **Cross-Encoder 重排序与降级机制（[retriever.py](file:///E:/download/agent/ShopGuard/app/rag/retriever.py#L93-L135)）**：
  - 双路向量检索属于 **Bi-Encoder**（Query 和文档各自独立编码，速度快但交互浅）；Cross-Encoder（阿里云 `qwen3-vl-rerank`）将 Query 和候选文档**拼接在一起做全注意力深度语义交互打分**，排序更精细；
  - 一旦云端 Rerank 网络异常或超时，代码捕获异常并自动平滑降级为本地 `hybrid_rrf`，保障线上检索 100% 可用。
- **保序父块回查（[repository.py](file:///E:/download/agent/ShopGuard/app/rag/repository.py#L36-L61)）**：
  - 子块按重排得分映射到 `parent_id` 并去重保留前 `k` 个；
  - 用 `WHERE id = ANY(%s)` 从 PostgreSQL 查出父块后，注意 **SQL `IN / ANY` 不保证返回顺序**！因此代码先建 `by_id` 字典，再严格按 `parent_ids` 顺序重组列表，确保相关性最高的父块排在 Prompt 最前面（缓解大模型 Lost-in-the-Middle 问题）。

---

## 第 8 章：持久化记忆容错自愈与统一模型工厂

### 8.1 Checkpointer 断连指数退避自愈（[app/infra/checkpointer.py](file:///E:/download/agent/ShopGuard/app/infra/checkpointer.py#L11-L27)）

当 PostgreSQL 容器重启或长空闲连接被服务端断开时，异步连接池里残存的旧连接第一次取出可能抛出 `psycopg.OperationalError`。`aget_state_retry()` 对读取快照做了最多 3 次指数退避重试（`0.5s → 1.0s`），等连接池自动丢弃坏连接并建好新连接后即刻恢复，避免用户刷新历史记录时直接报错 500。

### 8.2 历史消息过滤（[app/modules/chat_thread/service.py](file:///E:/download/agent/ShopGuard/app/modules/chat_thread/service.py#L7-L26)）

Checkpointer 里的 `messages` 列表不仅存了用户和 AI 的最终对话，还存了 ReAct 循环中产生的所有内部 `AIMessage(tool_calls=[...])` 和 `ToolMessage`（原始 JSON / 长条款文本）。读取历史展示给前端时，必须过滤掉 `ToolMessage` 和带 `tool_calls` 的中间 `AIMessage`；同时检查 `state.tasks` 里是否有未完成的 `interrupt`，让用户即使刷新浏览器也能看到待确认的工单草稿和按钮！

### 8.3 统一模型工厂（[app/core/config.py](file:///E:/download/agent/ShopGuard/app/core/config.py) & [app/core/llm.py](file:///E:/download/agent/ShopGuard/app/core/llm.py)）

- **按任务分模型控成本**：复杂 ReAct 售后问答用强模型 `CHAT_MODEL`（`qwen4-max`），结构化路由用高性价比模型 `INTENT_MODEL`（`qwen3.7-plus`），闲聊用 `CHITCHAT_MODEL`，Embedding 全程用本地 Ollama `qwen3-embedding:0.6b` 零 API 费用。
- **一键私有化切换**：通过 OpenAI 兼容协议封装 `create_chat_model()`，只需把 `.env` 里 `LLM_PROVIDER=dashscope` 改成 `ollama` 并重启，整套多智能体即可零代码改动切回本机私有化推理。

---

## 第 9 章：可量化评测闭环：检索消融与官方 RAGAS

### 9.1 50 题评测集设计（[evaluation/dataset_50.json](file:///E:/download/agent/ShopGuard/evaluation/dataset_50.json)）

覆盖 4 份真实 PDF 文档共 **46 道库内题**（平台售后手册 18 题、七日无理由办法 10 题、消保法实施条例 11 题、快递市场管理办法 7 题，均包含口语化问法、边界数字、免责例外）+ **4 道库外拒答题**（股票推荐、跨境税率、线下门店地址、分期利率）。

### 9.2 46 题 × 4 路检索 × TopK(2/3/5) 正式消融结果（[benchmark_retrieval.py](file:///E:/download/agent/ShopGuard/evaluation/benchmark_retrieval.py)）

| TopK | 检索策略 | Hit@1 | Hit@K | MRR | 关键词覆盖率 | 平均检索耗时 |
|---:|---|---:|---:|---:|---:|---:|
| 2 | BM25 | 78.26% | 91.30% | 0.8478 | 90.94% | 48.7 ms |
| 2 | Dense | 84.78% | 91.30% | 0.8804 | 90.94% | 284.4 ms |
| 2 | Hybrid + RRF | **91.30%** | **95.65%** | **0.9348** | 94.57% | 236.1 ms |
| 2 | Hybrid + Rerank | **91.30%** | **95.65%** | **0.9348** | **95.29%** | 960.4 ms |
| 3 | BM25 | 78.26% | 95.65% | 0.8623 | 94.57% | **20.4 ms** |
| 3 | Dense | 84.78% | 91.30% | 0.8804 | 90.94% | 240.3 ms |
| **3** | **Hybrid + RRF** | **91.30%** | **95.65%** | **0.9348** | 94.57% | **244.2 ms** |
| **3** | **Hybrid + Rerank** | **91.30%** | **95.65%** | **0.9348** | **95.29%** | 1046.8 ms |
| 5 | BM25 | 78.26% | 95.65% | 0.8623 | 94.57% | 19.8 ms |
| 5 | Dense | 84.78% | 95.65% | 0.8902 | 95.29% | 287.3 ms |
| 5 | Hybrid + RRF | 91.30% | 95.65% | 0.9348 | 94.57% | 260.4 ms |
| 5 | Hybrid + Rerank | 91.30% | 95.65% | 0.9348 | 95.29% | 970.0 ms |

### 9.3 官方 RAGAS 0.4.4 全量 46 题正式评测（[run_ragas.py](file:///E:/download/agent/ShopGuard/evaluation/run_ragas.py)）

脚本架构亮点：
- **两阶段解耦**：先采集并持久化 `ragas_answers_hybrid_rerank_k3.jsonl`，再用官方 `ragas.llms.llm_factory` + 自定义 `LocalOllamaRagasEmbedding(BaseRagasEmbedding)` + 官方 `ContextRecall / ContextPrecision / Faithfulness / AnswerRelevancy` 进行 3 路并发评分（支持 `--skip-collect` 重复打分）；
- **实测避坑**：`ragas` 默认裁判 `max_tokens=1024` 在中文长答案忠实度语句分解时会抛出 `IncompleteOutputException`，通过调大 `max_tokens=4096` + 单指标异常隔离后实现 `46/46 ok`。

| 官方 RAGAS 指标（46/46 ok，`hybrid_rerank`, `TopK=3`） | 实测得分 | 含义与归因分析 |
|---|---:|---|
| **Context Recall** | **0.9819** | 98.19% 标准答案事实被父块完整召回；仅 2 道跨章节组合法规题（`RET-02`、`RET-08`）遗漏次要罚则章节 |
| **Context Precision** | **0.9855** | 召回的 Top-3 父块中相关条款几乎全部排在最前面，噪声极低 |
| **Faithfulness** | **0.9109** | 绝大多数回答严格忠实于条款；`LAW-02`、`SG-04` 因模型补充了通俗概念解释和算例被语句级检查扣分 |
| **Answer Relevancy** | **0.7693** | 基于本地 Ollama 向量余弦相似度计算，因回答中补充了法规背景和例外条件，与简短提问字面距离略有拉大 |

---

## 第 10 章：对照源码精读路线 & 面试高频 12 问

### 10.1 推荐 5 步精读实操路线（在 VS Code 里边看日志边读）

1. **打开双窗口**：VS Code 打开 `E:\download\agent\ShopGuard`，按 `Ctrl + Shift + P` 运行任务 **ShopGuard 查看后端日志**，浏览器打开 http://127.0.0.1:8099/。
2. **第 1 步（看启动与流式骨架）**：通读 `compose.yaml` → `app/main.py` → `app/modules/chat/router.py` → `app/modules/chat/service.py` → `app/infra/lock.py`。在网页连续发两句消息，观察终端日志里的耗时与 `thread_id` 标记。
3. **第 2 步（看路由与状态机）**：通读 `app/agents/schemas.py` → `app/agents/intent_router.py` → `app/agents/orchestrator.py` → `app/agents/chitchat.py`。在网页依次测试「你好 → 查 SG1002 → 谢谢 → 今天天气不错 → 它现在到哪了 → 连续闲聊 3 次」，对照源码理解每个状态字段的变化，并在 VS Code `Database Client`（`127.0.0.1:5433`）查看 `checkpoints` 表。
4. **第 3 步（看 ReAct + MCP + HITL + 异步工单）**：通读 `app/agents/after_sales_advisor.py` → `app/agents/tools.py` → `app/infra/mcp_client.py` → `app/modules/ticket/repository.py` → `app/infra/notify.py`。在网页试发「SG1001 耳机进水能免费保修吗」和「提交工单 SG1001 耳机破损（先取消，再确认）」，在 `Database Client` 里观察 `tickets` 与 `inbox` 表。
5. **第 4 步（看 PDF RAG 全链路）**：通读 `app/rag/pipeline.py` → `app/rag/fusion.py` → `app/rag/retriever.py` → `app/rag/repository.py`。打开 Attu（http://127.0.0.1:3001/）查看 `shopguard_kb_5e6d67666f` 的 Schema 与 102 条子块，对比 PG 里 `parent_chunks` 的 52 条父块。
6. **第 5 步（看评测代码与报告）**：通读 `evaluation/benchmark_retrieval.py` 与 `evaluation/run_ragas.py`，用 Excel 打开 `evaluation/reports/` 下的两份 CSV 报告，重点看 `RET-02`、`RET-08`、`LAW-02` 三个低分题的检索原文和模型回答。

### 10.2 面试官高频 12 问标准应答骨架

1. **为什么做多 Agent 路由而不是把所有工具塞进一个大 Agent？**  
   → 单 Agent 绑定过多 Prompt 和工具会导致意图混淆、延迟高、误写风险大；用 LangGraph `Command` 拆分为寒暄直返、闲聊限次子图、只读 ReAct 顾问、确定性写工单、高危人工转接，职责清晰且可分别选模型控成本。
2. **多轮对话中间穿插闲聊后，用户追问“那它到哪了”怎么防上下文丢失？**  
   → 在 `ShopGuardState` 中维护独立的 `last_business_workflow`（寒暄/闲聊不覆盖）和结构化 `order` 字段，路由时联合最近 6 条过滤掉工具消息的有效人机历史交给结构化意图模型完成指代消解。
3. **怎么防止用户一直和客服闲聊刷 Token？**  
   → 寒暄短语先走正则直返 `Command(goto=END)`（0 消耗）；普通闲聊进入独立 `chitchat` 子图，通过 `chitchat_count` 统计连续轮次，达到上限（2 次）直接熔断返回引导语；切回业务流后计数归零。
4. **怎么防止大模型误操作写库（如把“我不想提交工单”误建成工单）？**  
   → 三重防护：① 路由层做安全优先、否定/疑问排除和二次防线；② 架构上读写分离，建单工具不交给自由 ReAct 循环；③ 写库前通过 LangGraph `interrupt()` + `Command(resume=...)` 实现人工二次确认，且写库操作严格放在 `interrupt()` 之后保证重入幂等。
5. **同一订单并发或重复提交工单怎么防重？**  
   → PostgreSQL 对 `tickets(order_id) WHERE status='待处理'` 建立**部分唯一索引**，配合 `INSERT ... SELECT ... WHERE buyer=%s ON CONFLICT DO NOTHING RETURNING id` 单条 SQL 原子完成归属校验与并发防重，且工单完结后不影响后续再次建单。
6. **高并发下多用户同时聊天怎么保证会话安全又不互相阻塞？**  
   → 从全局 `asyncio.Lock` 重构为基于 `thread_id` 的 **Redis 分布式锁（`SET NX PX` + 唯一 token + Lua 原子解锁）**，同会话串行防 Checkpointer 写竞争，不同会话完全并行；Redis 故障时自动降级为进程内分片锁。
7. **工单创建后的通知为什么用 Redis Stream？挂了丢消息怎么办？**  
   → 采用 Outbox 本地消息表（`published=false`）+ Redis Stream 消费者组解耦耗时后置通知；消费者重启先以 `"0"` 重读 Pending List 未确认消息再读 `">"` 新消息，配合下游 `inbox` 主键 `ON CONFLICT DO NOTHING` 实现至少一次投递下的消费端幂等。
8. **RAG 为什么要做父子分块？长法律章节怎么处理的？**  
   → 子块（320 字 + 50 重叠 + 拼接章节路径）保证检索向量聚焦，父块通过 `parent_id` 从 PG 回查保证条款语义完整；超长法规章按“第 X 条”边界聚合成 ≤1150 字父块，避免整章塞进 Prompt 稀释注意力。
9. **为什么选混合检索 + RRF，而不是纯向量或直接分数相加？**  
   → 实测 46 题上：纯 BM25 口语化差（Hit@1 78.26%），纯 Dense 专词易漏（Hit@3 91.30%）；两路分数量纲不同，RRF 按倒数排名融合把 Hit@1 提至 **91.30%（+13.04pp）**、MRR 提至 **0.9348**，且耗时仅 244ms。
10. **RRF 和 Cross-Encoder Rerank 有什么区别？为什么选 TopK=3？**  
    → RRF 是无模型的排名融合，延迟几乎为 0；Cross-Encoder 将 Query 与文档拼接做全注意力重打分，关键词覆盖率从 94.57% 提到 95.29%，但延迟增至 ~1s，需要按延迟预算开关。消融实验证明 Hybrid 在 TopK=2~3 时 Hit@K 与 MRR 已饱和，TopK=5 只增加 Token 噪声。
11. **你们怎么评估 RAG 效果？真实分数和 Bad Case 是什么？**  
    → 基于 4 份真实 PDF 构建 50 题评测集，接入官方 `ragas 0.4.4`（百炼裁判 + 本地 Ollama Embedding），46 道库内题实测 Context Recall **0.9819**、Precision **0.9855**、Faithfulness **0.9109**、Answer Relevancy **0.7693**。低分复盘发现跨章节组合法规题易漏次要罚则（可引入子问题拆分），模型补充通俗算例会拉低语句级忠实度（可收紧生成 Prompt）。
12. **LangGraph ReAct 子图怎么防止死循环和历史消息污染？**  
    → 子图内部限制 `MAX_TOOL_ROUNDS = 3`（达上限强制换无工具模型汇总）+ 主图配置 `recursion_limit = 10` 双重兜底；对外历史接口过滤 `ToolMessage` 和含 `tool_calls` 的中间 `AIMessage`，前端只渲染干净对话与挂起确认草稿。
