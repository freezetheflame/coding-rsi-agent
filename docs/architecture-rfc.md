# Coding-Specialized RSI Agent Harness — System Architecture RFC (v1.0)

> **定位**：面向真实软件工程（SWE-bench 完整版 2,519 题）的高性能 Coding 特化 Agent Harness + 自举式递归自我改进（Self-Hosting RSI）框架。
> **设计锚点**：融合 **MiniMax Code**（Token/Attention 效率建模、Prefix Freeze、按需回查、90/10 路由、双速门禁）、**DeepSeek Harness**（Capability Seam、事件流水线、`Model-visible means logged`）、**Pi**（极简微内核、会话树、Agent 改自己）、**Claude Code**（分级压缩漏斗、确定性 `Stop` 钩子、Sidechain 隔离）与 **Codex**（保留推理、增量环境更新、`git worktree` 隔离）的工业级实践。

---

## 1. 设计目标与硬性约束

### 1.1 课程验收底线（不可妥协的运行时不变量）
1. **三版本演化严格隔离**：`src/` 仅存放 V0 源码；`changes/1.patch`（V0→V1）和 `changes/2.patch`（V1→V2）是以 `src/` 为根目录的 `git diff`；`run.py` 能按指定版本（`V0`/`V1`/`V2`）动态在隔离副本上应用补丁并运行单题。
2. **控制变量**：V0/V1/V2 共享同一份 `config.json`（`model`、`params`、`limit`、`metric`）。Harness 内部可调优策略默认值定义在 `src/agent_harness/policies/`，以确保 RSI 调优完整沉淀于 `1.patch` / `2.patch`。
3. **数据划分与规模**：
   - `dev_round_1`（113 题，V0）→ RSI Round 1 → V1
   - `dev_round_2`（112 题，V1）→ RSI Round 2 → V2
   - `test`（2,294 题，V0 与 V2 各自从相同 `base_commit` 与空会话运行）
   - `results.jsonl` 精确包含 **4,813 行**；测试集严禁用于指导改进。
4. **日志与指标刚性协议**：
   - `runs.jsonl` 每执行一步写一行，`step` 从 `1` 连续编号；`action` 与 `target` 必为字符串（无对象填 `""`）。
   - 所有成功的 `read` 操作（`action == "read"` 且 `result.status == "ok"`）必须在 `target` 写入 `"相对路径:起始行-结束行"`（统一 POSIX `/`），在 `result.hash` 写入内容哈希（SHA-256 前 8 位）。
   - 主指标 `metric = "repeat_reads"`：按 `(task_id, version)` 统计 `(target, hash)` 均相同的成功读取从第 2 次起的累计次数；有日志无重复填 `0`，`steps == 0` 时填 `null`。
   - **Parallel Tool Calls 与 `limit` 严格对齐**：将 `limit` 定义为最大动作步数（action step budget）。单轮 LLM 响应若并发发出 $m$ 个 `tool_calls`，仍只消耗 1 次 LLM 请求（享有全部 Token/缓存收益），但每执行 1 个工具调用按序占 1 个 `step`，到达 `limit` 时精确截断并以 `stop = "limit"` 终止，恒保 `stop == "limit" => steps == config["limit"]`。
   - `Stop Gate` 拦截 `finish` 时记 `action="finish"`, `result={"status": "error", ...}` 并计入步数继续运行；放行时记 `result={"status": "ok"}`, `stop="finish"` 并计入步数。

### 1.2 实测环境与 API 协议基准
- **实测网关**：`https://api.freezetheflame.cc`（仅通过环境变量 `NEWAPI_KEY` 注入，严禁入库或打印）。
- **主力模型**：`qoder-cn/dmodel`（DeepSeek-V4-Pro），反代渠道需严格控制并发与 RPM（令牌桶限流 + SSE 流式 + 长读超时）；同时保留模型配置可切换性（如 `subq-savant-1.4` 固定 `temperature=1` 画像）。
- **已验证协议特性**（实测 HTTP 200）：
  - **OpenAI Chat Completions** (`/v1/chat/completions`)：支持 Parallel Tool Calls，返回 `message.reasoning_content`、`usage.prompt_tokens_details.cached_tokens`、`usage.completion_tokens_details.reasoning_tokens`。
  - **OpenAI Responses** (`/v1/responses`)：支持 Parallel Tool Calls，返回结构化 `output`（`reasoning` / `message` / `function_call`），实测服务端 Prefix Cache 命中率达 96.7%。

---

## 2. 系统总体分层与目录架构

采用 **“铁打的微内核 + 动态钩子注册表 + 能力接缝”** 设计：

```text
├── config.json                     # 课程三版共用配置
├── run.py                          # 单题运行入口（支持 V0/V1/V2 补丁隔离加载）
├── README.md                       # 安装、环境变量、运行说明
├── pyproject.toml                  # Python 3.11+ 项目配置
├── docs/
│   └── architecture-rfc.md         # 本文档
├── changes/                        # RSI 产出的框架补丁（以 src/ 为根目录）
│   ├── 1.patch                     # V0 -> V1
│   └── 2.patch                     # V1 -> V2
├── src/                            # V0 完整源码
│   └── agent_harness/
│       ├── types.py                # 强类型不可变数据契约
│       ├── config.py               # 配置加载与路径解析
│       ├── core/                   # 【微内核】能力接缝、事件总线、主循环、版本补丁加载
│       │   ├── seams.py
│       │   ├── pipeline.py
│       │   ├── engine.py
│       │   └── versioning.py
│       ├── storage/                # 【存储与投影】SQLite WAL 事件树 + JSONL 确定性投影
│       │   ├── sqlite_store.py
│       │   └── projector.py
│       ├── llm/                    # 【模型分派网关】双协议适配、模型画像、限流重试、角色路由
│       │   ├── profiles.py
│       │   ├── gateway.py
│       │   └── router.py
│       ├── tools/                  # 【Coding 工具链】路径沙箱、AST 导航、4级编辑内核、跨平台 Shell
│       │   ├── registry.py
│       │   ├── fs_provider.py
│       │   ├── ast_nav.py
│       │   ├── edit_kernel.py
│       │   ├── shell_provider.py
│       │   └── builtin.py
│       ├── policies/               # 【动态策略层 —— RSI 主战场】
│       │   ├── __init__.py
│       │   ├── defaults.py         # 可配置策略阈值（放入 src/ 以便 RSI 通过 patch 演进）
│       │   ├── context_builder.py  # Prefix Freeze + 分级折叠 + 约束账本 + 增量 Notice + 摘要压缩
│       │   ├── observation.py      # 截断外置落盘 + 截断恢复指引
│       │   ├── stall_guard.py      # 停滞检测与重复动作纠偏
│       │   ├── safety_guard.py     # PreToolUse 危险命令与路径边界护栏
│       │   └── stop_gate.py        # 确定性防早退门禁
│       ├── orchestration/          # 【任务调度与工作区池】
│       │   ├── workspace_pool.py   # Bare Repo + git worktree 毫秒级隔离
│       │   ├── manifest.py         # SWE-bench 题单加载适配层
│       │   └── batch_runner.py     # 4,813 题异步队列、按 repo 分组调度、水位线断点续跑
│       └── rsi/                    # 【递归自我改进子系统】
│           ├── miner.py            # SQL 轨迹挖掘、指标聚合与失败模式聚类
│           ├── improver.py         # improve(): Self-Hosting 自举改 src/ 副本
│           └── verifier.py         # Gate 1 (pytest 不变量) + Gate 2 (金丝雀切片非劣性验证)
├── scripts/
│   ├── verify_submission.py        # 提交包全量自动化校验器
│   └── package_submission.py       # 生成合规 <学号>.zip
└── tests/                          # 单元测试与课程不变量回归套件
```

---

## 3. 六大核心子系统详细设计

### 3.1 模块 A：微内核与动态事件流水线（`core/`）
- **Capability Seams（能力接缝）**：使用 Python `Protocol` 定义四条核心接缝，确保跨平台且可无缝替换实现：
  1. `LLMProvider`：统一异步推理调用（可换 Chat Completions / Responses / Mock）。
  2. `WorkspaceFS`：工作区文件读写与路径规范化（强制禁止越出 repo root，一律输出 POSIX `/`）。
  3. `ShellExecutor`：隔离命令执行（`LocalSubprocessExecutor` 跨平台进程组强杀 / `DockerShellExecutor`）。
  4. `SymbolExtractor`：代码符号提取（默认 Python `ast`，支持按后缀注册 `tree-sitter` 或多语言扩展）。
- **动态钩子注册表（`HookRegistry`）**：所有策略按优先级注册到显式事件点，支持中止、改写上下文或注入尾部 Notice：
  - `task/start` → `step/pre_assemble` → `context/build` → `llm/pre_request` → `llm/post_response` → `tool/pre_exec` → `tool/post_exec` → `stop/check` → `step/end` → `task/end`。
- **版本补丁加载（`core/versioning.py`）**：当 `run.py --version V1` 或 `V2` 运行时，将 `src/` 复制到隔离缓存目录并依次执行 `git apply changes/1.patch`（及 `2.patch`），随后从该隔离源码树动态加载执行，确保不污染 `src/`。

### 3.2 模块 B：历史存储与上下文工程（`storage/` + `policies/context_builder.py`）
#### SQLite（WAL 模式）Schema 设计
遵循 **Model-visible means logged** 与 Pi 树状会话设计：
1. `runs` 表：`(run_id PK, task_id, version, status, stop_reason, steps, metric_name, metric_value, patch, total_prompt_tokens, total_cached_tokens, total_completion_tokens, total_reasoning_tokens, llm_calls, started_at, finished_at, error_message, is_official)`。
   - 唯一索引/视图确保每个 `(task_id, version)` 仅有一条 `is_official = 1` 的正式运行记录。
2. `events` 表：`(event_id PK, run_id FK, parent_event_id, branch_id, seq, step, event_type, role, action, target, status, content_hash, payload_json, raw_output, created_at)`。
   - `event_type` 涵盖 `llm_request`、`llm_response`、`tool_call`、`tool_result`、`notice`、`compaction`、`plan_update`、`sidechain_summary`。
   - `raw_output` 保留未截断完整工具输出，供 `read_log(event_id, start, end)` 按需回查和 RSI 深度归因。
3. `task_queue` 表（用于 4,813 题断点续跑）：`(task_id, version, repo, env_key, split, status, worker_id, attempts, heartbeat_at, last_run_id, updated_at)`。

#### 上下文构建器（`build_context`）—— Prefix Freeze + 分级漏斗
1. **Window-Frozen Prefix（窗口内 100% 字节不变）**：
   - `System Prompt`（极简规则 + 核心工作流契约）+ 静态 `Tool Schemas` + `Problem Statement`（首条 user message）在整个 Compaction Window 内绝不修改。
2. **不可压缩 Constraint Ledger（约束账本，≤ 500 tokens）**：
   - 存储当前修复方案（Plan）、已改动文件列表、已验证的测试命令与最新失败要点。仅在跨 Compaction Window 重建头部或在末尾按增量变更注入。
3. **分级压缩漏斗（所有阈值定义在 `policies/defaults.py`）**：
   - **Level 0（实时外置截断）**：单次工具输出超过字符/行数阈值（默认 120 行 / 6,000 字符），完整内容存入 SQLite `events.raw_output`，模型视野仅保留头尾关键行 + `[Output truncated: N lines saved as event #<id>. Use read_log(event_id=<id>, start=..., end=...) to inspect]`。
   - **Level 1（零 LLM 成本观察折叠）**：距离当前轮超过 $W_{\text{fold}}$ 轮的大型旧观察（特别是已被 `edit` 覆盖的旧文件读取或大段 `search` 输出），折叠为 1 行指针（保留 `event_id` 随时可回查）；注意为保 Prefix Cache，折叠只在触发 Compaction 换窗口时统一执行，窗口内不回改旧消息字节！
   - **Level 2（结构化 Handoff 摘要压缩）**：当估算上下文超过高水位线 $T_{\text{compact}}$ 时，调用 `COMPRESSOR` 角色将早期轮次压缩为结构化 Handoff 摘要，连同 Constraint Ledger 和最近 $N_{\text{keep}}$ 轮原始对话（保留 reasoning）开启新的 Compaction Window。
4. **尾部增量 Notice（Codex 风格）**：
   - 环境状态变化（`cwd` 变更、文件修改失效提醒）、停滞警告、剩余步数紧迫提醒（如仅剩最后 3 步提醒收敛提交）全部以轻量 Notice 附着于最新一轮 tool result 尾部，永不破坏前缀缓存。

### 3.3 模块 C：模型分派与推理网关（`llm/`）
- **双协议原生适配**：
  - `OpenAIChatAdapter`（`/v1/chat/completions`）：支持 SSE 流式拼接 `delta.content`、`delta.reasoning_content`、`delta.tool_calls` 与 `stream_options={"include_usage": true}`；多轮工具调用内保留 `reasoning_content`。
  - `OpenAIResponsesAdapter`（`/v1/responses`）：原生解析 `reasoning` / `message` / `function_call` 输出项，发送 `function_call_output` 与历史 items。
- **ModelProfile 与限流保护**：
  - 内置 `qoder-cn/dmodel`（流式必开、read timeout 240s、默认保守并发 `concurrency=2`、最小间隔/令牌桶 `rpm=15` 可调）、`qoder-cn/mmodel_latest`、`subq-savant-1.4`（强制 `temperature=1.0`）画像。
  - 针对 429 / 502 / 503 / 504 / 断流执行指数退避 + 抖动重试。
- **RoleRouter**：
  - 逻辑角色：`SOLVER`、`EXPLORER`、`COMPRESSOR`、`REVIEWER`。
  - **课程模式（默认）**：全部绑定至 `config.json["model"]`，且 `EXPLORER` 产生的只读工具步数或直接共享总 `limit` 预算，绝不突破规则；**工业扩展模式**支持按角色绑定异构模型（90/10 成本优化）。

### 3.4 模块 D：进程、沙箱与 4,813 题任务调度（`tools/shell_provider.py` + `orchestration/`）
- **跨平台隔离进程组执行器（`LocalSubprocessExecutor`）**：
  - Linux/WSL2：`start_new_session=True` + 超时 `os.killpg(pgid, SIGKILL)`；
  - Windows：`CREATE_NEW_PROCESS_GROUP` + 超时 `taskkill /PID <pid> /T /F`；
  - 双超时保护：`idle_timeout_sec`（默认 45s 无新输出即判挂起）+ `hard_timeout_sec`（默认 120s 硬超时）；
  - 内存输出上限（默认 2MB，超限停止吸取并截断保护进程内存）；
  - 自动跟踪持久化 `cwd` 与允许的环境变量字典。
- **Docker 容器执行器（`DockerShellExecutor`）**：
  - 通过 `docker exec` 在目标容器内执行并挂载 worktree，支持按 `(repo, env_key)` 复用容器池或在完成同组任务后回收镜像。
- **工作区池（`WorkspacePool`）**：
  - 本地维护 Bare Repo 缓存（WSL2 原生 ext4 目录），每题通过 `git worktree add --detach` 毫秒级检出 `base_commit`，结束时以 `git diff --binary`（及新建文件 `git add -N` 处理）导出标准完整补丁，随后强制清理 worktree。
- **批处理调度器（`BatchOrchestrator`）**：
  - 按 `(repo, env_key)` 局部性排序出队；SQLite 水位线持久化状态；重启时自动回收孤儿运行记录与残留 worktree；实时输出进度、缓存命中率、异常率与 ETA。

### 3.5 模块 E：Coding 特化工具链与编辑内核（`tools/` + `policies/`）
保持极低工具持有税，提供 8 个正交核心原语（支持原生 Parallel Tool Calls）：

| 工具名 | 作用 | `runs.jsonl` 映射规范 |
| :--- | :--- | :--- |
| `search` | 混合搜索（优先 `rg`，无则纯 Python 降级），支持正则/路径/类型过滤 | `action="search"`, `target="<query>"` |
| `outline` | AST 符号导航（Python `ast` 默认，多语言可扩展），输出类/函数签名及起止行号 | `action="outline"`, `target="<rel_path>"` |
| `read` | 带行号精准读取片段 + 总行数提示 | `action="read"`, `target="<rel_path>:<start>-<end>"`, `result.hash="<sha256[:8]>"` |
| `edit` | 4 级容错 Anchored Search-Replace / 创建文件 + 写前 Python AST 语法预检 | `action="edit"`, `target="<rel_path>"` |
| `run` | 隔离进程组执行测试/复现/Git 命令 + 截断外置与恢复指引 | `action="run"`, `target="<command>"` |
| `read_log` | 按 `event_id` 与行范围按需回查被截断/折叠的完整输出 | `action="read_log"`, `target="event:<id>:<start>-<end>"` |
| `plan` | 写入/更新结构化修复方案到 Constraint Ledger（方案先于编码） | `action="plan"`, `target=""` |
| `finish` | 触发确定性 `Stop Gate`（校验非空 diff、语法合法、改后已验证）并结束 | `action="finish"`, `target=""` |

*(另提供可选 `delegate_explore` 只读探索 Sidechain 工具，默认在配置开关控制下按需启用。)*

### 3.6 模块 F：Self-Hosting RSI 递归自我改进引擎（`rsi/`）
- **`TrajectoryMiner`（SQL 诊断器）**：对上一轮（`V0` on `dev_round_1` / `V1` on `dev_round_2`）SQLite 日志运行多维聚合：
  - `repeat_reads` 分布与重复读成因分类（未缓存重读、编辑后缓存失效、截断翻页重读、跨步遗忘）；
  - `edit` 失败模式分布、工具错误热点、停滞与 `Stop Gate` 触发统计、Token/缓存命中率、`stop` 分布；
  - 抽取 Top-K 痛点及精确 `[task_id, step]` 典型轨迹片段。
- **`improve(framework_dir, db_path, round_id)`**：
  - 复制当前版本 `src/` 到干净临时 Git 仓库；
  - 启动 **Agent Harness 自身** 作为自改代理（工作区指向该 `src/` 副本），阅读诊断报告与策略源码，提出单一明确假设、修改代码并补充单元测试；
- **`TwoSpeedVerifier`（双速门禁）**：
  - **Gate 1（不变量单测）**：在副本上执行 `pytest`，验证全部协议不变量与核心功能 100% 通过；
  - **Gate 2（金丝雀切片回归）**：在 5–10 道高痛点诊断题上复跑对比，要求目标指标改善且补丁产出/质量满足非劣性门禁；
  - 通过后以 `src/` 为根执行 `git diff` 输出 `changes/1.patch`（或 `2.patch`）及 `changes.jsonl` 证据草稿，交由人工复核后冻结版本。

---

## 4. 验收自检与打包流水线（`scripts/`）

- `scripts/verify_submission.py` 自动校验以下全部硬规则：
  1. 根目录 7 文件 + 2 文件夹文件名、大小写与 UTF-8 编码；无密钥/虚拟环境/题库源码泄漏；
  2. `changes/1.patch` 干净 apply 到 `src/` 得到 V1，`changes/2.patch` 干净 apply 到 V1 得到 V2；
  3. `results.jsonl` 精确 4,813 行（测试模式支持子集校验）、每 `(task_id, version)` 唯一；
  4. `runs.jsonl` 步号连续从 1 开始、每题行数与 `results.jsonl.steps` 一致、`stop == "limit"` 时 `steps == config["limit"]`；
  5. 所有成功 `read` 的 `target` 符合 `^[^\\:]+:\d+-\d+$` 且 `result.hash` 非空，复算 `repeat_reads` 与 `results.jsonl.metric` 逐行精确相等；
  6. `changes.jsonl` 恰好 2 行，且 `before`/`after` 引用的 `[task_id, step]` 在 `runs.jsonl` 中真实存在且批次版本匹配。
