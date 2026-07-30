# DFX 运行时维测控制面 — 优秀代码评审说明

> 代码根目录：`vllm_ascend/dfx/`  
> 配套设计：`docs/zh/design/dfx_design.md` 等  
> 本文按「功能简介 → 框架流程 → 关键片段 → 亮点 → 源文件」组织，供优秀代码评审使用。

---

## 一、功能简介

### 1.1 要解决什么问题

大模型推理在 Ascend + vLLM 上长期运行时，需要在**不中断服务**的前提下：

1. **在线发现异常**：投机解码接受率异常、输出 token/logprob 异常（乱码 / 重复 / NaN 等）；
2. **按需抓取精度数据**：触发 msprobe dump，供离线对比与定位；
3. **热更新维测开关**：日志级别、检测器阈值、dump 配额等可改 JSON 即生效；
4. **在分布式下保持正确**：DP/PP/TP、同步/异步调度下，config 广播与 dump 齐步不能死锁、不能漏 dump。

### 1.2 模块定位

DFX（本仓定义为 Design for eXcellence 观测面）是挂在 v1/v2 Model Runner 上的**薄编排层 + 五组件实现**：

| 组件 | 类 | 职责 |
|------|----|------|
| Runtime Config | `DfxRuntimeConfig` | 一份 JSON；file / world-broadcast 热更新 |
| Detector | `AnomalyDetector` 子类 | 只产出 `AnomalyAlert`，不直接开 dump |
| Dump | `Dumper` | msprobe 生命周期 + pending-OR 齐步 |
| Report | `DfxReportWriter` | 异常短记录落盘 |
| Processor | `DfxProcessor` | Runner 侧 Facade，统一 hooks |

Runner **只**持有 `self.dfx = DfxProcessor(self)`，在 `execute_model` / `sample_tokens` / async `get_output` 调用薄接口，避免维测逻辑散落。

### 1.3 必要背景

- **异步调度**：采样先写 `-1` 占位，D2H 后才有真 token；检测必须在 `get_output()` 之后，dump 常只能 arm 到「下一步」forward。
- **TP 集体通信**：任一 rank 单独 `all_reduce` 或跳过 world broadcast 都会挂死同伴。
- **msprobe**：外部精度工具；DFX 通过改 dump 配置、`start`/`finalize` 控制抓数窗口。

---

## 二、设计框架 / 流程

### 2.1 静态结构（类关系）

```text
                    ┌─────────────────┐
                    │  NPUModelRunner │  (v1 / v2)
                    │  self.dfx       │
                    └────────┬────────┘
                             │ Facade
                    ┌────────▼────────┐
                    │  DfxProcessor   │
                    │  DetectorRegistry│
                    └───┬───┬───┬───┬─┘
           ┌────────────┘   │   │   └────────────┐
           ▼                ▼   ▼                ▼
   DfxRuntimeConfig      Detector*           Dumper
   (JSON sync)      Spec / Token / Manual    DumpPhase
           │                │                   │
           │                │ AnomalyAlert      │
           │                └─────────┬─────────┘
           │                          ▼
           │                   DfxReportWriter
           │                   (redact + ms/pid name)
           └──────── apply_ascend_log_level ──► logger
```

**已用设计模式（与评审维度对应）：**

| 模式 | 落点 |
|------|------|
| Facade | `DfxProcessor` 对 Runner 暴露 `refresh_config` / `check_*` / `sync_dump_pending_or` |
| Strategy + Registry | `DetectorRegistry` 注册多种 `AnomalyDetector`，统一产出 `AnomalyAlert` |
| Template Method（钩子） | `AnomalyDetector`（ABC）`refresh_from_config` / `clear_finished` / `on_alert_armed` / `_precheck` |
| Command / Event | `AnomalyAlert` 作为「检测结果命令」，由 Processor 路由到 Dump / Report |
| Explicit FSM（视图） | `DumpPhase`：`idle` / `pending` / `active`（`Dumper.dump_phase`） |
| Adapter | legacy `dynamic_dump_config` → JSON sections；msprobe ILL 结果 → `AnomalyAlert.from_ill_result` |
| Context Manager | 配置文件 `fcntl` 锁；msprobe dump 配置锁 |
| Deferred + Barrier | pending dump + TP `all_reduce` OR（跨 rank 齐步激活） |

### 2.2 运行时主流程（一步推理）

```mermaid
sequenceDiagram
    participant R as ModelRunner
    participant P as DfxProcessor
    participant C as DfxRuntimeConfig
    participant D as Detector
    participant U as Dumper
    participant W as ReportWriter

    Note over R,C: execute_model 入口（全 rank）
    R->>P: refresh_config()
    P->>C: sync_dfx_config / maybe_reload
    Note over C: broadcast: all_reduce(due)→rank0读文件→broadcast_object
    P->>U: apply_dfx_config / sync limits
    R->>P: sync_dump_pending_or(allow_arm)
    P->>U: TP all_reduce(OR pending)
    alt pending_sum>0 且 allow_arm
        U->>U: _activate_msprobe_dump
    end

    R->>U: start_dump_data()
    R->>R: forward / sample
    R->>U: finalize_dump_data()

    Note over R,W: sample / async get_output
    R->>P: check_spec / check_token_logprobs
    P->>D: check_all(...)
    D-->>P: list[AnomalyAlert]
    P->>U: handle_anomaly_alert
    Note over U: async/TP>1 仅 arm pending，下步 OR 再激活
    P->>W: write(report)
```

### 2.3 为何拆成两段 sync（关键正确性约束）

```text
refresh_config()          ← world 集体；Early PP 也必须参加
sync_dump_pending_or()    ← 仅 last-PP 的 TP；禁止与 config sync 合并
```

若把「跳过 early-PP 的 config reload」误当成优化，会在 `broadcast_object` 上死锁。代码与注释强制两段拆分，这是分布式场景下的核心设计决策。

### 2.4 关键函数一览（便于对照源码）

| 阶段 | 函数 | 文件 |
|------|------|------|
| 编排入口 | `DfxProcessor.refresh_config` | `processor.py` |
| Dump 齐步 | `Dumper.sync_dump_pending_or` | `dumper.py` |
| Config 广播 | `DfxRuntimeConfig._maybe_reload_broadcast` | `runtime_config.py` |
| 检测 | `SpecAcceptanceDetector.check_all` 等 | `detector/*.py` |
| 告警路由 | `DfxProcessor._handle_alert` | `processor.py` |
| 开 dump | `Dumper.enable_msprobe_dump_if_needed` | `dumper.py` |
| Dump 窗 | `Dumper.start_dump_data` / `finalize_dump_data` | `dumper.py` |

---

## 三、关键代码片段

### 3.1 五层架构约定（包入口）

检测与 dump **解耦**：Detector 只返回 `AnomalyAlert`，由 Processor 调用 `Dumper.handle_anomaly_alert`。

```16:27:vllm_ascend/dfx/__init__.py
"""DFX (design for eXcellence) observability.

Five components:
1. Runtime config — shared JSON + world broadcast (``DfxRuntimeConfig``)
2. Detector — anomaly checks returning ``AnomalyAlert``
3. Dump / observability — msprobe dump + ``ascend_log`` / metrics / trace
   switches (``Dumper``; metrics/trace interfaces reserved for later wiring)
4. Report — short anomaly records under ``dfx/report`` (``DfxReportWriter``)
5. Processor — runner hooks wiring the above (``DfxProcessor``)

Call chain: model runner → ``DfxProcessor`` → detector → ``AnomalyAlert`` →
``Dumper.handle_anomaly_alert`` (+ report).
"""
```

### 3.2 Facade：Runner 只构造 Processor

```44:77:vllm_ascend/dfx/processor.py
class DfxProcessor:
    """Processes DFX step events: config → detect → dump/report (and later log/trace)."""

    def __init__(self, runner: Any) -> None:
        ...
        self.dumper = Dumper(...)
        self.report_writer = DfxReportWriter(dfx_config.report_dir)
        self.spec_detector = SpecAcceptanceDetector(...)
        self.token_logprob_detector = TokenLogprobDetector(...)
        self.manual_dump_detector = ManualDumpDetector(...)
```

### 3.3 集体安全的 Dump OR（可靠性核心）

要点：

- last-PP **始终**参加 OR（即使本地无 pending），避免同伴挂在 `all_reduce`；
- dummy/capture 传 `allow_arm=False`：仍通信，不激活、不吞掉 pending；
- 激活失败保留 pending，不误消耗配额黑名单。

```568:638:vllm_ascend/dfx/dumper.py
    def sync_dump_pending_or(self, *, allow_arm: bool = True) -> bool:
        """Align dump among last-PP TP ranks (dump OR only; no config sync).
        ...
        ``allow_arm``: False on dummy/capture — last-PP TPs still join the
        all_reduce (avoid deadlock) but do not activate or clear pending.
        """
        ...
        # Always join OR on last-PP (even if local pending is false /
        # anomaly detectors are off). A peer with dump_once pending must not
        # hang alone in all_reduce.
        local = 1 if self._pending_dump else 0
        pending_t = torch.tensor([local], dtype=torch.int32)
        if tp_group.world_size > 1:
            torch.distributed.all_reduce(pending_t, group=tp_group.cpu_group)
        ...
        if not allow_arm:
            return False
        ...
        if not self._activate_msprobe_dump(...):
            if self._pending_dump:
                logger.error("... keep pending")
            return False
```

### 3.4 Config 热更新：due 对齐 + 文件权威

```735:793:vllm_ascend/dfx/runtime_config.py
    def _maybe_reload_broadcast(self, world) -> bool:
        """Rank0 reads JSON; all ranks all_reduce(due) then broadcast_object."""
        due_local = 1.0 if ((not self._initial_broadcast_done) or (...)) else 0.0
        due_t = torch.tensor([due_local], dtype=torch.float32)
        torch.distributed.all_reduce(due_t, op=ReduceOp.MAX, group=world.cpu_group)
        if due < 0.5:
            return False
        if world.is_first_rank:
            changed = self.reload(force=False)
            payload = {"version": ..., "data": deepcopy(self._data)}
        payload = world.broadcast_object(payload, src=0)
        ...
```

### 3.5 Detector 基类：单一职责边界

```26:30:vllm_ascend/dfx/detector/base.py
class AnomalyDetector:
    """Base detector: inspects outputs and returns ``AnomalyAlert`` values.

    Does **not** arm dump — the model runner calls ``Dumper.handle_anomaly_alert``.
    """
```

### 3.6 关键数据结构

| 结构 | 作用 |
|------|------|
| `AnomalyAlert` | 不可变告警 DTO：`req_id` / `anomaly_type` / 阈值 / `detail` / 是否跳过 related 检查 |
| `_pending_dump` + `_pending_dump_skip_quota` | 跨步、跨 rank 的延迟激活状态 |
| `_dump_needs_forward` / `_dump_forward_seen` | 隐式状态机：禁止「刚 enable 就被同一步 finalize 关掉」 |
| `deque` 滑动窗（spec / token） | 有界历史，阈值与配置热更新对齐 |
| JSON sections：`dump` / `ascend_log` / `detector` / `metrics` / `trace` | 控制面与数据面分离 |

---

## 四、亮点说明

下面按评审常用质量属性组织；每条均可在上节框架与片段中定位。

### 4.1 运行期 — 可靠性（容错 / 健壮）

1. **集体通信不变量显式化**  
   Config sync（world）与 Dump OR（last-PP TP）强制拆分；注释 + API 文档双重强调，降低「优化跳过 early PP」导致死锁的概率。

2. **异步 + 多 TP 的 pending-OR**  
   检测常在 TP0 / `get_output` 完成；不立即改 dump 配置，而是 arm pending，下一步入口 OR 后全体激活，避免「半集群 dump、半集群未 dump」的精度对比失效。

3. **Dump 生命周期防抖**  
   `_dump_needs_forward`：enable 后必须见到真实 dump-forward 才 disable，避免 async 中途 enable → 同一步 finalize 立刻关掉，抓不到异常步。

4. **配额与失败路径**  
   配额在成功 activate 后才消费；activate 失败保留 pending、不把 req 永久拉黑。`dump_once` 可跳过 max_times/cooldown。

5. **配置落盘竞态**  
   leader 写盘、非 leader 不删默认路径 JSON；`save` 先读盘再合并，避免内存陈旧覆盖他人热改；文件锁 + tmp `os.replace` 原子替换。

6. **软失败**  
   ILLDetector / report 写盘失败打日志不拖垮 serving；debugger 缺失时检测与 dump 有明确 skip 理由。

### 4.2 运行期 — 高效

1. **热路径早退**：`can_run_anomaly_detection`、mtime 未变、reload interval、detector `_precheck` 多层短路。  
2. **日志节流**：`info_once`、短周期 INFO 节流、stride 填充走 DEBUG，避免 TP0 刷屏拖慢导致 peer hang。  
3. **禁止危险日志**：`start_dump_data` 明确不打全量 token（collective 前同步会拖死集群）。  
4. **检测与 dump 配额解耦**：`max_times=0` 可关 dump 仍可观测短日志，避免「为省配额关掉检测」。

### 4.3 开发期 — 可读性 / 可维护性

1. **五层 + Facade**：Runner 改动面小，v1/v2 共用 `DfxProcessor`。  
2. **命名与前缀**：`[DFX sync]` / `[Anomaly *]` 便于检索；阶段 enter/leave 成对，利于分布式问题定位。  
3. **单一职责边界清晰**：Detector 不碰 dump；Dumper 不写 report；Config 不碰 msprobe 生命周期。  
4. **中文设计文档齐全**：总览 / dumper / token_logprob / async 时序分册，降低新人理解成本。

### 4.4 开发期 — 可测性

1. Detector 纯返回 Alert，便于单测不拉起 msprobe。  
2. UT 覆盖：`test_dfx_config.py`（热更 / leader / broadcast mock）、`test_dfx_processor.py`（编排）、`test_dumper.py`（pending / quota / finalize 窗口）。  
3. 关键路径可打桩：`world.broadcast_object`、`get_pp_group` / `get_tp_group`、`set_msprobe_dump_state`。

### 4.5 设计原则体现

| 原则 | 体现 |
|------|------|
| SRP | Config / Detect / Dump / Report / Process 分文件 |
| OCP（部分） | 新增检测器主要新增子类 + Processor 挂接；Alert 路由稳定 |
| DIP（部分） | Runner 依赖 Processor 抽象 hooks，而非直接依赖 msprobe API |
| 接口隔离 | Runner 只见少数 step API；Dumper 内部集体细节不下沉到 Detector |

### 4.6 与「优秀代码」评审的对标总结

| 维度 | 当前得分点 | 后续可选 |
|------|------------|----------|
| 高效 | 早退、节流、有界窗；broadcast 无变更只传 version 指纹 | spec 窗可再压内存 |
| 可靠 | 集体不变量、pending-OR、落盘竞态；报告 ms+pid 文件名 | 多 engine 外置 DP 共享盘约定 |
| 可读 | 分层、前缀日志、`DumpPhase`、设计文档 | `Dumper` 仍可按 Session/Quota 再拆 |
| 可维护 | Facade、`DetectorRegistry`、ABC 钩子、公开 dump API | — |
| 可测 | config / processor / dumper OR / TokenLogprob UT | runner 集成序测 |
| 安全 | JSON 校验、路径软沙箱、`report.redact_token_ids` | 更严 path allowlist（可选） |
| 模式 | Facade / Strategy+Registry / Command / Barrier / FSM 视图 | — |

---

## 五、源文件

评审请以仓库路径为准（勿整文件粘贴进材料时可写「见附件 / 仓库」）：

### 5.1 核心实现

```text
vllm_ascend/dfx/
├── __init__.py                 # 对外导出与架构说明
├── dfx_types.py                # DumpPhase 枚举
├── processor.py                # DfxProcessor（Facade + DetectorRegistry）
├── runtime_config.py           # DfxRuntimeConfig（热更新 / 广播指纹）
├── dumper.py                   # Dumper（msprobe + pending-OR + DumpPhase）
├── report.py                   # DfxReportWriter（脱敏 + ms/pid 文件名）
├── templates/dfx_config.json   # 默认 JSON schema（含 report）
└── detector/
    ├── __init__.py
    ├── base.py                 # AnomalyDetector（ABC）
    ├── registry.py             # DetectorRegistry
    ├── alert.py                # AnomalyAlert
    ├── spec_acceptance.py      # 投机接受率
    ├── token_logprob.py        # token/logprob + ILLDetector
    └── manual_dump.py          # dump_once
```

### 5.2 挂接与配置

```text
vllm_ascend/ascend_config.py              # 构造 DfxRuntimeConfig、非 Worker 后台 reload
vllm_ascend/logger.py                     # apply_ascend_log_level
vllm_ascend/worker/model_runner_v1.py     # v1 hooks
vllm_ascend/worker/v2/model_runner.py     # v2 hooks
vllm_ascend/sample/sampler.py             # 采样侧配合（若有）
```

### 5.3 测试与文档

```text
tests/ut/test_dfx_config.py
tests/ut/test_dfx_processor.py
tests/ut/test_dumper.py
tests/ut/test_token_logprob_detector.py
docs/zh/design/dfx_design.md
docs/zh/design/dumper_design.md
docs/zh/design/token_logprob_anomaly_design.md
docs/zh/design/async_scheduling_design.md
docs/zh/design/dfx_excellent_code_review.md
docs/source/user_guide/configuration/additional_config.md
```

### 5.4 建议附带演示材料（评审现场）

1. 默认 JSON + 热改 `dump.max_times` / `detector.*` 截图或日志（`[ascend_log] applied` / `[DFX runtime_config]`）。  
2. async + TP=2 下 pending-OR 的 `[DFX sync]` DEBUG 时序。  
3. 一次异常 → report 一行（可见 `redacted=true`）+ msprobe dump 目录的对应关系。

---

## 附录：优化落地状态与后续

### 已落地（本轮）

| 项 | 状态 | 说明 |
|----|------|------|
| A1 TokenLogprob UT | ✅ | `tests/ut/test_token_logprob_detector.py` |
| A2 pending-OR UT | ✅ | `test_dumper.py`：激活 / `allow_arm=False` / 失败保 pending |
| A3 DetectorRegistry | ✅ | `detector/registry.py`；Processor `refresh_all` / `clear_finished` |
| A4 公开 dump API | ✅ | `sync_dump_limits_from_config` / `dump_rank_tag` |
| B2 DumpPhase | ✅ | `dfx_types.DumpPhase` + `Dumper.dump_phase` |
| B4 报告文件名 | ✅ | `anomaly_<ms>_pid<pid>.log` |
| B5 路径/脱敏 | ✅ | 路径软沙箱告警；`report.redact_token_ids`（默认 true） |
| C1 broadcast 指纹 | ✅ | 无变更时 `data=None`，只广播 version |
| C3 metrics/trace | ✅ | 明确 reserved；ready 日志不再刷 metrics/trace；保留配置段 |

### 仍可选（未做大拆分，避免过度工程）

| 项 | 说明 |
|----|------|
| B1 拆分 Dumper 文件 | 可用 `DumpPhase` + 公开 API 答辩；物理拆分留作后续 |
| B3 ManualDump rank 统一 | 行为正确（OR 对齐），策略文案可再统一 |
| C2 spec 窗只存统计 | 性能优化项 |
| C4 进一步砍 INFO | 已收敛 ready 日志；异常路径 INFO 仍保留便于现场 |

### 答辩边界

- 外置多 engine DP 需共享 JSON 路径，单 engine 内 world broadcast 已覆盖。  
- `fcntl` 面向 Linux/NPU 部署，符合 Ascend 产品形态。  
- msprobe 为可选依赖：未安装时检测/dump 降级，不阻断推理。  
- 配置路径在 cwd 外仅 **warning**（共享 NFS 场景常见），不以硬拒绝破坏多机部署。

---

*文档版本：与 `vllm_ascend/dfx/` 当前实现同步；细节以源码与 `docs/zh/design/` 为准。*
