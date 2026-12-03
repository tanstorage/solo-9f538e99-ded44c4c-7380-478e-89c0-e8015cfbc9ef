# 交付核对报告：语音检索批量向量（超限拆组 + 排队 + 数值溢出修复）

日期：2026-12-03（数值溢出修复轮）　分支：`main`　工作区：`/workspace`

本报告对应任务（含本轮新增）：在原有交付（FastAPI 推理 API：`/docs` 一次最多
12 段帧特征、发批号；独立 NumPy HTTP 后端：按组内最长补齐算定长向量、超上限
整组 OOM、可设延迟、单槽队列；OOM 拆组重试且子组排队尾；成功片段不重算且向量
与单段一致；单段超限才失败；批号原序进度/即时取向量；后端分组台账可查；
Docker Compose 启动）之上，**修复推理中的数值溢出**：

> 混批里有极大的有限帧值时，语音推理算完也可能查批号报 500。正负帧恰好抵消
> 时，接口还可能返回非零向量。按原有定义对有效帧求均值，再做固定投影、tanh 和
> 归一化；均值或投影的中间值超出浮点范围时，仍应返回按该定义得到的有限向量。
> 同一段单算和混批的结果在浮点容差内一致，普通输入与原结果的差异也须在同一容差内。

---

## 〇、本轮修复（2026-12-03）

### 0.1 问题复现（修复前）

用 float64 上限 `F=1.7976931348623157e308` 的**有限**帧值，经 HTTP 实测：

| 输入 | 修复前结果 |
| --- | --- |
| `[[F,F,1.0]]`（同号大数，单帧） | 均值求和溢出成 `inf` → `inf-inf` 得 `NaN` → 向量全 NaN（JSON 序列化失败，接口 500） |
| `[[F,F,1.0],[F,-F,1.0]]`（首维应抵消） | 首维均值 = `F`（**未抵消**，因中间 `(Padded*Mask).sum` 顺序先溢出），得到非零单位向量 |
| `[[F,0,-F],[-F,0,F]]`（正负精确抵消） | 直接求和池化的中间值先溢出，按实现路径返回**非零单位向量**（如 `0.1767…`），而非按定义的全 0 |

根因不在输入（输入已被校验为有限），而在**中间求值**：先构造 `(G,Tmax,D)` 补齐
张量再按元素乘 mask 求和、以及 `pooled @ W` 的中间和/积可能超出 float64 范围。

### 0.2 修复方式（定义不变，只改求值）

`backend/app/engine.py`：

- **均值**：不再先补齐再按元素乘 mask 求和，改为**只对该段有效帧**求均值。
  按该段最大绝对值 `s` 缩放后求和、除帧数、再乘回：结果仍等于 `(Σx)/T`，
  但中间和恒在 `[-T, T]`，不会溢出；`s==0` 时均值为 0。这同时保证补齐帧
  不参与池化。
- **投影**：按 `pooled` 的最大绝对值缩放得 `q`，`z' = q @ W` 有界；再算
  `tanh(s * z')`。`s*z'` 超出 float64 范围时得到 `±inf`，`tanh(±inf)=±1`
  正是该定义的极限，仍是有限值；`z'==0`（精确抵消）时结果为 0。
- **归一化**：tanh 输出恒在 `[-1,1]`，范数不会溢出；零向量按 `_NORM_EPS`
  下限处理，得全 0 有限向量。
- **交付闸门**：新增 `assert_deliverable_vectors` / `NonFiniteVectorError`，
  引擎返回前断言“维度正确、所有坐标有限”。

一致性：均值按段自身缩放、投影按段自身行缩放，每段数值路径只取决于该段
自己的帧，与组内其他段/补齐长度无关 → 混批 == 单算；普通量级输入的缩放只
引入 ulp 级舍入（与修复前定义结果 `max_abs_diff < 1e-15`）。

### 0.3 后端与调度端的“成功”口径

- `backend/app/queue.py`：`embed_segments` 结果先过交付闸门（形状、`vector_dim`、
  全部坐标有限），再转 Python float 并二次 `math.isfinite` 检查；任一项不过
  → `status=error`、`code=NON_FINITE_VECTOR`、`vectors=None`，**不写向量**。
  计算异常、输入校验失败分别记 `ENGINE_ERROR` / `INVALID_SEGMENT_INPUT`，
  单组失败不会拖垮单槽 worker。
- `api/app/scheduler.py`：收到 `succeeded` 后逐项校验（向量数、`vector_dim` 为
  正整数、每段长度 == 声明维度、坐标是数值且有限、且与本批已交付维度一致）；
  不通过则不标 done、不改写已交付片段，记 `NON_FINITE_VECTOR` 失败原因。
  `NON_FINITE_VECTOR` 不设为可拆组错误（拆组只会重复失败）：多段组直接整组
  判 failed 并附原因，单段组同样判 failed。
- 仍无法产出时：凭原批号 `GET /api/batches/{id}` 可看到该片段的
  `status=failed` 与 `error="NON_FINITE_VECTOR: …"`，同批已交付片段照常带
  `vector`；不会出现 500。

### 0.4 本轮验证（详见第三节 V6~V9b）

- 单测新增至 **29 项**全过（含大数/抵消/投影饱和/混批一致/交付闸门/非有限输入边界的干净 422）；
- 端到端自测扩展至 **74 项**全过（新增 14 项数值溢出断言）；
- 实测普通输入：混批与单算 `max_abs_diff=0`，与修复前定义结果 `≤2.8e-16`；
- 实测大数混批：5 段全 `done`、32 维、全有限、与单算一致、日志无 NaN/500；
- 实测正负抵消：得到全 0 向量、与单算一致；
- 后端/调度端闸门用**故障注入单测**证明会拒绝 NaN/Inf/错维/非数值向量。

---


## 一、已实现（代码均在仓库内）

### 1. 调度 API（`api/`，FastAPI，端口 8000）

- `POST /api/batches`：请求体 `segments` 1..12 段（Pydantic `max_length=12`，
  超限/空批/段内维度不齐/同批 D 不一致/NaN 均 `422`）；返回 `202` 与批号
  `B-<12hex>`、段数、原序标识 `order`。Swagger `/docs` 与 `/openapi.json`
  自动展示 `maxItems: 12` 和可 Try-it 示例。
- `GET /api/batches/{batch_id}`：按提交原序返回每段
  `index/id/status/frame_count/vector_dim/vector/group_id/succeeded_group_id/
  attempts/error`，以及整批 `status`（queued/processing/completed/
  partial_failed/failed）、成功/失败计数、全部分发记录 `dispatches`。
  片段 `done` 的瞬间向量即写入存储，轮询即可取到（已实测增量可见）。
- `GET /api/batches/{batch_id}/segments/{index}`：单段状态+向量。
- `GET /api/batches/{batch_id}/dispatches`：调度端发出的每组
  `group_id/indices/parent_group_id/status/时间戳/总帧数/limit/error`，
  完整保留拆组父子树。
- `GET /api/backend/health`、`GET /api/backend/groups`、
  `GET /api/backend/groups/{group_id}`：代理后端，用于核查**后端实际收到的
  分组与结果**（含全局入队序号、时间线、OOM 明细、向量）。
- `GET /health`：同时探测后端，返回后端配置（上限/延迟/维度）与队列统计；
  后端不可达时返回 `degraded`（不拖垮 API 健康检查语义）。
- 后台调度器 `api/app/scheduler.py`：
  - 每批号一个 asyncio 任务，初始整批（≤12）一个组，组 ID
    `{batch_id}-g01,g02,...`；
  - 轮询后端分组终态（间隔 `SCHEDULER_POLL_INTERVAL`，传输抖动重试）；
  - 收到 `oom`/`error` 且组内 >1 段：按原序 `mid = n//2` 二等分，
    **先按左、右顺序连续提交两个子组**（保证在后端 FIFO 中按序排到队尾），
    再 `asyncio.gather` 并发收敛两个子树；
  - 组内只剩 1 段仍失败 → 该段 `failed`，错误携带后端 OOM 明细；
  - 只有 `succeeded` 组会把对应下标置 `done` 并写向量；拆组只覆盖未成功
    下标，结构上保证成功片段不重算；
  - 整批终态聚合：全成功 `completed`；有成功有失败 `partial_failed`；
    全失败 `failed`；调度侧异常兜底把未终态段置失败，批号不会永久挂起。
- 调度端配置中**没有**帧数上限项（`api/app/config.py` 仅有段数上限 12），
  上限只能从后端 OOM 响应得知，符合“调度端事先不知道上限”。

### 2. NumPy 样例后端（`backend/`，FastAPI + NumPy，端口 8001）

- `POST /groups`：接单（可带调度端 `group_id`/`batch_id`，同 ID 幂等返回
  原记录），入 `asyncio.Queue`；`GET /groups`（可按 `batch_id/status` 过滤、
  `include_vectors`）、`GET /groups/{id}`、`GET /health`、自带 `/docs`。
- **单槽**：唯一 worker 串行处理；每组先等待 `BACKEND_PROCESS_DELAY_SECONDS`
  （可设处理延迟），CPU 计算经 `asyncio.to_thread` 执行，不阻塞轮询。
- OOM 口径：`padded_total = 段数 × 组内最长帧数 T_max`
  （即补齐张量 `(G,T_max,D)` 的帧行数）；`padded_total >
  BACKEND_MAX_PADDED_FRAMES` 时整组置 `oom`，返回
  `code=OUT_OF_MEMORY` 与 `padded_total_frames/limit/group_size/t_max/
  message`，**不计算任何向量**。
- 引擎 `backend/app/engine.py`：float64 → 零填充到 `T_max` + 合法帧 mask →
  masked mean 池化 → 由 `(D,V,seed)` 确定性生成的缩放高斯投影 → `tanh` →
  L2 归一化，输出 `(G, V)` 定长向量；校验二维、非空、有限、同 D。
- 台账记录每个分组实际收到的片段 key/帧数/维度、尺寸核算、
  `queue_seq` 全局入队序、`submitted/started/finished/latency`、
  状态与向量（与 items 同序）/错误；内存保留最近 `BACKEND_MAX_GROUPS_LEDGER`
  条。

### 3. 部署与自测

- `docker-compose.yml`：`backend`（构建 `./backend`，健康检查）+
  `api`（构建 `./api`，`depends_on: backend/service_healthy`，健康检查）+
  可选 `selftest`（`profiles: ["test"]`，挂载 `scripts/`，对
  `http://api:8000` 跑自测）；端口 `8000/8001`；环境变量全部可调。
- 两个 `Dockerfile` 均基于 `python:3.11-slim`，分别安装各自
  `requirements.txt`，CMD 与本地直跑命令一致。
- `scripts/selftest.py`：纯 httpx+标准库黑盒自测，场景尺寸随后端上限自适应；
  `scripts/run_local.sh`：无 Docker 时以本机 Python 拉起同一套服务。
- `tests/test_engine.py`：7 个引擎单测。
- `README.md`：架构、时序、配置表、curl 示例、算法与一致性说明。

---

## 二、已验证（本沙箱内实际执行，附证据）

> 本沙箱**没有 Docker 守护进程/CLI、无 `/var/run/docker.sock`、
> 禁止 user namespace、无 root/sudo**（已逐项检查），因此无法在此真正执行
> `docker compose up`。作为等价验证，使用与 Dockerfile CMD 相同的
> `uvicorn app.main:app` 入口、相同的环境变量契约，在本机 Python 3.11 +
> 已安装的 fastapi 0.165 / uvicorn 0.55 / numpy 2.4.6 / httpx 0.29 /
> pydantic 2.14 上启动双服务并完成全部自测；Compose YAML 已用 PyYAML 解析。
> 本轮修复另**下载了 Docker CLI 27.3.1 与 Compose v2.29.7**，用
> `docker compose -f docker-compose.yml config` 与 `--profile test … config --services`
> 成功解析配置（`backend/api/selftest` 三服务、构建上下文、端口、profile、
> 健康检查均正确），但因无守护进程仍无法 `up`（见第三节第 0 条）。

### V1. 引擎单测 —— 7/7 通过

命令：`PYTHONPATH=backend python3 -m unittest discover -s tests -v`

```
test_deterministic_across_calls ... ok
test_dimension_mismatch_rejected ... ok
test_group_vector_matches_single_inference ... ok
test_nan_rejected ... ok
test_output_shape_dim_and_norm ... ok
test_padded_total_frames_accounting ... ok
test_padding_does_not_drag_short_segment ... ok
Ran 7 tests in 0.041s — OK
[consistency] long segment exact bitwise match: True, maxdiff=0.000e+00
```

### V2. 端到端自测 · 严格配置（上限 1000、延迟 0.5s、轮询 0.05s）

命令：`API_BASE=http://127.0.0.1:8000 python3 scripts/selftest.py`
结果：**`SELFTEST SUMMARY elapsed=13.1s passed=58 failed=0`**（日志
`.local-run/selftest-run2.log`，该目录已 gitignore）。

场景：A=1 个 500 帧长段 + 11 个 20 帧短段（根组补齐 12×500=6000>1000）；
B=3 个 20 帧短段（A 根组运行期间提交）；C=1 个 1100 帧（单段>1000）+
1 个 20 帧短段。关键断言全部 PASS：

- `/docs` 200、OpenAPI `segments.maxItems=12`；13 段/0 段/异维均 422；
  未知批号 404。
- A 经 7 个分组（根 OOM → 两次二等分树）后 `completed`，12 段全部
  done、32 维单位向量；根分发记录 `('oom', 6000, 1000)`；存在拆组父子链。
- B `completed`（3/3）；C `partial_failed`：C0
  `failed: OUT_OF_MEMORY: 补齐后总帧数 1100（1 段 × 最长 1100 帧）超过
  后端上限 1000`，C1 正常出向量。
- 排队时序（时间戳断言）：
  `B.submitted=...190.327 < A.root.finished=...190.814`（B 在 A 处理期间
  已在队）；`B.start=...190.814 >= A.fin=...190.814`；
  `earliest_A_kid_start=...191.817 >= B.finished=...191.317`
  （A 子组不早于 B 完成，子组确实排到队尾）；全局入队序号
  `A0=2 < B=3 < C=4 < A-g02=5`。
- 不重算：A 的 12 个下标在调度记录的成功组中各出现一次、无重复；
  后端台账中 `{B-A:0..11}` 12 个 key 各被成功计算一次、无重复。
- 一致性：12 个 A 段 + C 短段分别提交单段参考批，HTTP/JSON 黑盒比对
  `max_abs_diff = 0.000e+00`（全部 13 项）；A0 两次单段推理结果完全相同
  （确定性 `diff=0`）。

### V3. 端到端自测 · Compose 默认参数（上限 2048、延迟 0.15s、轮询 0.1s）

命令同上（重启本地服务并注入 Compose 同款环境变量）。
结果：**`SELFTEST SUMMARY elapsed=4.3s passed=60 failed=0`**
（`.local-run/selftest-run3-compose-like.log`）。新增的增量观测断言通过：
**A 尚未终态时已观察到 6 个片段 done，且当时即可从批号详情取到向量**
（对应“某段算完即能取到向量”）。严格排队/队尾断言在更快延迟下依然全部
PASS，入队序号 `A0=1 < B=2 < C=3 < A-g02=4`。实测后端时间线：

```
#1 A-g01  oom       12段 total=12288 limit=2048 lat=0.150
#2 B-g01  succeeded  3段 total=120   lat=0.163   ← 另一批在等，先被服务
#3 C-g01  oom        2段 total=4504
#4 A-g02  oom        6段 total=6144               ← A 子组排队尾
#5 A-g03  succeeded  6段 total=240
#6 C-g02  oom        1段 total=2252              ← C 超长单段失败
#7 C-g03  succeeded  1段 total=40
#8 A-g04  oom        3段 total=3072
#9 A-g05  succeeded  3段 total=120
#10 A-g06 succeeded  1段 total=1024              ← A 长片段单组成功
#11 A-g07 succeeded  2段 total=80
```

### V4. 手工 curl 走查

按 README 示例提交 2 段小批 `B-018e21d83828`：`POST /api/batches` →
`GET /api/batches/{id}` 显示 `completed 2/2`、两段均带 32 维向量与
`succeeded_group_id=B-018e21d83828-g01`；`GET /api/backend/groups?batch_id=...`
可见后端实际组 `succeeded items=[(key:0,3帧),(key:1,2帧)] total=6`。
后端 `/docs`、`/openapi.json` 均 HTTP 200；两轮运行的 `api.log`/`backend.log`
中无 traceback/500（预期内的 OOM WARNING 与 httpx 200 日志除外）。

### V5. 静态检查

- `python3 -m compileall api backend scripts tests` 全部通过；
- `docker-compose.yml` 经 PyYAML 解析，服务 `backend/api/selftest`、
  构建上下文 `./backend`、`./api`、端口映射、`test` profile、两个
  healthcheck 均符合预期；
- 修复过一个自测首跑暴露的真实缺陷：后端 `GroupRecord.to_dict` 误引用
  不存在的 `self.settings.vector_dim` 导致 `POST /groups` 与
  `GET /groups` 500；已改为记录字段 `vector_dim` 并在接单时写入，
  修复后 V2/V3 全绿。

### V6. 数值溢出修复 · 引擎单测（29/29 通过）

命令：`python3 -m unittest discover -s tests -v`（测试文件自行处理 sys.path）

```
test_assert_deliverable_rejects_bad_vectors ... ok
test_ordinary_input_matches_legacy_result ... ok
test_large_same_sign_frames_stay_finite ... ok
test_exact_cancellation_returns_zero_vector ... ok
test_partial_cancellation_matches_defined_mean ... ok
test_projection_overflow_saturates_like_tanh_limit ... ok
test_mixed_batch_large_and_cancelling_matches_singles ... ok
test_returned_vectors_are_always_finite ... ok
（另有原 7 项一致性/确定性/核算/校验 + 12 项交付闸门）
Ran 29 tests — OK
```

关键断言：

- 普通输入：修复后结果与修复前参考实现 `max_abs_diff < 1e-12`（实测 ≤2.8e-16）；
  同输入重复调用逐位一致。
- 大数：`[[F,F],[F,-F]]` 等得到有限 32 维向量；`[[F,F,1],[F,-F,1]]` 中
  不抵消的维保留 F，抵消维为 0，归一化有限。
- 精确抵消：`[[F,0],[-F,0]]`、`[[F,F],[-F,-F]]`、`[[F,1],[-F,-1]]` 均得
  **全 0 向量**。
- 部分抵消：`[F,F,-F]` 均值为 `F/3`，与解析计算逐坐标一致（1e-12）。
- 投影溢出：`[F,F,F]` 的投影中间值为 ±inf，输出为 tanh 极限 ±1 的归一化，
  与解析符号一致，无 NaN。
- 混批一致：大数段 + 普通段 + 抵消段组合与各自单算 `max_abs_diff < 1e-12`。
- 随机压力：20 组随机量级（最高到 `F/4`）均返回有限向量。

### V7. 数值溢出修复 · 交付闸门单测（12 项，含故障注入）

- 后端 `queue._process` 用 monkeypatch 注入 NaN/Inf/错维向量 → 均置
  `status=error`、`code=NON_FINITE_VECTOR`、`vectors=None`；合法向量 →
  `succeeded` 且向量与输入一致。
- 调度端 `_settle` 注入 NaN/Inf/错长/非数值/与本批已交付维度不一致 → 均不标
  done、命中 `NON_FINITE_VECTOR`；合法向量 → done 且原样写入。
- 多段组遇到 `NON_FINITE_VECTOR`：不再提交子组（`dispatches` 数量不增加），
  整组片段 failed 且每段 error 含原因。

### V8. 数值溢出修复 · 端到端自测（74/74 通过）

命令：`API_BASE=http://127.0.0.1:8000 python3 scripts/selftest.py`
（Compose 同款参数：上限 2048、延迟 0.15s、轮询 0.1s）

```
SELFTEST SUMMARY  elapsed=5.6s  passed=74  failed=0
```

新增数值场景（批 N：5 段 = 1 个大数段 + 3 个普通短段 + 1 个精确抵消段）：

- `N=completed done=5 failed=0`；批号接口全程 200，无 500；
- 5 段均 `done`、32 维、每坐标 `isfinite` 为真；
- 抵消段向量全 0（`norm=0.000e+00`），不是非零单位向量；
- 5 个单段参考批与混批结果 `max_abs_diff=0.000e+00`（容差 1e-9）；
- 凭批号再次查询，已交付向量原样取回（`vector` 逐项相等）。

原有 60 项（12 段混批拆组全成功、另一批排队/子组队尾时序、单段超限失败、
不重算、13 组单段一致性、确定性、增量可取向量等）仍全部 PASS（本次实测
`passed=74 failed=0`）。

### V9. 手工 /docs 提交走查（修复轮）

用与 Swagger “Try it out” 同样的 JSON body 经 HTTP 提交 3 段：
`huge=[[F,F,0.5],[F,-F,0.25]]`、`normal` 普通帧、`cancel=[[F,0,-F],[-F,0,F]]`：

- `POST /api/batches` → 202，批号 `B-a7b488b8950d`；
- `GET /api/batches/{id}` → `completed`，`succeeded_count=3 failed_count=0`；
  `huge`/`normal` 为 32 维单位向量（`all_finite=true`，norm≈1），
  `cancel` 为 32 维全 0 向量（norm=0）；
- 后端台账 `GET /api/backend/groups?batch_id=…` → 组 `status=succeeded`、
  `padded_total_frames=6`、`vector_dim=32`、`error=null`、`vectors=3`；
- 日志无 `Traceback`、无 `RuntimeWarning`/`overflow encountered`/
  `invalid value`；后端请求 0 个 5xx。

### V9b. 非有限输入的干净 422（验证中发现并修复的次生缺陷）

验证过程中发现：Pydantic 默认接受 JSON 里的 `NaN`/`Infinity`（也接受溢出
字面量 `1e400` 解析成的 inf）；若在错误明细里回显原值，FastAPI 默认 422
处理器在序列化时会抛 `ValueError: Out of range float values are not JSON
compliant`，使本应是 422 的请求变成 500。修复：两个服务的模型显式拒绝非有限
帧值，并注册 JSON 安全的 422 处理器（把非法浮点/异常对象转成字符串）。

实测（`tests/test_input_boundary.py`，子进程内 TestClient）：

```
NaN / Infinity / -Infinity / 1e400 / -1e400
  -> HTTP 422（含“有限浮点数”说明，无 Internal Server Error）
普通输入 -> 202；float64 上限附近的有限大数 -> 202（仍被接受）
```

---

## 三、待补事项 / 已知限制

0. **本轮（数值溢出修复）仍未在本沙箱执行真实 `docker compose up --build`**：
   环境无 Docker CLI/守护进程、无 `/var/run/docker.sock`、无 root/sudo，
   且 `unshare` 被内核策略拒绝（`Operation not permitted`），因此无法启动
   rootless 容器或守护进程。已**下载 Docker CLI 27.3.1 与 Compose v2.29.7**
   并用 `docker compose -f docker-compose.yml config` 成功解析配置（3 个服务、
   构建上下文、端口、profile、健康检查均通过）；运行时行为用与 Dockerfile
   CMD 相同的 `uvicorn app.main:app` 入口、相同环境变量（`MAX_PADDED_FRAMES=2048`
   / 延迟 `0.15s` / 轮询 `0.1s`，与 Compose 默认一致）在本机直跑覆盖。
   **待有 Docker 的环境执行**：
   ```bash
   docker compose up --build
   docker compose --profile test run --rm --build selftest
   ```
   预期自测 `passed=74 failed=0`（若 8000/8001 被占用需改端口映射）。
   另外：`compose config` 显示的严格排队时序断言在容器网络下同样应成立，但
   容器内 CPU 更快/更慢会改变时间戳细节；若在资源受限宿主跑出时序断言失败，
   可设 `SELFTEST_STRICT_ORDER=0` 只跳过“时间戳证明”而不跳过功能断言。
1. **状态均为进程内存**：批号存储与后端台账不持久化，服务重启后进度/台账
   丢失（样例定位）。生产化需接 Redis/DB 与后端台账持久化，并为调度任务
   增加重启恢复。
2. **提交/轮询的网络容错较简化**：轮询对 httpx 传输错误无限重试；提交
   `POST /groups` 遇到 5xx 会让该批号进入兜底失败。生产化应加提交重试、
   幂等键（后端已支持同 `group_id` 幂等）与死信。
3. **拆组策略为固定二等分**（保证原序与终止性）；未做“按帧数启发式切分”
   或跨批号全局调度优先级。当前策略在 `G*Tmax > L` 下必然收敛到单段判定
   （每拆一次组大小减半）；`NON_FINITE_VECTOR` 明确列为不可拆（重复拆组
   只会重复失败），已在单测中验证不会产生子组派发。
4. **向量引擎为可复现的 NumPy 样例**（有效帧均值 + 固定种子投影 + tanh +
   归一化；缩放求值实现数值安全），不是真实语音模型；接入真实声学模型时
   只需替换 `backend/app/engine.py` 的 `embed_segments`，HTTP 契约与调度/拆组
   逻辑不变。接入时仍应保留“维度正确 + 全部坐标有限”的交付闸门。
5. **零向量语义**：正负帧精确抵消 → tanh 前全 0 → 归一化后全 0 向量（模长
   为 0，不是单位向量）。这是按定义的自然结果；若检索侧依赖单位模长，
   需要在应用层对零向量特殊处理（当前自测已明确断言为全 0）。
6. 未引入 pytest（用标准库 `unittest`）；未写 Docker 内镜像的自动化构建
   测试与 CI；README 中 curl 示例的向量为示意，实际以运行为准。
7. 本任务未要求 git 提交，改动目前在工作区未提交（仓库初始只有空的
   `initial: platform archive` 提交）；如需我可以按规范创建提交。

---

## 四、复现实验一键命令

```bash
# 方式 A：Docker（推荐，任务要求的启动方式）
docker compose up --build
docker compose --profile test run --rm --build selftest

# 方式 B：本机直跑（本报告 V2/V3/V6~V9b 的执行方式）
python3 -m pip install --user --break-system-packages -r backend/requirements.txt -r api/requirements.txt
python3 -m unittest discover -s tests -v          # 29 项
BACKEND_MAX_PADDED_FRAMES=2048 BACKEND_PROCESS_DELAY_SECONDS=0.15 \
  SCHEDULER_POLL_INTERVAL=0.1 bash scripts/run_local.sh &
API_BASE=http://127.0.0.1:8000 python3 scripts/selftest.py   # 74 项

# /docs 手工提交（与 Swagger Try it out 同一个 JSON body）：
#   打开 http://localhost:8000/docs -> POST /api/batches -> Try it out
#   填入大数/抵消帧，提交后在 GET /api/batches/{batch_id} 查结果
```

### 修复轮实测记录（2026-12-03 本机，Compose 同款参数上限 2048 / 延迟 0.15s）

- `python3 -m unittest discover -s tests -v` → **Ran 29 tests … OK**（15 项引擎
  + 12 项交付闸门 + 2 项输入边界）。
- `API_BASE=http://127.0.0.1:8000 python3 scripts/selftest.py` →
  **`SELFTEST SUMMARY elapsed=5.6s passed=74 failed=0`**。
- 手工 `/docs` body 实测：批 `B-a7b488b8950d`（`huge`/`normal`/`cancel` 3 段）
  `completed 3/3`；`huge` 与 `normal` 均为 32 维单位向量（norm≈1.0，全有限），
  `cancel` 为 32 维全 0 向量；后端台账该组 `status=succeeded`、
  `padded_total_frames=6`、`vector_dim=32`、`error=null`、`vectors=3`。
- 日志：后端 298 条请求 0 个 5xx；API 77×200 / 24×202 / 1×404（未知批号）
  / 3×422（非法提交，均为自测主动构造）；无 `Traceback`、无
  `RuntimeWarning`/`overflow encountered`/`invalid value`。

