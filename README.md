> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# pultrusion_cure_grad — 玻纤拉挤型材模腔固化交联度微批梯度累积引擎

本工程实现玻纤拉挤（Fiberglass Pultrusion）多腔道加热模具树脂固化交联度（Crosslinking Degree）的动力学回归与微批梯度累积后端服务。核心面向工业拉挤产线的多腔道采样流，在单条流式、定长带空槽微批、整批合算、乱序到达与按腔道分片五种切分模式下，保持参数更新、损失值与有效质量统计的严格数值一致，并通过 SQLite WAL 账本提供版本锚定、乐观锁提交、迟到批次撤回与异常放热腔道隔离能力。

## 快速开始（本机纯 Python，零第三方依赖）

环境要求：Python 3.11+（仅使用标准库，无需安装任何第三方依赖包）。

1. 一键运行全量单元测试（`unittest` 与 `pytest` 均支持）：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

```bash
PYTHONPATH=src pytest -q
```

2. 运行 CLI 端到端演示、吞吐基准与并发故障回放：

```bash
PYTHONPATH=src python3 -m pultrusion_cure_grad.cli demo
PYTHONPATH=src python3 -m pultrusion_cure_grad.cli bench --items 600 --batches 30
PYTHONPATH=src python3 -m pultrusion_cure_grad.cli fault-replay
PYTHONPATH=src python3 -m pultrusion_cure_grad.cli retract-bench --batches 20 --samples 24 --retractions 5
```

`retract-bench` 演练"连续撤回最早批次"场景：校验撤回后线上权重与剩余有效批次全新重跑逐位一致（误差 0.0），并守住总时延、单次撤回时延与 `tracemalloc` 峰值内存基准。

3. 启动本地标准库 HTTP API 服务（默认端口 `18481`）：

```bash
PYTHONPATH=src python3 -m pultrusion_cure_grad.cli serve --host 127.0.0.1 --port 18481
```

## 架构与模块划分

工程源码位于 `src/pultrusion_cure_grad/`，按单向有向无环图组织为 8 个独立业务子包与 2 个传输入口（`cli.py`、`http_api.py`）：

- `cavity_feed`：拉挤模腔采样微批切分、按腔道分片、空槽填充掩码与截止时间过滤。
- `mold_journal`：SQLite WAL 持久化账本（规则版本表、固化模型快照表、批次提交日志、隔离腔道表）、乐观并发控制、幂等提交、迟到批次撤回与规则版本回滚。
- `resin_norm`：绑定规则版本的树脂黏度/催化剂比例/模腔温度平移不变标准化、哨兵缺失值与非有限值隔离、零方差特征安全回退。
- `exotherm_arbiter`：模腔放热峰异常判定、热失控腔道降权或隔离与安全阈值闸门。
- `die_fold`：基于精确有理数归约与规范样本序的多腔道确定性梯度归约器，保障五模式严格数值一致。
- `cure_step`：微批梯度累积调度器、全局梯度范数裁剪、指数学习率衰减更新与版本锚定提交。
- `cure_audit`：更新前后数值对齐核验报告、多模式偏差指标汇总与漂移批次暂挂队列；撤回入口经血缘协调器执行保批次重算并同步暂挂状态。
- `lineage_replay`：血缘版本协调器——早期失准批次撤回后按有效序列流式重放后续合格批次、原批次号复测值的同号代次补交与幂等重试、快照/告警/对账同版原子切换、并发撤回与补交线性化。
- `die_bench`：五模式等价性回放校验器、版本并发翻转脏态故障回放与线性时间/有界内存基准测试，另含连续撤回时延/峰值内存基准。

详细的数据契约与约束见 [docs/SPEC.md](docs/SPEC.md)，架构演进与状态流转见 [docs/DESIGN.md](docs/DESIGN.md)。

## HTTP API 端点概览

服务基于标准库 `http.server.ThreadingHTTPServer` 暴露以下 JSON 端点：

| 方法与路径 | 功能说明 |
|---|---|
| `GET /healthz` | 服务存活与 SQLite WAL 连接探活 |
| `GET /routes` | 列出当前服务注册的全部路由与方法 |
| `POST /api/cure/runs` | 提交拉挤模腔微批并执行版本锚定梯度累积更新 |
| `GET /api/cure/revisions` | 查询规则版本列表、当前活跃规则与最新固化模型快照 |
| `POST /api/cure/retract` | 按 `run_token` 撤回迟到批次（保留并重放后续合格批次）或将活跃规则回滚至指定版本 |
| `GET /api/cure/audit` | 获取近期核验报告、对齐指标与暂挂漂移队列 |
| `GET /api/cure/lineage` | 获取同版血缘视图：`lineage_version` 水位、在线快照头、当前腔道告警、规范链与对账版本 |

同号补交：撤回后以**相同 `run_token`** 向 `POST /api/cure/runs` 提交复测样本即生成新代次并在原位置重建有效链；相同载荷的重试幂等返回，不重复入账。撤回/补交响应与 `/api/cure/lineage` 中的 `lineage_version`、`alarm_version`、`reconcile_version` 三者同值。

## 容器化部署（可选）

若需要在隔离容器中运行 HTTP 服务，可使用项目内置的精简单容器配置（无外部中间件容器依赖）：

```bash
docker compose up -d --build
```

容器默认将本机端口 `18481` 映射到服务监听端口，并在启动后通过 `GET /healthz` 完成健康检查。
