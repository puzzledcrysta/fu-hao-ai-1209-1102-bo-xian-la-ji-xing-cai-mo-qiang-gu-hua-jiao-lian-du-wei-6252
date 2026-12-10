# 架构设计：玻纤拉挤型材模腔固化交联度微批梯度累积引擎

## 1. 系统目标与物理背景

在玻纤拉挤型材生产中，浸渍不饱和聚酯或乙烯基酯树脂的玻璃纤维粗纱连续穿过恒温多腔钢模，树脂在模腔加热区内经历放热交联反应。产线传感器以高频微批形式上报各腔道的牵引速度、模腔温度、树脂黏度、催化剂质量分数、纤维体积分数、模腔压力与在线交联度测值。

本系统解决拉挤固化动力学模型参数在线更新过程中的四类核心工程问题：

1. **切批与乱序等价性**：无论传感采样以单条流、定长带空槽微批、整批合算、网络乱序到达或按模腔分片并行归约进入系统，最终提交的梯度、损失与固化动力学参数保持严格一致。
2. **数值稳健性**：模腔热电偶存在大基线偏置、稳态工况存在零方差通道、传感器断线会上报哨兵值或非有限值，归一化与归约链路必须在零除保护与精确移位统计下保持稳定。
3. **异常放热隔离**：单个模腔发生局部凝胶堵模或放热峰失控时，仲裁器以批次无关、顺序无关的判定逻辑对其进行平滑降权或置零隔离，防止拖偏全局交联度回归权重。
4. **账本版本隔离与可回滚**：所有标准化参数、安全阈值与模型快照持久化在 SQLite WAL 账本中；更新过程绑定规则版本并使用乐观锁提交，支持迟到批次撤回与历史规则回滚，确保不产生跨版本混合脏态。

## 2. 模块依赖拓扑（严格 DAG）

系统由 8 个物理独立的业务子包组成，跨包访问仅通过各子包的 `__init__.py`、`contracts.py` 或 `service.py` 暴露的公共契约进行：

```
cavity_feed          mold_journal
     \                    /   |   \
      +---> resin_norm <-+    |    |
               |              |    |
        exotherm_arbiter <----+    |
               |                   |
           die_fold                |
               |                   |
           cure_step <-------------+
               |
           cure_audit
               |
           die_bench
```

- **底层基础层**：`cavity_feed` 负责拉挤采样的切分、分片、截止时间过滤与空槽掩码；`mold_journal` 负责 SQLite WAL 存储、乐观并发控制、幂等提交与版本回滚。
- **特征与安全层**：`resin_norm` 绑定 `mold_journal` 中指定版本的规则执行平移不变标准化与哨兵隔离；`exotherm_arbiter` 依据同版放热安全阈值对异常模腔执行降权与隔离登记。
- **归约与更新层**：`die_fold` 使用精确有理数累加器对多腔道有效样本梯度进行可交换、可结合归约；`cure_step` 组织多微批累积、梯度范数裁剪、指数学习率衰减并执行版本锚定提交。
- **核验与基准层**：`cure_audit` 执行更新前后参数核对与漂移暂挂管理；`die_bench` 负责五模式等价回放、并发版本翻转故障回放及线性性能与内存剖析。

## 3. 跨模块状态与版本传播机制

一次完整的固化参数更新链路遵循以下状态传播约束：

1. **版本锚定读取**：`cure_step` 在进入首个微批前，从 `mold_journal` 读取固定的 `(policy_version, base_snapshot_version)`，后续所有微批均显式携带该版本对象调用 `resin_norm` 与 `exotherm_arbiter`。
2. **精确有理数合并**：每个非空槽、非隔离样本在固定权重下产生独立的特征梯度与损失项，`die_fold` 将每个浮点数精确映射为二进制有理数进行累加与分片合并，彻底消除浮点结合律误差与顺序依赖。
3. **原子乐观锁提交**：全部微批归约并完成范数裁剪后，`cure_step` 向 `mold_journal` 提交新快照与批次提交日志；若期间活跃规则版本或快照版本号已变化，则立即拒绝提交且不产生部分写入；重复携带相同 `run_token` 与摘要的请求则幂等返回原提交记录。
4. **撤回与回滚隔离**：迟到或误报批次可通过 `retract_pull_commit` 恢复到提交前快照，并保留审计记录；规则版本回滚会原子切换 `die_policy_revisions` 的活跃标记并递增版本号。

## 4. 二期演进接缝（Phase-2 Evolution Seams）

为便于后续对接真实产线分布式采集网关，架构在以下三个边界预留了清晰接缝：

1. **多温区非线性动力学基函数扩展接缝**：当前 `die_fold` 采用 6 维标准化特征的带 L2 岭回归线性动力学模型；后续可在 `resin_norm.contracts.FEATURE_NAMES` 与 `die_fold` 之间插入多项式/Arrhenius 温区交互特征映射器，而无需改动 `mold_journal` 持久化结构或 `cure_step` 调度协议。
2. **分布式跨机归约序列化接缝**：`FoldAccumulator` 当前以内存精确有理数状态支持同进程多腔道分片合并；其状态可无损序列化为 `(numerator, denominator)` 对，二期可直接接入跨工控机 gRPC/HTTP 分片归约树，继续保持逐位一致。
3. **外部时序观测与告警回推接缝**：`cure_audit` 的暂挂队列（Hold Queue）与 `exotherm_arbiter` 的隔离裁决已结构化落盘；二期可在 `cure_audit` 服务层挂载只读事件订阅器，向车间 PLC 或看板推送超温锁模信号，不影响核心事务路径。

## 5. 撤回保批次、同号补交与连续撤回性能（Lineage Replay）

初版 `retract_pull_commit` 直接把 `journal_head` 拨回被撤批次的 `pre_snapshot_version`，当被撤的是早期失准批次时，其后已提交的合格批次会一并从在线指针丢失，同号补交又会撞上 `run_token` 主键与摘要冲突，腔道告警也停留在作废代次。二期在不破坏既有 8 包 DAG 的前提下新增 `lineage_replay` 编排层（依赖 `cure_step` 与 `mold_journal`，不被底层包反向依赖）：

1. **载荷即账本**：`commit_cure_update` 在提交事务内把本次规划切片（含空槽与哨兵样本的精确结构）序列化进 `pull_batch_payloads(run_token, generation)`，使任意历史有效批次都可在进程重启后无损重放；`pull_commit_log` 与 `cure_model_snapshots` 作为不可变审计历史保留。
2. **代次与有效序列**：`lineage_batch_state` 记录每个 `(run_token, generation)` 的原位置与状态（effective/retracted/superseded），`lineage_head.active_sequence_json` 是当前有效逻辑批次的有序序列，`lineage_version` 是唯一版本水位。
3. **先算后换、单事务同版切换**：协调器在进程级 `RLock` 内按有效序列从基线快照流式重放（每批只载入自身载荷，复用 `CureStepScheduler.execute_slices(commit=False)` 的精确有理数链路，衰减步按有效位置重新编号），得到与"干净重跑有效批次"逐位一致的计划；随后 `persist_lineage_rebuild` 在一个 `BEGIN IMMEDIATE` 事务内落新快照、替换 `lineage_canonical_commits`、把旧告警置 `superseded` 并重写当前告警、切换 `journal_head` 与三个同值水位。读路径（`/healthz`、`/revisions`、`/lineage`）因此永远只看到一个完整版本。
4. **兼容快路径**：当撤回的是**原始链尾部、且规范链版本与不可变提交链一致**的批次时，仍走 `retract_pull_commit` 的版本稳定回退（返回既有 `pre_snapshot` 版本号），保证既有审计/故障回放语义与断言不变；任何经历过重建或非尾部/换代次撤回都走完整重建。
5. **并发线性化**：HTTP `ThreadingHTTPServer` 的多线程请求共享同一个 `CureApiApp.lineage` 协调器锁；账本 `lineage_version` CAS 与 SQLite `busy_timeout` 兜底跨入口竞争。撤回与同号补交的任意交错都线性化为某个确定序列，重试按 `(token, generation, digest)` 幂等。
6. **时延与峰值内存基准**：早期撤回的代价是重放其后缀，复杂度为 O(幸存批次数)；实现上不持有全量样本（载荷在 SQLite，逐批 JSON 载入即释放）、CPU 计划只保留每批 6 维结果与裁决摘要、告警/快照批量写入。`die_bench.run_continuous_retraction_benchmark` 对连续撤回做墙钟与 `tracemalloc` 峰值度量并对照基准（默认 20×24、撤 5 批：总时延 < 10 s、单批 < 3 s、峰值 < 32 MiB、parity = 0），防止连续撤回把产线重算拖出 SLA。
