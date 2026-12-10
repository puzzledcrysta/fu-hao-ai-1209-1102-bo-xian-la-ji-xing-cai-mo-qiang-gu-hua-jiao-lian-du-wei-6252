# 数据契约与数值规格说明书

## 1. 业务实体与特征字段

单条拉挤模腔固化采样记录 `CavitySample` 包含以下字段：

| 字段名 | 类型 | 单位 / 取值说明 | 约束与边界处理 |
|---|---|---|---|
| `pull_id` | `str` | 全局唯一采样编号 | 非空字符串；同批重复编号在入口层确定性去重 |
| `cavity_code` | `str` | 模腔编号（如 `CAV-A1`） | 用于按腔道分片与异常放热隔离登记 |
| `pull_speed_mpm` | `float` | 牵引速度（m/min） | 有效区间 `[0.05, 10.0]`；非有限值或哨兵值隔离 |
| `die_temp_c` | `float` | 模腔加热温度（°C） | 支持大基线偏置平移；非有限值或低于 `-50.0` 的哨兵值隔离 |
| `resin_viscosity_cp` | `float` | 树脂槽黏度（cP） | 有效区间 `[10.0, 50000.0]`；哨兵值 `-999/-9999` 隔离 |
| `catalyst_pct` | `float` | 催化剂质量占比（%） | 有效区间 `[0.05, 10.0]` |
| `fiber_volume_frac` | `float` | 玻璃纤维体积分数 | 有效区间 `[0.10, 0.90]` |
| `die_pressure_bar` | `float` | 模腔流体静压（bar） | 有效区间 `[0.0, 250.0]` |
| `measured_crosslink_pct` | `float` | 实测交联固化度（%） | 有效区间 `[0.0, 100.0]`；模型回归预测目标 |
| `sample_mass_g` | `float` | 试样质量权重（g） | 必须 `> 0.0` 且有限；空槽记录权重恒为 `0.0` |
| `pad_slot` | `bool` | 固定形状微批空槽标记 | `True` 时必须对样本数、权重和、损失与梯度贡献精确 `0.0` |
| `recorded_epoch` | `int` | 采样记录时间戳（秒） | 支持按 `cutoff_epoch` 截止过滤，迟于截止时间的样本不入批 |

## 2. 标准化与数值不变式

1. **平移不变统计拟合**：对任一特征通道集合 $\{v_i\}$，以样本最小有效值 $v_{\min}$ 为锚点计算偏移量 $\delta_i = v_i - v_{\min}$，并在精确有理数域计算偏移均值与方差。对全通道叠加任意常数偏置 $C$（如 $C = 10^8$），居中偏差 $\delta_i - \bar{\delta}$ 与标准差保持严格一致，避免大数相减导致的精度损失。
2. **零方差安全回退**：当规则版本中某特征标准差 $\sigma_j \le \varepsilon$（默认 $\varepsilon = 10^{-12}$）时，标准化输出恒定为 `0.0`，严禁出现除零异常、`NaN` 或 `Inf`。
3. **哨兵值隔离**：遇到 `NaN`、`±Inf`、`-999.0`、`-9999.0` 或物理越界记录，将其转入 `QuarantinedSample` 列表并记录原因，不计入有效样本数，也不参与梯度计算。

## 3. 多腔道梯度归约与更新公式

给定当前固化模型参数 $(\mathbf{w}, b)$、L2 岭系数 $\lambda$ 与每个有效样本的质量权重 $m_i > 0$、放热仲裁系数 $\alpha_i \in [0, 1]$，定义样本有效权重 $u_i = m_i \cdot \alpha_i$：

- 预测值：$\hat{y}_i = b + \sum_{j=1}^{6} w_j x_{i,j}$
- 残差：$r_i = \hat{y}_i - y_i$
- 加权均方损失：$L = \frac{\sum_i u_i r_i^2}{\sum_i u_i} + \frac{\lambda}{2} \|\mathbf{w}\|_2^2$
- 权重梯度：$g_{w,j} = \frac{2 \sum_i u_i r_i x_{i,j}}{\sum_i u_i} + \lambda w_j$，偏置梯度：$g_b = \frac{2 \sum_i u_i r_i}{\sum_i u_i}$

所有分子与分母累加项在精确有理数（`fractions.Fraction`）域进行合并。最终归约完成后对全局梯度向量 $(g_w, g_b)$ 按 `max_grad_norm` 执行 L2 裁剪，并按指数衰减学习率 $\eta_t = \eta_0 \cdot \gamma^t$ 更新参数。

## 4. SQLite WAL 持久化表结构

`mold_journal` 在 WAL 模式下维护 4 张表：

1. `die_policy_revisions`：存储固化标准化规则版本（`policy_version`、`feature_means_json`、`feature_stds_json`、`exotherm_ceiling_c`、`pressure_ceiling_bar`、`max_grad_norm`、`base_lr`、`decay_rate`、`l2_lambda`、`is_active`、`lock_version`、`created_epoch`）。
2. `cure_model_snapshots`：存储固化动力学模型版本快照（`snapshot_version`、`policy_version`、`step_index`、`weights_json`、`bias`、`last_loss`、`effective_mass`、`parent_version`、`created_epoch`）。
3. `pull_commit_log`：记录每次批次提交的 `run_token`（唯一键）、`payload_digest`、`policy_version`、`pre_snapshot_version`、`post_snapshot_version`、`active_count`、`quarantined_count`、`retracted` 状态及 `retract_reason`。
4. `quarantined_cavities`：持久化异常放热模腔的隔离或降权裁决（`run_token`、`cavity_code`、`peak_temp_c`、`peak_pressure_bar`、`weight_factor`、`reason`、`recorded_epoch`）。

## 5. 五模式等价性与并发验收指标

- **五模式参数误差上限**：单条、微批（含空槽）、整批、乱序、按腔道分片五种模式下，更新后权重、偏置、梯度与损失最大绝对误差 $\le 10^{-12}$。
- **并发版本翻转保护**：微批执行中途若后台切换活跃规则版本或推进模型快照版本，提交必须抛出并发冲突异常，数据库快照版本与参数保持不变。
- **撤回与回滚隔离**：执行迟到批次撤回后，当前最新有效模型状态回退到提交前快照，后续新批次从回退后的快照继续累积。
