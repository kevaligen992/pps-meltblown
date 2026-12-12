# PPS 熔喷滤布驻极电荷衰减微批对齐契约规范

## 1. 核心数据模型与单位约定

| 字段名 | 类型 | 物理含义与有效范围 |
| --- | --- | --- |
| `roll_id` | `str` | 熔喷滤布卷筒唯一编号（如 `PPS-R2604-001`） |
| `web_lot` | `str` | PPS 树脂切片批次编号（如 `LOT-PPS-88A`） |
| `die_zone` | `str` | 熔喷模头横幅分区标识（如 `Z01-LEFT`、`Z02-MID`、`Z03-RIGHT`） |
| `width_mm` | `int` | 横幅采样坐标（毫米，非负整数） |
| `sample_seq` | `int` | 卷筒纵向采样序号（非负整数） |
| `event_epoch_s` | `int` | 产线采样时间戳（Unix 秒，用于收卷窗界判定） |
| `corona_kv` | `float` | 电晕驻极电压（kV，正常范围 `10.0..65.0`） |
| `basis_gsm` | `float` | 滤布单位面积克重（g/m²，严格大于 `0.0` 且 `<= 250.0`） |
| `surface_kv` | `float` | 表面静电电位读数（kV，正常范围 `-30.0..30.0`） |
| `decay_pct` | `float` | 驻极电荷衰减百分比（%，正常范围 `0.0..100.0`） |
| `air_bar` | `float` | 高温热风牵伸压差（bar，严格大于 `0.0` 且 `<= 12.0`） |
| `is_edge_trim` | `bool` | 是否为模头边缘修边废料区域（为 `True` 时零贡献） |
| `is_padded` | `bool` | 是否为批长度对齐填充槽位（为 `True` 时零贡献） |
| `sensor_flag` | `str` | 静电计硬件诊断标志（`OK`、`SATURATED`、`ARC_FAULT`、`OFFLINE`） |

## 2. 数值不变量与边界契约

1. **收卷窗界左闭右开语义**：窗口 `[start_epoch_s, end_epoch_s)` 严格包含 `event_epoch_s == start_epoch_s`，严格排除 `event_epoch_s == end_epoch_s`，相邻无重叠收卷窗之间零漏算、零双计。
2. **边缘废料与填充零贡献**：凡 `is_edge_trim=True` 或 `is_padded=True` 的记录，`active_mask=False`、`effective_weight=0.0`，不计入有效样本数、加权均值、方差、极值及微批梯度分母。
3. **静电计哨兵与异常读数隔离**：凡出现 `NaN`/`Inf`、常见哨兵码（`-999.0`、`-9999.0`、`9999.0`、`999.9`）、非正克重/热风压差、超出有效量程的衰减值或非 `OK` 传感器诊断标志，均标记 `sentinel_quarantined=True` 且 `active_mask=False`。
4. **五态数值等价契约**：同一批有效样本集合在以下 5 种处理方式下，聚合均值、方差、最值、样本指纹摘要以及单步更新后的电晕模型权重差值不得超过 `1e-12`：
   - 逐条流式（batch size = 1）
   - 不等长微批（如 `[1, 3, 7, 11, ...]`）
   - 全量合批
   - 确定性乱序到达
   - 按 `die_zone` 多模头分片并混入边缘废料与填充槽位
5. **版本与并发一致契约**：
   - 仅当前 `ACTIVE` 规则版本允许写入新批次提交与更新检查点；已回滚（`ROLLED_BACK`）或已替代（`SUPERSEDED`）版本触发 `VersionMismatchError`。
   - 检查点更新必须携带当前 `revision`，过期修订号触发 `OptimisticLockError`。
   - 批次提交以 `commit_key` 幂等去重；重复提交相同内容返回既有提交，载荷不同触发 `IdempotencyConflictError`。
   - 迟到复检撤回以 `commit_key` 幂等执行，精确扣减账本累计矩状态，禁止重复扣减。

## 3. CLI 与 HTTP 接口规范

### 3.1 CLI 命令

- `python3 -m pps_meltblown.cli demo [--db <path>]`：在内存或指定 SQLite 路径运行全流程产线样本演示，输出 JSON（含活跃版本、归约均值、方差、隔离缺陷数、对账校验结果与摘要指纹）。
- `python3 -m pps_meltblown.cli bench --items 1000 --batch-size 32`：测量两档规模下的吞吐率（items/s）、P95 单批延迟（ms）与 `tracemalloc` 峰值内存（KB），验证线性复杂度特征。
- `python3 -m pps_meltblown.cli fault-replay`：执行五态等价对拍以及版本升级-脏批注入-回滚隔离回放，返回 JSON 校验报告。
- `python3 -m pps_meltblown.cli serve --host 0.0.0.0 --port 8080 [--db <path>]`：启动多线程标准库 HTTP 服务。

### 3.2 HTTP 端点

- `GET /healthz` -> `200 {"status": "ok", "active_version": "...", "checkpoint_revision": ...}`
- `GET /routes` -> `200 {"routes": [...]}`
- `POST /api/rolls/batches` -> 请求体含 `commit_key`、`roll_id`、`web_lot`、`rule_version`、`window`、`samples`；返回 `200`（含归约报告、裁决结果、检查点新修订号与幂等标记）或 `409`（版本/幂等/乐观锁冲突）或 `400`（参数非法）。
- `GET /api/rolls/checkpoints` -> 返回当前活跃版本检查点、权重向量、累计提交与隔离计数。
- `POST /api/rolls/versions/rollback` -> 请求体含 `target_version`、`reason`；执行版本回滚并返回被隔离版本号列表。
- `GET /api/rolls/reconcile` -> 返回账本净汇总、撤回统计、隔离统计与校验一致性结论。
