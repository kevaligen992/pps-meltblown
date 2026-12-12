> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# PPS 熔喷滤布驻极电荷衰减微批分片聚合与数值对齐系统 (`pps_meltblown`)

面向聚苯硫醚（PPS）熔喷非织造滤布电晕驻极产线的多模头微批数值对齐与状态账本引擎。系统针对多幅宽模头分片采样、表面电位/克重/热风压差跨批缩放、边缘废料掩码、静电计失真值隔离、电晕电压微批梯度累积、击穿缺陷幅片降权与规则版本回滚等核心环节，提供确定性高精度数值归约与 SQLite WAL 持久化对账能力，纯 Python 3.11 标准库实现，零第三方依赖。

## 本机纯 Python 测试与 CLI 探测

无需安装任何第三方依赖，直接使用本机 Python 3.11 即可执行全量单元测试与核心诊断命令：

```bash
# 运行全量单元测试（纯标准库 unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 若本机已安装 pytest，也可直接运行
pytest -q

# 运行端到端产线微批数值对齐演示（输出结构化 JSON 诊断）
PYTHONPATH=src python3 -m pps_meltblown.cli demo

# 运行线性吞吐与内存峰值基准测试
PYTHONPATH=src python3 -m pps_meltblown.cli bench --items 1000 --batch-size 32

# 运行五态等价对拍与规则版本回滚隔离演练
PYTHONPATH=src python3 -m pps_meltblown.cli fault-replay

# 启动本机 HTTP 诊断服务
PYTHONPATH=src python3 -m pps_meltblown.cli serve --host 127.0.0.1 --port 18612
```

## 核心子系统与架构分层

项目位于 `src/pps_meltblown/` 下，由 7 个职责解耦的领域子包按有向无环依赖组织：

- `web_slicer`：熔喷模头多幅宽分片接入、边缘废料与填充槽位掩码标记、收卷时段左闭右开窗界切分与规范坐标排序。
- `electret_align`：基于锁定规则版本的表面电位/克重/热风压差缩放、静电计异常哨兵隔离、零方差防溢出与掩码零贡献约束。
- `die_aggregator`：多模头分片电荷衰减定标定点数归约，确保单条流式、不等长微批、全量合批、乱序到达、多模头分片带填充五种模式数值一致。
- `corona_accum`：电晕驻极电压回归参数微批梯度累积，按有效样本总权重归约并在宏步边界统一执行 L2 裁剪与高温老化学习率调度。
- `charge_arbiter`：电荷衰减批间偏移裁决、击穿缺陷幅片隔离降权、迟到离线滤效复检撤回重算以及规则版本回滚后的旧版脏批阻断。
- `roll_checkpoint`：基于 SQLite WAL 的驻极规则版本表、幂等批次提交账本、乐观锁检查点表、缺陷隔离记录与撤回流水表。
- `filter_audit`：批前后账本对账摘要、五态等价自动对拍器、版本切换回滚隔离验证与线性扩展性能基准器。

详细架构边界与阶段规划见 [docs/DESIGN.md](docs/DESIGN.md)，数据契约与接口约束见 [docs/SPEC.md](docs/SPEC.md)。

## HTTP 诊断接口与产线字段约定

内置基于 `http.server.ThreadingHTTPServer` 的诊断 API，核心字段围绕 PPS 熔喷驻极产线定义（`roll_id`、`web_lot`、`die_zone`、`corona_kv`、`basis_gsm`、`surface_kv`、`decay_pct`、`air_bar`）：

- `GET /healthz`：检查账本连接状态与当前活跃驻极规则版本。
- `GET /routes`：列举已注册的 HTTP 业务端点与方法清单。
- `POST /api/rolls/batches`：提交一组熔喷模头分片采样记录，执行窗界切分、缩放对齐、定标归约、击穿裁决、微批梯度步进与幂等入账。
- `GET /api/rolls/checkpoints`：查询卷筒检查点乐观锁修订号、当前电晕电压参数权重与最新批次提交摘要。
- `POST /api/rolls/versions/rollback`：将驻极校准规则回滚至目标版本，自动标记失效版本并隔离后续过期批次。
- `GET /api/rolls/reconcile`：对比 SQLite WAL 持久化账本（提交净值扣减迟到撤回）与实时重算结果，返回对账校验摘要。

## 容器化启动（可选）

如需在容器环境中启动单服务诊断 API（默认映射宿主机 `18612` 端口），可在项目根目录执行：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18612/healthz
docker compose down --remove-orphans
```
