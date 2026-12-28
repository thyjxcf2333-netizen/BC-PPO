# BC-PPO 第二阶段 · 调度基线与小规模精确 Oracle

[第二阶段开发报告](docs/stage2.md) · [MFT 汇总](results/stage2/data/mft.csv) · [非延迟 Oracle](results/stage2/data/oracle.csv) · [原始数据](results/stage2/data) · [复核日志](results/stage2/audit.txt)

本分支从第一阶段独立开发，沿用 V2 冻结场景。30 个合成开发实例上，SPT 的平均 MFT 最低，为 60.955。四个小规模算例的非延迟最优解已经穷举并通过重放核验。完整测试 57 项通过。尚未进行正式实验。

在 Python 3.11 环境中安装 requirements.lock 后，执行 `python -m scripts.verify_stage2` 即可检查归档数据和搜索证明。

---

# BC-PPO V1.0 · 第一阶段

这是一个固定资源绑定、不可抢占、非延迟派工的离散事件仿真环境。当前结果均来自合成订单。验收脚本只从可见快照按就绪时间和任务 ID 选择任务。未实现正式基线、Oracle、反事实预测或 PPO，未进行训练。

[阶段报告](docs/stage1.md) · [实现约定与问题](docs/issues.md) · [开发计划](docs/plan.md) · [原始说明](docs/original-readme.md)

![三笔合成订单在 M1、E1、M2 上的任务时间线](results/stage1/S00/gantt.svg)

## 在干净环境复现

使用 Python 3.11。在仓库根目录的 PowerShell 中运行以下命令。已有 .venv 时可以从测试命令开始。

```powershell
py -3.11 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.lock
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m scripts.acceptance --config configs/S00.yaml --seed 42 --output results/local/S00
.venv/Scripts/python.exe -m scripts.gantt results/local/S00
.venv/Scripts/python.exe -m scripts.acceptance --config configs/S01.yaml --seed 42 --instance results/stage1/S01/instance.json --output results/local/S01
```

Linux 或 macOS 可使用 python3.11 创建虚拟环境并调用 .venv/bin/python。去掉 --instance 可按配置重新生成数据。回放时脚本逐项比对输入实例与种子生成的实例，若不相符则终止。建议使用新的输出目录，脚本会写入同名文件。

## 编程接口

```python
from environment.scheduler_env import SchedulingEnv
from scripts.acceptance import dispatch

env = SchedulingEnv()
obs = env.reset(seed=42, scenario={"name": "S00"})
while True:
    actions = tuple(dispatch(obs))
    obs, reward, terminated, truncated, info = env.step(actions)
    if terminated or truncated:
        break
print(env.get_metrics())
env.export_schedule("schedule.json")
```

- reset 接受配置字典或经校验的 Scenario，返回只读 Observation。get_observation 可重新生成快照。只向策略传入快照，实例文件含完整外生样本，仅用于离线回放。
- get_feasible_actions 按资源返回候选 Action。每个资源必须选满 min(空闲槽数, 候选数)，无主动等待。step 原子提交全部选择，随后推进到下一个决策或终止。
- 默认完整运行。设置 max_decisions 可截断，截断时保留下一决策快照，get_metrics 不汇报完整回合指标。无未来事件且订单未完成将抛出 DeadlockError。
- export_schedule 返回已启动任务列表，可同时写 JSON。运行中任务的 finish 始终为空。get_metrics 返回已完成订单总流动时间、累计奖励、首决策前成本和回合状态，正常结束另报全部环境指标。

## 文件索引

|位置|内容|
|---|---|
|environment/entities.py、generator.py|资源、任务、订单、DAG 校验、实例序列化和随机流|
|environment/events.py、scheduler_env.py|批量事件、派工、进度与日志|
|environment/observation.py、metrics.py|观测白名单、条件剩余寿命和指标|
|configs、tests、scripts|合成配置、自动测试、验收驱动与轨迹图|
|results/stage1/S00、S01|每个场景的 manifest、实例、轨迹、决策明细与回合指标|
|01、02、03 开头的文件和 AGENTS.md|原包开发规范和实验设计|

阶段一只锁定当前运行和测试依赖。后续阶段按需加入学习与统计依赖。
