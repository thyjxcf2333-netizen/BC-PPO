# BC-PPO · 六场景竞争诊断

[场景对比与验收报告](docs/v2/scene-diagnostics.md) · [统计汇总](results/scenes/summary.csv) · [原始数据](results/scenes) · [配置](configs/v2/scenes.yaml)

已完成 360 个合成开发回合。S5 的总竞争占比达到要求，但 FIFO 和 GreedyQO 的双域同时竞争均为 0%，未达到 5% 的目标。当前分支只开展场景诊断，未启动训练。

---

# BC-PPO V2.0 · 开发实验

本分支实现了固定资源绑定的事件级 PPO、三种预测特征消融和五个规则基线。当前结果来自合成订单和单个训练种子 42。正式训练与正式测试仍待批准。

[开发结果与复现步骤](docs/v2/dev-evaluation.md) · [逐实例结果](results/v2/paired) · [算法说明](docs/v2/01_Algorithm_Spec.md) · [实验方案](docs/v2/02_Experiment_Protocol.md) · [回归与冒烟测试](docs/v2/smoke.md)

![三组模型在 90 个固定合成实例上的验证曲线](results/v2/validation.svg)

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
