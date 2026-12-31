# 复杂场景核验复现说明

Stella 上使用项目既有的 Python 3.11.15 虚拟环境及 NumPy、PyYAML、pytest。进入仓库根目录，使用新输出路径运行。主运行用 9 个进程，重放用 8 个进程。

```bash
python -m pytest -q --tb=short
python -m admission.complex_scene --out ../complex-raw --workers 8
python -m admission.complex_probe --input ../complex-raw --out ../complex-analysis
python -m admission.complex_audit --input ../complex-raw --analysis ../complex-analysis --out ../complex-audit
diff -qr results/admission/complex/raw ../complex-raw
diff -qr results/admission/complex/analysis2 ../complex-analysis
diff -qr results/admission/complex/audit ../complex-audit
```

数据均在 results/admission/complex。原始拟合数据及三个验收条件按独立文件保存，控制实验与主验收共享外生条件。源文件、版本或压缩器的变化可能改变哈希，逐行比较时应先确认环境。原始运行后加入混合审计脚本，重放的清单比首轮多该文件。analysis2 为重放清单及已核验一致的策略结果。

- raw/*.jsonl.xz 每行包含参数格、四个偏向与容量方向组合的物理实例及 SHA-256、全部动作序列终点、各前缀局部统计及完整的动作价值表。窗口前 E 标记个数等于世界编号整除 4，物理实例索引为编号对 4 取余。动作 1 接纳，0 拒绝。最优动作价值使用分数。相同标记次数对应相同后验，采用充分统计量合并历史。两个容量方向按等权列举。沿用 32 对接口，重复路径仅作权重，风险上界不作筛选或置信推断。
- analysis2/summary.csv 给出验收条件及绑定分组均值，cells.csv 为逐格结果。rate 类字段是 0 到 1 之间的比例，gap 与 history 乘 100 后为百分点。严格次优率 error 分母含全部决策，以单格传统最佳计。固定方法的 errors 和 strict 列为每轮的期望错误次数与非平局次数。汇总计算捕获比例用均值之差的比，分母为零时留空。
- analysis2/probes.json 为两个监督探针。动作标签来自精确动态规划，非 PPO。每个前缀的样本权重等于世界概率乘动作价值差绝对值除以二的前缀长度次方。只有匹配标记次数是额外历史输入。模型拟合不接触验收结果。每个叶子至少覆盖 3 个拟合格。actions.jsonl.xz 每行一个高压验收格，各项为格号、方法、世界、动作前缀、动作、概率、拒绝价值、接纳价值、损失。
- audit/roots.csv 为首单的四种历史条件。audit/loss.csv 按位置拆分传统方法损失。audit/mixture.csv 对应追加审计。两类压力各占一半时，混合求解器在前两单不能区分工况，第三单到达才看见不同的时限。审计没有重新拟合监督树或改动主场景。每格的已知概率模型仍是求解器的假设，不能当作现场已知事实。
- baseline.txt、tests.log、run.log、probe.log、audit.log、replay.log 记录原有测试、完整测试、主运行、监督验证、追加混合分析及复现。suite.sha 和 analysis2/sha256.json 记录一致性摘要。已用传输包 SHA-256 和文件摘要比对 Stella 与本地文件。

预先约定见 docs/admission/complex-plan.md。代码起点 f700f25，研究计划 90d0774，实现 7a8aefe。开发前在仓库外创建并验证 BC-PPO-complex-archive/before.bundle，SHA-256 为 857faeac79fb676a4c1c4e25601bfeeb01bf2b4dc6b14b306c669b7a1aed4bdd。未将 SSH 配置或个人文件纳入交付物。
