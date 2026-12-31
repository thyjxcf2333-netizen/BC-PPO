# 准入空间实验复现与原始数据索引

运行使用 Stella 的 Python 3.11.15、NumPy 2.2.6、PyYAML 6.0.2 及 pytest。使用已安装项目依赖的 Python，在本仓库根目录执行。只创建新的输出目录，保留旧结果。无需任何训练或网络服务。

```bash
python -m pytest -q --tb=short
python -m admission.gap_archive --workers 8 --out ../arc-new
python -m admission.gap_tree --workers 8 --out ../grid-new
python -m admission.gap_summary --archive ../arc-new --grid ../grid-new --out ../sums-new
python -m scripts.check_gap_draws ../draws-new.csv
diff -qr results/admission/gap/arc ../arc-new
diff -qr results/admission/gap/grid ../grid-new
diff -qr results/admission/gap/sums ../sums-new
cmp results/admission/gap/draws.csv ../draws-new.csv
```

结果根目录为 `results/admission/gap`。统计汇总使用原始 Stage C 的 inputs.jsonl.xz、manifest.json 和 blocks.csv。指标为原请求有效按时交付率。开发主配置在 configs/admission/gap.yaml，沿用 stage_c.yaml 与 e1.yaml 设备参数及风险界。实验不修改原预测模型，场景树独立使用指定的两次供给冲击分布。只有场景树采用显式有限分布，禁止用真实后续到达做控制器输入。

- arc/archive.csv 对应 60 份固定原始轨迹、9 种门槛与 3 个传统方法。upper 为每个已知未来实例可取得的交付数量。arc/archive.jsonl.xz 保存强制枚举每个动作前缀的统计与终点。前缀用 0 拒绝、1 接纳，空串为初始状态。每条 6 次决策枚举 64 种完整序列。只在分析时使用 harm 和 gain。
- grid/tree.csv 对应 72 格、2 个信号情形、9 种门槛和 4 个结果（含在线最优），共 5184 行。每个准确度下三种传统方法和最优均按同一隐含状态概率加权。末端同分时最优策略取拒绝。通用阈值、EFT 和贪心各自固定，不使用附加前瞻。
- grid/tree.jsonl.xz 每行一个参数格。base 保存实例、哈希与所有前缀和终点。世界编号 i 对应 base[i % len(base)]，信号为 i // len(base)。nodes 行格式为信号准确度、门槛、世界编号、动作前缀、拒绝期望、接纳期望、最优期望。不可接纳时为字符串 None。事件仅记录 C、damage、damage_post。供给预测使用按格与决策序号预生成的固定样本，抽样不依赖真实分支。
- sums/actions.csv 汇总主方案 0.8 情形下所有实际可达的传统动作，含并列与强制拒绝。q0、q1 是最优续行的整轮价值，不等同于风险日志里的失败概率。loss 是单次动作价值损失，prob 是该信息集的访问概率。每格每种方法求和 weighted_loss 等于整轮差距。首步 urgent 为空，表示未知。动作前缀按文本读取。
- sums/comparisons.csv 是逐格参照，传统方法并列时按 threshold、eft、greedy 的顺序取代表。grid_summary.csv 中 rate、online、blind、history、loss 为百分数或百分点，mistakes 按每轮计，missed 仅指错误拒绝。archive_summary.csv 为原数据和区组重采样汇总。source.json 记录主实验文件摘要。
- draws.csv 为附加敏感性分析，104–106 三个独立预测子流。首步拒绝优势为拒绝价值减去接纳价值，正数代表应拒绝。只改变抽样，不重新筛选参数。
- base.txt 记录首次 Python 软链接没有找到 pytest。切换到完整虚拟环境的解释器后原测试见 baseline.txt。tests1.txt 是初版测试样例不区分方法的失败，tests2.txt 和 finaltests.txt 是修正及最终回归。replay.log 的 MATCH 表示 arc、grid 两个目录分别逐字节一致。归档和网格各完成 3780、4712 次按状态缓存的局部核验。计时不包括在线树求解，不作为真实控制器耗时证明。

开发前备份位于仓库外的 BC-PPO-gap-archive/before.bundle，SHA-256 为 4ed58bf5a31bada86f1065188e66b9c583c4eab87d65e7c4e2eb1c0c3e004e45。已运行 git bundle verify 核对 26 项引用及完整历史。未公开上传个人资料或备份。
