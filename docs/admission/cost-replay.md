# 反事实机会成本独立核验 · 复现

以仓库根目录为工作目录，使用项目环境执行下列命令。Stella 的 Python 为 3.11.15。全套命令不训练强化学习模型。目录必须是新路径。

```bash
python -m pytest -q --tb=short
python -m admission.cost_labels --workers 8 --out ../cost-raw
python -m admission.cost_analysis --input ../cost-raw --out ../cost-fit
python -m scripts.audit_cost --raw ../cost-raw --scores ../cost-fit --out ../cost-audit
diff -qr results/admission/cost/raw ../cost-raw
diff -qr results/admission/cost/final ../cost-fit
diff -qr results/admission/cost/audit ../cost-audit
```

## 数据与参考策略

基线 cc5e77d。事前方案见 cost-plan.md。复用上一轮拟合实例 results/admission/complex/raw/fit-main.jsonl.xz。新评估保持同一生成规律，采用 [42,108,1,格号] 重抽所有连续参数、顺序和拓扑起点。主集与宽松集成对，不能把两组当作独立重复。每轮两个长请求后跟三个短请求。窗口前三条设备标记与批次偏向的条件匹配概率为 0.8，观察计数。四类绑定各 12 格。主分析的固定贪心续行在局部净交付增量为正时接纳。精确在线最优续行平局拒绝，只用于审计与参考，不参与模型输入或拟合目标。所有统计门槛关闭。

## 结果索引

所有下列文件均相对 results/admission/cost。

- raw/*.jsonl.xz 为 XZ 压缩的逐格 JSON 行。fit、main、loose 分别是拟合、高压验收及宽松对照。每格 base 为 4 个物理世界，outcomes 为每个物理世界各 32 条强制决策序列对应的 5 个逐请求交付指示量。probabilities 保存包含历史计数的 16 个世界的概率。世界编号除以 4 的商是历史计数，余数索引物理世界。动作 1 为接纳，0 为拒绝。values 保存原在线最优参考值。
- labels 的键为首个世界编号及决策前缀，值按顺序是信息集成员、概率质量、局部净增、贪心续行下的长期净增与修正及机会成本、最优续行下的长期净增与修正及机会成本。数字以精确分数字符串存储。每格按完整可见前缀合并，不能把事后已知世界当作策略可见输入。标签的净增单位为请求数，除以 5 才是完成率差。
- final/models.json 保存全部拟合格号、各步拟合集机会成本均值及估计器。均值用于检验机会成本的预测能力。输入为原有监督探针的 12 项可见特征。除特征消融外均含局部净增、候选失败率、已有损害与历史匹配次数。depth=5，每叶至少 3 个格，按样本质量及平方误差拟合。主模型训练目标只用贪心续行的标签。无超参数筛选。
- final/scores.csv 为逐格、逐模型结果，paths 为 16 个外生世界上完整闭环动作序列，按文本读取。final/summary.csv 的 n=low 仅指前三档等权均值。pp 是当前方法减同输入直接法的百分点差，lo、hi 是其百分位区间。mae_reduction 是直接法 MAE 减当前 MAE。accuracy 衡量固定贪心续行下非平局标签的动作判断，不能当成在线最优动作准确率。final/predictions.jsonl.xz 保存满量验收逐状态预测，读取顺序同 raw 内的格序及 labels 插入顺序。
- final/labels.csv 的 step=0 表示决策步等权汇总，其他为对应步骤。final/reference.csv 是三种传统策略及两个精确参照。audit/steps.csv 的 sign_reversal 是改变后续规则时，两动作的价值差严格异号的概率。action_diff 为分解与同输入直接法的加权决策分歧比例。paths_diff 为闭环动作不同的格数。audit/first.csv 为首单全部条件，matching 表示历史上三条记录中与首单设备匹配的次数。
- 首次比对发现清单因文件路径排序导致键顺序变化。采用文件名排序后，重新生成并复核，verify.log 结尾 VERIFIED 表示原始数据、最终摘要及模型文件、附加审计全部一致。保留初次 replay.log 和最终 tests2.log。根目录外的开发前备份为 BC-PPO-cost-archive/before.bundle，SHA-256 为 b56bc89e7ea9a6374bc5ed3aa97425d19e43ae0928093c5215eddf8d7c8b506f。
