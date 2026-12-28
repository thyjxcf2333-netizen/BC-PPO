# G1 / G2 开发验收

V1 回归用 python -m pytest -q、python -m scripts.acceptance --config configs/S00.yaml --seed 42 --output <archive>/S00。结果 25 通过，S00 流动时间均值 17、总奖励 −51。G1 新增三类拓扑、隐藏信息隔离、等候、同刻承诺等测试后 36 通过。G2 为 44 通过、0 失败。详见 results/v2。

## 运行

使用 Python 3.11 和 requirements-v2.lock。PyTorch CPU 包可从 https://download.pytorch.org/whl/cpu 安装。以下命令从项目根目录运行，示例输出目录须为新目录。Windows 默认 pytest 临时目录无权限时，可加 --basetemp 并指定全新目录。

```powershell
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-v2.lock
python -m pytest -q --tb=short
foreach ($mode in 'Independent','Lookahead','BC') {
  python train.py --mode $mode --output ../smoke --smoke
}
python evaluate.py --runs ../smoke --out ../smoke-eval --smoke
python -m scripts.dev_v2 --out ../dev --jobs 3
```

三组模型各 345346 个参数，学习率、预算和网络一致。冒烟各 2048 事件，每拓扑 1 个验证实例、1 个诊断实例，仅用于管线检查。G3 从头训练，各 1000000 事件，按每越过 50000 事件后的第一个 rollout 及结束时验证，最低验证 MFT 的最早检查点进入开发诊断。正式测试入口关闭。开发训练恢复用原始命令加 --resume，程序校验配置和源码哈希，使用 latest.pt 恢复优化器、冻结统计量、动作流、批次流和仿真状态。只可加载本机可信检查点。

## 特征与数值

coupling/features.py 中 BASE、RESOURCE、GLOBAL、SLOT、PRED 顺序为输入列顺序。运行剩余采用和及最大值。按事件初始快照计算基础编码。槽位输入记录当前资源的槽序、剩余空槽、同刻已承诺工作量。所有组更新相同合法性掩码，预测器额外保留所有资源上同刻已承诺任务。仅竞争槽使用 actor。缓存只在本槽生效。预测采用按值重建的不可变任务和资源对象，叶子为标量或不可变元组。

用训练流前 6 个回合在 FIFO 轨迹校准各组共享均值与标准差，验证、诊断和训练期间均固定。valid 保持二值，预测在归一化之后再按组屏蔽。critic 使用基础通道，三个池分别为就绪生产、就绪计算、全部资源。只编码真实节点，空池输出零。无随机选择事件保留 critic 损失。误差、梯度范数和计时为工程诊断。bootstrap 使用诊断根 9401 独立的重采样生成器。

## 复现边界

验证与诊断用各自命名流，同一拓扑和层内序号的实例在各算法间哈希必须一致。每个 episode 以独立编号重新生成。原始训练日志、逐实例数据及权重保存在仓库外。提交的冒烟清单中 commit 指运行时基线，code 为实际 Python 源文件哈希。早期试跑比较了补齐矩阵和仅编码有效节点两种实现，保留后者。未改变预测范围或冻结超参数。
