# BC-PPO V2.0 开发交付包
UTF-8 中文正文，ASCII 文件名，便于 Windows 解压与 Codex 读取。
- 01_Algorithm_Spec.md：数学模型、预测器、网络、PPO与验收。
- 02_Experiment_Protocol.md：场景、随机性、实验矩阵、统计方法。
- 03_Codex_Startup.md：执行顺序、Git备份与推送、停止门槛。
- AGENTS.md：工程约束，合并至现有仓库规则而非覆盖用户内容。
本包为开发规范，不含已实现的V2代码或训练结果。固定4P3C、验证频率、数据根种子、critic不接收预测特征等是为消除实现歧义而补充的开发约定；可在正式冻结前评审。当前仓库状态须由Codex重新核验。CCG是受控相对改善率，不是独立于MFT的性能维度。
