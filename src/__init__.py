"""USENIX Security 2024《Efficient Privacy Auditing in Federated Learning》本地纯 PyTorch 复现核心包。

模块导览 (Module Map):
  - config.py          : 全局实验配置与随机种子固定（保证所有结果可 100% 复现）
  - models.py          : 与官方 FedML 1:1 对齐的 CIFAR ResNet-56 (Bottleneck) 与多宽度 CNN
  - data_partition.py  : 成员/非成员/校准池三划分 + IID / Non-IID (Dirichlet) 客户端切分
  - metrics_signals.py : 单轮前向信号（Loss / Confidence / Rescaled Logit / Modified Entropy）与高开销基线信号
  - privacy_auditor.py : 核心审计引擎 FTA（斜率轨迹攻击）、多项式消融与进阶攻击 KTA（知识蒸馏参考模型）
  - evaluation.py      : 群体校准攻击 (Population Attack)、ROC/AUC 与低误报率下的真阳率 (TPR@Low FPR)
  - fl_trainer.py      : 零黑箱 FedAvg 与差分隐私 DP-FedAvg 联邦学习训练器 + 轨迹采集器
  - audit_ledger.py    : 课程延伸模块——基于默克尔树与哈希链的可验证联邦隐私审计存证原型
"""
