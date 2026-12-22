"""神经网络模型定义模块 (Neural Network Architectures).

【小白导读——这个文件干什么用？】
在联邦学习里，每个参与方（客户端）本地训练的都是同一个“神经网络大脑”，然后把更新后的权重交给服务器求平均。
这个文件严格 1:1 复现了原论文官方仓库 (`upstream_fl_auditing/fedml/model/cv/resnet.py`) 中使用的核心网络：
  1. `ResNet56Cifar`：专为 CIFAR-10/100（32×32 小图像）设计的 56 层残差网络。
     - ⚠️ 我们在精读官方源码时发现一个极易踩坑的细节：官方 `resnet56` 使用的是 `Bottleneck` 残差块 + `[6, 6, 6]`
       三阶段结构（总深度 = 1个首层卷积 + 3阶段 × 6块 × 3层卷积 + 1个全连接层 = 56 层），
       而不是常见的 `BasicBlock [9, 9, 9]`。这里完全忠实于官方实现！
  2. `SimpleCNN`：轻量级卷积网络（可指定通道宽度 16 / 32 / 64），对应原论文 Figure 6 中
     “模型复杂度（参数量）越高，记忆能力越强，隐私泄露风险越高”的结构消融实验。

【张量形状速览 (Tensor Shape Flow for CIFAR 32×32 RGB 图像)】
输入图像 x: [B, 3, 32, 32]  (B = batch_size，3 = RGB三通道，32×32 = 高×宽)
  ├─ conv1 + bn1 + relu -> [B, 16, 32, 32]
  ├─ layer1 (6个Bottleneck, stride=1) -> [B, 64, 32, 32]   (因为 Bottleneck 扩张倍数 expansion=4, 16×4=64)
  ├─ layer2 (6个Bottleneck, stride=2) -> [B, 128, 16, 16]  (高宽减半为 16×16，通道翻倍为 32×4=128)
  ├─ layer3 (6个Bottleneck, stride=2) -> [B, 256, 8, 8]    (高宽减半为 8×8，通道翻倍为 64×4=256)
  ├─ avgpool (全局平均池化到 1×1)      -> [B, 256, 1, 1] -> flatten -> [B, 256]
  └─ fc (线性分类头)                  -> [B, num_classes]  (CIFAR-10 为 10 维，CIFAR-100 为 100 维)
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """创建 3×3 卷积层（带 padding=1 保证 stride=1 时特征图高宽不变，bias=False 因后面紧跟 BatchNorm）。"""
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=1,
        bias=False,
    )


def _conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """创建 1×1 逐点卷积层（用于通道数升降维与残差捷径对齐）。"""
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=1,
        stride=stride,
        bias=False,
    )


class Bottleneck(nn.Module):
    """ResNet 瓶颈残差块 (Bottleneck Block, expansion=4).

    【直观理解】
    为什么叫“瓶颈”？因为它像一个两头粗、中间细的瓶子：
      1×1 卷积先把通道压窄到 `planes` -> 3×3 卷积在窄通道里省算力地提取空间特征 ->
      1×1 卷积再把通道扩宽到 `planes * 4`，最后加上输入捷径 (skip connection / residual)，
      避免 56 层深网络在反向传播时出现梯度消失。
    """

    expansion: int = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.conv1 = _conv1x1(inplanes, planes)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = _conv3x3(planes, planes, stride=stride)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = _conv1x1(planes, planes * self.expansion)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播：主分支 3 层卷积 + 残差分支捷径相加。"""
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        # 当 stride=2 或通道数变化时，用 1×1 卷积调整捷径张量尺寸使其能与主分支逐元素相加
        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        out = self.relu(out)
        return out


class ResNetCifar(nn.Module):
    """面向 CIFAR-10/100 的 ResNet 骨干网络（完全对齐官方 FedML `resnet56`）。"""

    def __init__(self, layers: list[int], num_classes: int = 10) -> None:
        super().__init__()
        self.inplanes = 16

        # 首层卷积：CIFAR 图像只有 32×32，所以用 3×3 stride=1 保留全部空间分辨率（不用 ImageNet 的 7×7 + MaxPool）
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.inplanes)
        self.relu = nn.ReLU(inplace=True)

        # 三个残差阶段：通道基准分别为 16 -> 32 -> 64（经 Bottleneck 4倍扩展后输出 64 -> 128 -> 256）
        self.layer1 = self._make_layer(planes=16, blocks=layers[0], stride=1)
        self.layer2 = self._make_layer(planes=32, blocks=layers[1], stride=2)
        self.layer3 = self._make_layer(planes=64, blocks=layers[2], stride=2)

        # 全局平均池化 + 线性分类头（注意命名为 self.fc，便于梯度基线精准定位最后一层权重）
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64 * Bottleneck.expansion, num_classes)

        # Kaiming 正态初始化（与官方源码一致，确保深层 ReLU 网络训练初期方差稳定）
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        """堆叠指定数量的 Bottleneck 残差块，首块负责下采样和通道升维。"""
        downsample: nn.Module | None = None
        if stride != 1 or self.inplanes != planes * Bottleneck.expansion:
            downsample = nn.Sequential(
                _conv1x1(self.inplanes, planes * Bottleneck.expansion, stride),
                nn.BatchNorm2d(planes * Bottleneck.expansion),
            )

        stage_blocks: list[nn.Module] = [
            Bottleneck(self.inplanes, planes, stride=stride, downsample=downsample)
        ]
        self.inplanes = planes * Bottleneck.expansion
        for _ in range(1, blocks):
            stage_blocks.append(Bottleneck(self.inplanes, planes))
        return nn.Sequential(*stage_blocks)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """提取最后一层全连接之前的特征向量 h（shape: [B, 256]）。

        暴露此接口有两个大用处：
          1. 计算 Gradient-Norm / Gradient-Cosine / Gradient-Diff 末层逐样本梯度时，
             可直接用解析闭式公式 ∇_W ℓ = (p - e_y) ⊗ h，比逐样本 backward 快上百倍！
          2. 方便小白直观查看特征提取器与分类头的边界。
        """
        x = self.relu(self.bn1(self.conv1(x)))  # [B, 16, 32, 32]
        x = self.layer1(x)  # [B, 64, 32, 32]
        x = self.layer2(x)  # [B, 128, 16, 16]
        x = self.layer3(x)  # [B, 256, 8, 8]
        x = self.avgpool(x)  # [B, 256, 1, 1]
        return torch.flatten(x, 1)  # [B, 256]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """完整前向传播，输出未经过 Softmax 的原始分数 logits（shape: [B, num_classes]）。"""
        feats = self.forward_features(x)
        return self.fc(feats)


class SimpleCNN(nn.Module):
    """参数宽度可调的经典 3 卷积层 CNN（对应原论文 Figure 6 模型复杂度消融：CNN-16 / 32 / 64）。

    通过调节 `base_channels`（如 16、32、64），可以清晰观察“模型容量增大 -> 过拟合记忆加深 ->
    FTA 隐私泄露指标上升”的核心规律。
    """

    def __init__(self, num_classes: int = 10, base_channels: int = 32) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        self.features = nn.Sequential(
            # Block 1: [B, 3, 32, 32] -> [B, c1, 16, 16]
            nn.Conv2d(3, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 2: [B, c1, 16, 16] -> [B, c2, 8, 8]
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 3: [B, c2, 8, 8] -> [B, c3, 4, 4]
            nn.Conv2d(c2, c3, kernel_size=3, padding=1),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Linear(c3, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """输出池化后的特征向量，shape: [B, 4 * base_channels]。"""
        x = self.features(x)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输出分类 logits，shape: [B, num_classes]。"""
        return self.fc(self.forward_features(x))


def build_model(model_name: str, num_classes: int = 10) -> nn.Module:
    """模型工厂函数：按名称实例化指定架构。

    Args:
        model_name: 支持 "resnet56"（官方主力）、"cnn16"、"cnn32"、"cnn64"。
        num_classes: 分类类别数（CIFAR-10 为 10，CIFAR-100 为 100）。

    Returns:
        初始化完成的 PyTorch 模型实例。
    """
    name = model_name.lower().strip()
    if name == "resnet56":
        # 严格对齐官方 upstream_fl_auditing/fedml/model/cv/resnet.py 第 304 行
        return ResNetCifar(layers=[6, 6, 6], num_classes=num_classes)
    if name == "cnn16":
        return SimpleCNN(num_classes=num_classes, base_channels=16)
    if name == "cnn32":
        return SimpleCNN(num_classes=num_classes, base_channels=32)
    if name == "cnn64":
        return SimpleCNN(num_classes=num_classes, base_channels=64)
    raise ValueError(f"不支持的模型名称: {model_name}，可选: resnet56, cnn16, cnn32, cnn64")


def count_parameters(model: nn.Module) -> int:
    """统计模型的可训练参数总数（用于报告与复杂度分析）。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
