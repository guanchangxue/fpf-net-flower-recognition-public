# ResNet-34 基线增补归档

本次提交的基线拓展结果只增加 ResNet-34。它来自已完成的五模型拓展实验，本目录是该实验的 ResNet-34 子集导出，没有重新训练，也未改动权重、特征缓存、训练历史、预测或指标。原五模型实验独立保留；不将此次导出描述为只训练过一个模型。

## 数据与训练设置

- 数据均为校内实拍：玉兰 300 张、蓝花楹 292 张、紫藤 300 张，共 892 张。
- 复用提交包 `../../data/new_flowers_70_15_15`，不重复保存照片。训练/验证/测试为 624/134/134 张；测试集逐类为 45/44/45 张。固定划分与原实验完全一致。
- 种子 11、22、33；每种子先冻结骨干训练线性头 150 轮，再初始化自该头微调 layer4 150 轮。6 个所选权重，对应 900 条轮次记录；不是从头训练 ResNet-34。
- ImageNet 预训练；固定前缀至 layer3，特征维度 512；微调阶段 BN 统计量及 affine 参数冻结。
- AdamW，batch 128，weight decay 1e-4，label smoothing 0.05，梯度裁剪 1；冷阶段 LR 5e-4，暖阶段头/末层 LR 5e-5/2e-6；150 轮余弦调度。
- 暖阶段使用固定冷阶段教师，KL 温度 2、权重 0.25，并乘温度平方。Resize256、CenterCrop224、ImageNet 标准化；无随机增强、无 AMP。
- 验证集 Macro-F1 最早最优轮次选权重，暖阶段包括 epoch0。该项目测试集曾在先前实验中使用，不能声称完全盲测。

## 结果

ResNet-34 暖启动结果（3 个种子的均值 ± 总体标准差）：Accuracy 89.80 ± 0.70%、Macro-Recall 89.79 ± 0.70%、Macro-F1 89.83 ± 0.70%。暖阶段最佳轮次为 57、93、59。

暖阶段累加混淆矩阵：`[[118,11,6],[0,117,15],[4,5,126]]`。类别顺序：玉兰、蓝花楹、紫藤。402 是同一批 134 张照片在 3 个种子下的预测次数，不是 402 张独立照片。数值机器表位于 `results/`，逐图预测及概率位于 `models/comparison/evaluation.json`。

## 来源与可复核性

- `models/comparison/source_snapshot/`：与原训练时一致的源代码快照，保留其原始哈希；其中定义其他模型仅为来源证据。
- `provenance/original_protocol.json`、`original_selection_lock.json`：未改动的原五模型训练协议与验证选择锁。
- 活动 `models/comparison/protocol.json` 与 `selection_lock.json`：为当前子集的路径表示和导出完整性锁，明确标注导出发生在测试后，不能当作原训练时的预注册或选择锁。
- `provenance/subset_manifest.json`：原件/子集对应关系及 SHA-256；`source_verification_evidence.json` 记录原实验校验报告哈希与 ResNet-34 原图抽查证据。
- `code/`：训练完成后整理的 ResNet-34 专用复现实验、预测和独立核验接口。它不是产生归档权重的历史源代码。
- `results/verification.json`：独立加载六个权重，重算缓存验证集和测试集，核对 900 轮历史、最早最优轮次、指标、逐图概率、BN 冻结、照片/缓存/权重/来源哈希。
- `results/subset_export_verification.json`：直接比较原实验与本子集，验证记录及复制件未变。
- `SHA256SUMS.txt`：本目录文件完整性清单，不含清单自身与临时 Python 缓存。

## 运行

要求 Python 环境包含归档 requirements.txt 中的 PyTorch、torchvision、NumPy、Pillow、safetensors；timm 1.0.30 可直接使用提交包 `../../runtime`，运行入口自动加入该目录。需 CUDA 兼容环境复现原 GPU 数值；CPU 允许小幅数值误差。

在本目录执行：

```powershell
python run_resnet34.py verify
python verify_integrity.py
python run_resnet34.py predict "照片路径.jpg" --seed 11 --variant warm
```

独立复现训练必须选择不存在的新输出目录（不覆盖当前归档）：

```powershell
python run_resnet34.py screen --output models/reproduction_resnet34
python run_resnet34.py evaluate --output models/reproduction_resnet34
```

需要在其他位置核验时可覆盖依赖与数据路径：

```powershell
python run_resnet34.py verify --runtime "timm运行库目录" --data "new_flowers_70_15_15目录"
```

提交报告与新对比图在主提交材料相应目录中；本增补目录仅保存 ResNet-34 的实验依据。
