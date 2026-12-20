# 校内花卉识别 对比实验与消融实验

本包包含校内拍摄的玉兰、蓝花楹和紫藤照片、标签、数据划分、模型代码、预训练权重、训练检查点、特征缓存、日志和结果。它替换原提交材料中的实验与数据集；训练配置沿用原实际执行设置，评价增加宏平均召回率和逐类召回率。

## 数据与实验

| 类别 | 总数 | 训练 | 验证 | 测试 |
|---|---:|---:|---:|---:|
| 玉兰 | 300 | 210 | 45 | 45 |
| 蓝花楹 | 292 | 204 | 44 | 44 |
| 紫藤 | 300 | 210 | 45 | 45 |
| 合计 | 892 | 624 | 134 | 134 |

所有照片均为校内拍摄，标签按三个类别文件夹整理。数据完整保留原字节，未补造到 900 张。按 70%/15%/15% 和种子 20261103 划分；每类训练、验证数四舍五入，测试取剩余数。已确认的 27 组重复或同场景照片涉及 55 张图片，同组不跨划分，共 864 个来源组。测试集为 134 个文件、133 个已识别来源组。

模型对比包含 ResNet18、ResNet-34、DeiT-Tiny、FastViT-T8；消融包含 FastViT baseline、PSCF、FSAG、PSCF+FSAG。ResNet-34 是本次唯一新增基线，独立归档于 `extensions/resnet34/`；其它扩展架构不纳入本提交。种子为 11、22、33。每个骨干先训练冻结特征线性头 150 轮，再热启动末端微调 150 轮；每组消融训练 150 轮。原实验共 30 个阶段、4500 条轮次记录，ResNet-34 增加 6 个阶段、900 条记录，提交合计 36 个阶段、5400 条轮次记录。

AdamW、权重衰减 1e-4、batch 128、余弦调度、标签平滑 0.05、梯度裁剪 1、图像 Resize256/CenterCrop224/ImageNet 归一化、不使用随机增强或 AMP。阶段 A 学习率 5e-4；微调分类头 5e-5、末端 2e-6；PSCF/FSAG 为 5e-4。KL 一致性温度 2、权重 0.25，并乘 T²。所有检查点只按验证集 Macro-F1 选择，严格变好才更新，微调包含第 0 轮。

原对比代码冻结 BN 统计及仿射参数；原消融实际冻结 BN 统计而训练仿射参数，本次保持相同设置。每次消融使用独立的初始末端副本，防止权重串用。主表沿用原最终结果表口径：ResNet18、ResNet-34、DeiT-Tiny 的 warm 结果，加上消融中的 FastViT baseline。FastViT 对比 warm 记录和消融 baseline 的协议差异在报告中单独说明。

## 指标与结果

结果包含 Accuracy、Macro-F1、Macro-Recall，以及逐类 Precision、Recall、F1 和混淆矩阵。召回率按 TP/(TP+FN) 计算；Macro-Recall 为三个类别召回率的算术平均，按种子先算指标再取均值与总体标准差（ddof=0）。三类测试数量为 45/44/45，宏召回率不以 Accuracy 代替。

完整模型测试 Accuracy 94.03%，Macro-F1 94.04%，Macro-Recall 94.05%。相比 baseline，Accuracy 提高约 0.75 个百分点。三种子共 402 次预测事件来自同一批 134 个测试文件，不等于 402 个独立样本。

`results/实验报告.md` 和 CSV/JSON 包含完整数值。`results/four_baseline_metrics.*`、`four_baseline_comparison_table.png` 和 `four_baseline_confusion_matrices.png` 为新增四基线结果。`extensions/resnet34/` 保存 ResNet-34 的 6 个选定检查点、缓存、验证/测试记录、预训练权重和 1210 项核验结果。`results/verification.json` 记录重新加载检查点的验证结果。`packaging_provenance.json` 记录此次来源说明与召回率整理前后的哈希和张量不变证明。本次整理不重新训练、不更改预测和原始训练历史。未记录混淆矩阵的原始逐轮历史不补造召回率。

## 环境

Python 3.11、PyTorch 2.8.0+cu128、torchvision 0.23.0+cu128、NumPy 1.26.4、Pillow 11.1.0；随包 runtime 提供 timm 1.0.30 和 safetensors 0.5.3。实际训练环境见 `environment_effective.json`。`requirements.txt` 与本次实际使用版本对应；`requirements_original.txt` 保存原提交包的依赖声明。运行时使用随包 runtime。

## 校验与预测

在本目录的 PowerShell 中，使用已安装兼容依赖的 Python：

```powershell
$env:PYTHONPATH = (Join-Path $PWD 'code') + ';' + (Join-Path $PWD 'runtime')
python verify_package.py
python -m unittest discover -s code -p 'test_*.py' -v
python code/verify_experiment.py --root .
python code/predict_fastvit_specialized.py --checkpoint models/ablation/pscf_fsag_seed11.pth --image '待预测图片.jpg'
```

预测输出为新三个类别及 Softmax 分数；分数未校准。特征提取器与分类器使用同一设备。图片加载上限提高到 200M 像素，以读取一张有效的 183.7M 像素玉兰原图，模型输入仍是 224×224。

### 光照变化鲁棒性诊断

```powershell
python code/evaluate_illumination_robustness.py --root . --output-dir ../01_实验报告与结果 --batch-size 8
```

该脚本使用 `pscf_fsag_seed11/22/33.pth` 和固定134张测试图，不训练、不重新选模。亮度条件为 ×0.60、×0.80、×1.20、×1.40；Gamma 条件为0.60、0.80、1.25、1.60，定义为 `I_out = I_in ** gamma`；另设clean对照。光度变换位于 ToTensor 后、ImageNet Normalize 前。三种子共输出3618条逐图预测。

脚本会先核对三种子clean的402条预测标签、逐种子Accuracy/Macro-Recall/Macro-F1及混淆矩阵，只有与原归档完全一致才继续导出。正式结果使用原归档的Conda版 Pillow 11.1.0（JPEG 9.0）；JPEG解码库差异可能翻转边界样本，实际版本记录在指标JSON的 `runtime` 中。输出包括指标JSON、汇总CSV、逐图预测CSV；曲线和真实预测对照图位于 `../01_实验报告与结果/`。同源测试图的确定性扰动仅用于诊断，不是独立真实光照数据集。

### 本地实时网页与完整测试集检测

```powershell
powershell -File ./start_local_web.ps1
# 自动打开浏览器：powershell -File ./start_local_web.ps1 -OpenBrowser
# 可选：powershell -File ./start_local_web.ps1 -Port 8001 -Device cpu
```

也可以直接双击桌面 `FPF-Net本地识别.lnk`。快捷方式使用随包 `fpfnet_app.ico` 作为图标，调用 `start_local_web.ps1 -OpenBrowser`：服务已运行时直接打开页面；未运行时自动启动隐藏服务，等待 `/api/health` 就绪后打开浏览器。启动失败会显示错误提示。

启动后访问 `http://127.0.0.1:8000`。网页使用 seed11 固定权重，支持图片上传、预览、摄像头拍照识别、Top-3 Softmax 和耗时显示；摄像头需用户授权，不做视频连续帧推理。服务仅监听本机回环地址，不开放公网或跨域访问，也不需要额外 Web 框架。

“完整测试集检测”按 `image_id` 对固定134张测试图逐批推理，展示进度、汇总指标、混淆矩阵、全部/错误筛选和CSV下载。完成后必须满足 seed11 的134条预测标签及指标与原归档完全一致，否则任务失败且禁止导出。实测结果为126正确、8错误，Accuracy 94.0299%，完整CSV为134行、错误CSV为8行。实时服务与批测通过锁串行使用模型，避免GPU并发。验收记录见 `results/local_web_verification.json`。

启动脚本使用本机 Transunet Python 和原Conda Pillow缓存；迁移环境时请调整脚本顶部的 `$Python` 与 `$CondaPillow`，或在兼容环境中自行设置 `PYTHONPATH` 后运行 `python code/local_web.py --root .`。

## 重新生成结果与训练

```powershell
python code/build_results.py --root .
python code/run_experiments.py
```

`run_experiments.py` 自动跳过已完成训练和评估，支持从上一个完整运行续跑。协议路径相对本目录保存，解压到其他位置后仍可读取。模型/数据/代码改变会触发哈希校验，不应覆盖当前归档。重新开展新的训练请复制本目录，并移走复制件内 `models/comparison` 与 `models/ablation` 后运行；保留原归档用于核对。

原始代码存档位于 `original_source/`，最终适配代码位于 `code/`，差异见 `adaptation.diff`。原代码存档仅用于来源追溯；运行新实验请使用 `code/run_experiments.py` 与上述预测入口。
