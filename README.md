# FPF-Net：校园花卉识别（代码、数据与权重）

本仓库公开 FPF-Net 校园花卉识别的代码、数据集、模型检查点与预训练权重，以及 `03_代码数据与权重/results/` 中的技术结果与实验记录。主提交版本中的实验报告、误差分析报告和汇报 PPT 不包含在本仓库中。

## 内容

以下内容位于 `花卉识别_课程作业提交材料_新版/03_代码数据与权重/`：

- `code/`：训练、预测、本地网页、光照诊断和校验代码
- `data/new_flowers_70_15_15/`：玉兰、蓝花楹、紫藤共 892 张校内照片及标注、划分与来源说明
- `models/`、`extensions/resnet34/`、`weights/`：训练检查点与预训练权重
- `runtime/`、`wheels/`、`requirements.txt` 等：运行依赖
- `results/`：指标、日志与校验结果
- `README.md`：环境、校验、预测和复现说明

## 结果摘要

测试集 Accuracy 94.03%，Macro-F1 94.04%，Macro-Recall 94.05%。

## 克隆与 Git LFS

数据集图片、模型检查点与权重由 Git LFS 管理，完整克隆约 2.8 GB。克隆前请先安装 [Git LFS](https://git-lfs.com/)：

```powershell
git lfs install
git clone https://github.com/guanchangxue/fpf-net-flower-recognition-public.git
```

如果克隆后图片或权重显示为 LFS 指针文件，请执行 `git lfs pull`。

## 运行与复现

环境、完整性校验、预测、光照鲁棒性诊断、本地网页和重新训练说明见 `花卉识别_课程作业提交材料_新版/03_代码数据与权重/README.md`。
