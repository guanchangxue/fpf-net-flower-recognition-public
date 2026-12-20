# ResNet-34 基线拓展（本次提交采用的唯一新增基线）

本文件记录从扩展实验归档中选取的 ResNet-34 结果；DenseNet、MobileNetV3 和 EfficientFormer 结果不纳入本次提交。

| 指标 | 测试均值 ± 总体标准差 |
|---|---:|
| Accuracy | 89.80% ± 0.70% |
| Macro-Recall | 89.79% ± 0.70% |
| Macro-F1 | 89.83% ± 0.70% |

三种子为11、22、33；阶段A和阶段B各150轮，阶段B验证集选点为 seed11=57, seed22=93, seed33=59。测试集为同一批134张校内照片，三种子合计402次预测事件。
预训练模型为 `timm/resnet34.a1_in1k`，阶段B解冻 `layer4`；BN运行统计和仿射参数均冻结。
