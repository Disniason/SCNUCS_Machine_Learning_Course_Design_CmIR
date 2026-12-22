# CmIR多模态情感分析复现

本仓库为华南师范大学机器学习课程设计的开源代码版本，复现论文《Learning Invariant Modality Representation for Robust Multimodal Learning from a Causal Inference Perspective》提出的CmIR算法，并在CMU-MOSEI数据集上完成训练、验证、测试与结果分析。

- 原始论文：Mai S, Han S. Learning invariant modality representation for robust multimodal learning from a causal inference perspective[A]. In Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)[C]. Stroudsburg: Association for Computational Linguistics, 2026: 45698-45721.
- 开源仓库：https://github.com/Disniason/SCNUCS_Machine_Learning_Course_Design_CmIR

## 1. 项目简介

CmIR从因果推理视角把每个模态的表示分解为跨环境稳定的不变表示和环境特定的虚假表示，并通过预测损失、不变性约束、互信息约束和重构约束联合训练。本仓库完整包含数据预处理与缓存、模态解耦编码器、预测器、重构解码器、损失函数、训练与评估流程，以及课程设计报告对应的实验配置和关键日志。

## 2. 目录结构

下文中`CmIR/`指包含`main.py`的核心代码目录。

```text
.
├── README.md
└── CmIR/
    ├── main.py                       # 唯一运行入口
    ├── config.py                     # 全部超参数与路径配置
    ├── requirements.txt              # Python依赖
    ├── __init__.py
    ├── datasets/
    │   ├── __init__.py               # 数据集协议与加载器构建
    │   ├── CMU_MOSEI.py              # .csd读取、特征缓存、划分、标准化
    │   └── synthetic_demo.py         # 无原始数据时的合成数据冒烟测试
    ├── model/
    │   ├── __init__.py
    │   ├── cmir.py                   # CmIR主模型
    │   ├── encoder.py                # 模态编码器
    │   ├── decoder.py                # 重构解码器
    │   ├── predictor.py              # 不变表示预测器
    │   ├── components.py             # 公共网络组件
    │   └── factory.py                # 模型构建工厂
    ├── train/
    │   ├── __init__.py
    │   ├── pipeline.py               # 数据、模型、损失、训练器装配
    │   ├── trainer.py                # 训练、验证、测试、检查点与日志
    │   ├── losses.py                 # 预测损失与三项结构约束
    │   ├── metrics.py                # 回归与分类评价指标
    │   ├── factory.py                # 损失、优化器、调度器与训练器工厂
    │   └── utils.py                  # 随机种子、日志等辅助函数
    └── runs/
        └── CMU_MOSEI_20261127-224300/       # 报告对应的正式实验
            ├── config.json                  # 该次运行的完整配置
            └── logs/
                ├── history.json             # 512轮逐轮汇总指标与最优检查点记录
                ├── epoch_0003.json          # 验证集最优轮次的逐样本预测
                └── epoch_0512.json          # 末轮逐样本预测
```

## 3. 环境依赖

实验在以下环境完成：

- Python 3.13.3
- PyTorch 2.7.1+cu118
- CUDA 11.8
- 其他依赖见`CmIR/requirements.txt`

安装依赖：

```bash
pip install -r CmIR/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu118
```

## 4. 数据准备

本仓库不包含CMU-MOSEI原始数据及预处理缓存。默认配置使用GloVe文本特征、COVAREP语音特征和OpenFace 2.0视觉特征，不需要原始wav、mp4和文本文件。

1. 下载CMU-MOSEI Computational Sequences数据（例如Hugging Face镜像：https://huggingface.co/datasets/reeha-parkar/cmu-mosei-comp-seq ）。
2. 将`.csd`文件放入数据目录的`data/`子目录，包含`CMU_MOSEI_Labels.csd`、`CMU_MOSEI_TimestampedWords.csd`、`CMU_MOSEI_TimestampedWordVectors.csd`、`CMU_MOSEI_COVAREP.csd`、`CMU_MOSEI_OpenFace2.csd`、`CMU_MOSEI_VisualFacet42.csd`。
3. 在`CmIR/datasets/CMU_MOSEI.py`第47行修改`DATASET_ROOT`为本地数据根目录。默认值为`D:\datasets\CMU-MOSEI`。
4. 首次运行时程序会自动在`DATASET_ROOT/CmIR_cache`下构建特征缓存，缓存不属于仓库内容。

若启用BERT、AST或ResNet50等神经骨干，需要额外准备原始音频、视频和对应预训练权重，并在`CmIR/datasets/CMU_MOSEI.py`的配置区修改后台类型与权重路径。

## 5. 运行方式

项目只有一个入口，不接受命令行参数，所有实验设置均在`CmIR/config.py`中修改。

```bash
cd CmIR
python main.py
```

或在仓库根目录执行：

```bash
python CmIR/main.py
```

默认配置为：CMU-MOSEI数据集、回归任务、batch size 64、512个epoch、AdamW优化器、学习率1e-4、权重衰减1e-4、梯度裁剪1.0、监控指标为`val_loss`、`val_mae`、`val_corr`、单卡`cuda:0`。

无原始数据时可用合成数据验证代码能否运行：将`CmIR/config.py`中的`data.name`改为`"synthetic_demo"`，再执行`python main.py`即可完成端到端测试。

## 6. 输出文件

一次训练的产物写入`CmIR/runs/<数据集名>_<时间戳>/`：

- `config.json`：本次运行的完整配置、数据规格与模型参数量。
- `checkpoints/best_val_loss.pt`、`best_val_mae.pt`、`best_val_corr.pt`、`last.pt`：最优检查点与末轮权重。
- `logs/epoch_XXXX.json`：该轮逐批损失、验证与测试指标、逐样本预测。
- `logs/history.json`：全部轮次的汇总指标、最优值及对应轮次。

为保证仓库体积适合GitHub托管，检查点、原始数据、特征缓存、非正式运行的日志以及正式运行中其余510轮的逐轮日志均未包含在仓库中。保留的`CMU_MOSEI_20261127-224300`包含完整512轮汇总指标`history.json`、实验配置`config.json`以及支撑报告图5-4至图5-6的第3轮、第512轮逐样本预测，重新按相同配置训练即可生成完整日志和权重。

## 7. 主要实验结果

实验采用8:1:1随机划分（随机种子42），验证集最优轮次为第3轮，训练结束时恢复该轮权重作为正式测试模型。测试集共329条样本，结果如下：

| 模型 | MSE/Loss | MAE | Corr | Acc-2 | F1 | Acc-7 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 验证集最优模型（epoch 3） | 0.2797 | 0.4219 | 0.6698 | 0.7629 | 0.8297 | 0.5988 |
| 末轮模型（epoch 512） | 0.2886 | 0.4162 | 0.6850 | 0.7660 | 0.8262 | 0.6261 |

其中epoch 3为严格按验证集选出的正式模型；epoch 512的结果仅用于分析完整训练轮次的影响。

## 8. 复现协议与注意事项

- 模型选择只依据验证集，测试集不参与检查点选择；正式结果为验证集最优的epoch 3模型。
- 验证集与测试集均按8:1:1从数据集中随机划分得到，标准化统计量只由训练集计算，避免验证集与测试集信息泄漏。
- 报告中的损失曲线、指标曲线与验证/测试一致性分析可由`history.json`复现，残差分布、七档混淆矩阵与预测散点图可由`epoch_0003.json`和`epoch_0512.json`复现。
- 仓库只包含源代码和必要实验记录，不包含任何个人身份信息、本机用户目录、模型权重或数据集原始文件。

## 9. 参考资料

1. Mai S, Han S. Learning invariant modality representation for robust multimodal learning from a causal inference perspective[A]. In Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)[C]. Stroudsburg: Association for Computational Linguistics, 2026: 45698-45721.
2. Zadeh A, Liang P P, Vanbriesen J, et al. Multimodal language analysis in the wild: CMU-MOSEI dataset and interpretable dynamic fusion graph[A]. In Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (Long Papers)[C]. Melbourne: Association for Computational Linguistics, 2018: 2236-2246.
