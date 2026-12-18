# 代码说明

## 主实验程序

`run_experiments.py` 是统一实验入口，包含：

- 五类数据集扫描与分层抽样；
- 图像读取与预处理；
- HOG、LBP 特征提取；
- SVM、MLP、MobileNetV2、MobileNetV2+CBAM 训练；
- 三随机种子数据划分；
- Accuracy、Macro-F1、Balanced Accuracy 和逐类 Recall 计算；
- 混淆矩阵、训练记录、CSV 汇总及统计图生成。

## 模型实现文件

`models/` 按方法组织模型代码：

- `svm_classifier.py`：HOG/LBP 特征与 SVM 分类流程；
- `mobilenetv2_classifier.py`：MobileNetV2 图像分类模型；
- `mobilenetv2_cbam.py`：加入 CBAM 注意力模块的 MobileNetV2 模型。

## 运行方式

从仓库根目录打开 PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

# 快速流程检查（不作为正式实验结果）
python code/run_experiments.py --quick

# 正式三随机种子实验
python code/run_experiments.py
```

主程序自动读取仓库根目录下的 `dataset/`，并在 `results_seed_runs/` 中生成运行结果。首次执行 CNN 特征提取时需要下载 ImageNet 预训练 MobileNetV2 权重。

## 复现注意事项

- 数据目录名称必须与 `dataset/README.md` 一致；
- 不要将快速测试结果用于正式结果表；
- 固定抽样清单、随机种子和划分文件保存在 `results/`；
- CNN 骨干保持冻结，重复训练分类头；CBAM 实验同时训练注意力模块；
- 原始图片和大型模型权重不纳入 Git 仓库。
