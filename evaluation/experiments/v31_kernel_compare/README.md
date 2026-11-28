# V3.1 三卷积核同批对照实验

## 目的

论文第 5 章需要一组 V3.1 的卷积核对照实验。三组实验只改变卷积核尺寸：

- `[2]` 单卷积核
- `[2,3]` 双卷积核
- `[2,3,4]` 三卷积核

其余条件完全一致：30 轮、lr 0.001、MSE、no-norm、保留单字、双池化、不过滤停用词、词表 30000、随机种子 42。

## 隔离原则

- 不修改 `train/train_v31.py`、页面训练接口或任何系统源码。
- 只复用 `train_v31.py` 的数据读取、分词、词表、评估等纯函数。
- 词向量/词表使用本目录 `cache/` 下的独立副本，不覆盖线上 `model_save/vocab_v31_kA-F_mse.json`。
- 不写 `model_save/active_model.json`，不触发“择优上线”。
- 模型、日志、曲线、归档全部写在本目录。

## 执行

```powershell
cd D:\TxtCNN
& .\.venv\Scripts\python.exe .\experiments\v31_kernel_compare\run_all.py
```

三组串行，约 75–90 分钟。

## 输出

- `kernel_comparison_v31.png`：左曲线、右柱状图
- `kernel_comparison_v31.json` / `.csv`：论文表格用的汇总数据
- `models/`：三个实验权重
- `logs/`：逐组训练日志和单组曲线
- `runs/`：按“训练TextCNNv3.1模型_k…_时间”归档的日志、曲线、权重、配置

## 与线上的关系

本实验不自动上线。线上仍是 `textcnn_v31_best.pth`（dev acc 77.51%）。图表底部的 77.51% 只作为线上生产权重的参考，不参与三组同批对照的排名。
