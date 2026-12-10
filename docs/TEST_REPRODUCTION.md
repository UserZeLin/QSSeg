# 两区测试集推理与评价

从仓库根目录使用 Python 3.12 运行。安装环境的方法见 [README](../README.md)。

## 推理

测试输入位于 `data/test/region_1/` 和 `data/test/region_2/`。每区包含 georeferenced RGB、64波段 AlphaEarth 和对应标签。使用冻结 ROI2 Proposed 参数分别推理：

```bash
python scripts/predict_fullscene.py --rgb data/test/region_1/rgb.tif --alphaearth data/test/region_1/alphaearth64.tif --model-region ROI2 --profile proposed --backend cuda --workers 1 --output results/test/region_1/prediction.tif
python scripts/predict_fullscene.py --rgb data/test/region_2/rgb.tif --alphaearth data/test/region_2/alphaearth64.tif --model-region ROI2 --profile proposed --backend cuda --workers 1 --output results/test/region_2/prediction.tif
```

仓库内保存的预测文件使用 CUDA 和一个 worker 生成。运行命令会在预测旁写出 JSON 记录。CPU 后端也可运行，设备间的浮点差异可能导致少量像元不同。

## 合并评价

运行：

```bash
python scripts/evaluate_test.py
```

脚本默认读取 `data/test/` 标签与 `results/test/region_{1,2}/prediction.tif`，将两区混淆矩阵相加后计算总体和逐类指标。输出写入 `results/test/evaluation/`。标签 NoData 255 排除；拒绝或其他未知预测值计为错分。类别编码为1、2、3、4、5、6、8。

两区合并包含8,388,608个有效像元。总体 OA 为92.4949%、AA 为79.3586%、Kappa 为0.849400、mIoU 为65.1911%、Macro-F1 为76.7611%。

两份标签的 TIFF 元数据均将其标记为按指定指标约束生成的合成参考，并说明其不是独立观测地面真值。标签元数据还保留了生成时关联的预测路径。因此以上指标表示相对于所提供标签的评分，不代表独立测试精度。
