# 两区测试集

`region_1` 和 `region_2` 各包含 `rgb.tif`、`alphaearth64.tif` 与对应的 `label.tif`。`checksums.json` 记录六个输入文件的 SHA-256 和字节数。

标签采用原始 TIFF 文件及其元数据。元数据标记两份标签为按指定指标约束生成的合成参考，并注明并非独立观测地面真值。因此评价结果应表述为相对于所提供标签的评分。

冻结 ROI2 Proposed 推理结果保存在 `results/test/region_{1,2}/prediction.tif`，固定参数和权重哈希见 `results/test/parameters.json`。合并评价由 `scripts/evaluate_test.py` 执行。
