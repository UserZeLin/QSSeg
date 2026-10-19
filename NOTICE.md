# 来源及授权说明

本目录基于ROI2_map工程原结构分割实验与已验证的85维GCN/MLP推理实现整理。结构方法来自 `outputs/quadtree_gpv_lgd_mtd_usa_two2048/code/` 的 `dispersion.py`、`run_structural_qgslic.py`、`structural_qgslic_experiments.py` 和 `refine_structural_boundaries.py`；模型与特征来源见 `docs/source_provenance.json`。

结构函数仅调整导入，vendor仅替换原脚本中的机器绝对路径示例。输入数据进行原生格网无损裁取，权重未改变。NumPy、PyTorch、scikit-image等第三方库按依赖安装，本目录不转授其许可证。

原工程未为此次打包指定新的开源许可证，因此没有擅自添加MIT等许可证。上传者按自己持有的数据和代码授权选择发布许可证及数据分发方式。
