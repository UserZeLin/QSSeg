# QSSeg

QGSLIC 超像素、GCN 筛选与 AlphaEarth 分类。

[English](README.md) · [Notebook](notebooks/01_end_to_end_demo.ipynb) · [文件目录](DIRECTORY.md)

![流程](assets/framework6.png)

## 运行

仓库根目录使用 Python 3.12：

```bash
python -m pip install -r requirements-notebook.txt
jupyter lab notebooks/01_end_to_end_demo.ipynb
```

设置 `FIGURE_PATH` 后运行全部单元。外部影像需提供带地理参考的 2048 × 2048 RGB、`MODEL_REGION` 及对应 `ALPHAEARTH_PATH`。

```bash
python scripts/run_demo.py --profile coarsened
python scripts/run_demo.py --profile coarsened --backend cuda
python scripts/run_demo.py --profile coarsened --backend cuda --workers 3
python scripts/predict_image.py --rgb RGB.tif --alphaearth AE64.tif --model-region USA
python scripts/predict_fullscene.py --rgb RGB.tif --alphaearth AE64.tif --model-region USA --backend cuda --workers 6 --output outputs/fullscene.tif
```

可选配置：`coarsened`（默认，采用选定的 `local_sensitive_edge050` 参数）、`local16`。参数见 [config/profiles.json](config/profiles.json)。运行产物写入 `demo_outputs/`、`outputs/` 和 `cache/`。

执行 `python scripts/print_parameters.py` 打印实际生效参数。

默认 `auto` 在 CUDA 可用时加速窗口特征，并使用编译后的 CPU 清理；连通区域生长保留在 CPU，`--workers 3` 可并行处理独立示例区域。无 GPU 时可用 `--backend cpu`。详见[后端说明](docs/GPU_BACKEND.md)。

## 示例

每组从左到右为 ROI2、USA_A，展示相同位置的中心 768 × 768 局部。

四叉树网格与块中心

![四叉树网格与块中心](assets/quadtree_centers.png)

初始种子点

![初始种子点](assets/initial_seeds.png)

超像素结果

![超像素结果](assets/superpixels.png)

预测结果回填

![预测结果回填](assets/prediction_fill.png)

重新生成示例图：`python scripts/render_readme_figures.py --update-readme-assets`。

## 其他命令

```bash
python -m pip install -r requirements-training.txt
python scripts/train_gcn.py --profile all
python scripts/calibrate_gcn.py --profile all
python scripts/compare_labels.py --profile coarsened
python evaluation/run_evaluation.py --profile coarsened
```

[数据与模型说明](docs/MODEL_CARDS.md) · [评价](evaluation/README.md) · [修改记录](docs/CHANGES_20261020.md) · [来源](NOTICE.md)
