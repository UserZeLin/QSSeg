# Structural QGSLIC → GCN → AlphaEarth 分类

[English README](README.md) · [英文 Notebook](notebooks/01_end_to_end_demo_en.ipynb) · [中文 Notebook](notebooks/01_end_to_end_demo.ipynb) · [完整目录](DIRECTORY.md)

这是**首次部署发布版**：Notebook输出留空，不附带已生成的预测、分区、指标或运行报告。运行代码后才会生成结果；`assets/`中的PNG仅作为README静态示意图。

## 总流程

![完整推理流程](assets/framework6.jpg)

## USA_A：种子点、超像素与参考标签填图

展示一幅原生 **2048×2048 USA_A** 图像的三个阶段：**481个初始种子点**、**Structural QGSLIC超像素**以及**将参考标签填入这些超像素后的结果**。

![USA_A种子点、超像素和参考标签多数类填图](assets/usa_a_reference_demo.png)

最后一幅图将每个超像素内有效真值标签的多数类赋给该超像素，并填充其原始对象ID。corn=0和others=1均为有效参考类别，只排除参考标签中的NoData。**这幅图是真值辅助示意，不是模型预测或精度结果。**

重新生成图片并导出其标签栅格：

```bash
python scripts/render_usa_a_reference_demo.py
```

运行命令后，先从RGB重新分割，再在 `demo_outputs/USA_A_reference_demo/` 生成 `provenance.json`、`reference_majority_fill.tif`、种子坐标、逐对象标签和图片；这些文件不随仓库分发。只有显式添加 `--update-readme-image` 才会替换README静态图片。

## 运行 Notebook

使用Python 3.12，在仓库根目录执行：

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-notebook.txt
jupyter lab notebooks/01_end_to_end_demo_en.ipynb
```

修改Notebook的输入单元，然后运行全部单元：

```python
FIGURE_PATH = ROOT / 'data/USA_A/rgb.tif'
MODEL_REGION = 'auto'
ALPHAEARTH_PATH = None
RESEGMENT = True
```

Notebook初始输出为空，运行时执行完整的**单图推理**流程，生成GCN/MLP预测和中间图。超像素从RGB重新计算，不依赖保存分区。英文输出生成到 `demo_outputs/single_image_en/`，中文输出生成到 `demo_outputs/single_image/`；与上面的参考标签填图示意分别保存。

对于新影像，需提供完全有效、带地理参考的2048×2048 uint8 RGB GeoTIFF，设置 `MODEL_REGION='USA'` 或 `'ROI2'`，并提供CRS相同且完整覆盖当前影像的64波段 `ALPHAEARTH_PATH`。包内样例会自动选择输入及检查点。

## 仓库代码介绍

| 文件或目录 | 作用 |
|---|---|
| [structural.py](src/qgslic_demo/structural.py) | GPV+MTD预算四叉树及ISLAND64细化。 |
| [dispersion.py](src/qgslic_demo/dispersion.py) | 用于确定四叉树分裂优先级的结构描述子。 |
| [vendor/](src/qgslic_demo/vendor/) | 优化版可变尺度SLIC实现。 |
| [features.py](src/qgslic_demo/features.py) | 对象核心统计、AlphaEarth聚合及邻接特征。 |
| [models.py](src/qgslic_demo/models.py) | GCN和MLP网络定义及前向计算。 |
| [pipeline.py](src/qgslic_demo/pipeline.py) | 加载输入、分割、图筛选、分类、中心提取、填图与导出。 |
| [visualize.py](src/qgslic_demo/visualize.py) | 总流程图和各阶段可视化。 |
| [run_demo.py](scripts/run_demo.py) | 运行包内推理样例。 |
| [execute_notebook.py](scripts/execute_notebook.py) | 执行并保存任一语言版本的Notebook。 |
| [render_usa_a_reference_demo.py](scripts/render_usa_a_reference_demo.py) | 生成上方USA_A种子点、超像素及参考标签填图。 |

`config/`记录设置，`data/`提供RGB、AlphaEarth、参考标签和划分输入，`weights/`包含冻结权重。`demo_outputs/`与`cache/`在运行后创建，并由Git忽略。本包包含网络定义和推理代码，不含独立训练循环。布局见[DIRECTORY.md](DIRECTORY.md)，权重详情见[模型说明](docs/MODEL_CARDS.md)，重新评分入口见[evaluation/README.md](evaluation/README.md)。

## 校验与打包

```bash
python scripts/build_release.py --zip
python scripts/verify_bundle.py
```

打包命令会清空Notebook输出，并排除所有运行输出目录。默认校验检查干净发布包、输入和权重；执行推理后可运行 `python scripts/verify_bundle.py --outputs` 核对新生成的导出文件。`manifest.json`记录发布文件的SHA256，来源及授权信息见[NOTICE.md](NOTICE.md)。
