AI Generate 声明：代码使用 AI 辅助封装及测试，以下 readme 内容由 AI 生成后人工校对。

# vil3dtrans

轻量级 Python 三维表示转换库，核心仅依赖 NumPy。当前实现点云、稀疏体素和三角网格之间的五个转换方向；**点云 → mesh 尚未实现**，多视图、NeRF、3DGS 和文件解析接口后续扩展。

原英文详细说明备份：[README.en.md](README.en.md)（历史说明，当前接口以本文和代码为准）。

```bash
pip install -e .          # 基础功能
pip install -e ".[mc]"    # 可选：scikit-image Marching Cubes
```

## 1. 基本数据结构

三种结构均直接保存 NumPy 数组，也接受可转换为数组的列表。坐标系约定为右手系、Z 轴向上；长度单位由输入决定。RGB 整数颜色须在 `[0,255]`，构造时转为 uint8；浮点颜色须在 `[0,1]`。坐标和法线使用 float64，索引使用 int32。可选属性默认为 `None`。

### PointCloud：点云

```python
import numpy as np
from vil3dtrans import PointCloud, VoxelGrid, Mesh, convert, list_conversions

pcd = PointCloud(
    xyz=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
    colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],  # 可选
    normals=[[0, 0, 1]] * 3,                       # 可选
)
```

| 成员         | 含义                                                      |
| ------------ | --------------------------------------------------------- |
| `xyz`      | `(N,3)` 点坐标，不能为空                                |
| `colors`   | 可选 `(N,3)` RGB                                        |
| `normals`  | 可选 `(N,3)` 法线；建议传入单位法线，构造时不自动归一化 |
| `kind`     | `"pointcloud"`                                          |
| `len(pcd)` | 点数                                                      |

### VoxelGrid：稀疏占用体素

```python
vox = VoxelGrid(
    coords=[[0, 0, 0], [1, 0, 0]],
    origin=[0, 0, 0], pitch=0.1, shape=(2, 1, 1),
    colors=None, normals=None,
)
# 也可从三维数组构造，非零位置视为占用
vox_from_array = VoxelGrid.from_dense(np.ones((2, 2, 2)), pitch=0.1)
```

| 成员                                              | 含义                                                       |
| ------------------------------------------------- | ---------------------------------------------------------- |
| `coords`                                        | `(M,3)` 占用单元索引，必须唯一、非负且在 `shape` 内    |
| `origin`                                        | `(3,)`，单元 `(0,0,0)` 的最小角坐标                    |
| `pitch`                                         | 正数，立方体单元边长                                       |
| `shape`                                         | `(X,Y,Z)`，完整网格各轴单元数                            |
| `colors` / `normals`                          | 可选 `(M,3)` 颜色 / 法线                                 |
| `centers`                                       | 属性，返回 `(M,3)` 体素中心坐标                          |
| `kind` / `len(vox)`                           | `"voxelgrid"` / 占用体素数                               |
| `to_dense()`                                    | 返回形状为 `shape` 的 uint8 占用数组                     |
| `from_dense(volume, origin=(0,0,0), pitch=1.0)` | 类方法，从非空三维占用数组构造                             |
| `is_surface()`                                  | 返回 `(M,)` 布尔数组，至少一个面邻居为空即为表面体素     |
| `exposed_faces()`                               | 返回 `(M,3,2)` 布尔数组，分别表示各轴负/正方向面是否暴露 |

索引约定：`ijk = floor((p-origin)/pitch)`；中心为 `origin + (ijk+0.5)*pitch`。

### Mesh：三角网格

```python
mesh = Mesh(
    vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
    faces=[[0, 1, 2]],
    vertex_colors=None,
)
```

| 成员                               | 含义                                                            |
| ---------------------------------- | --------------------------------------------------------------- |
| `vertices`                       | `(V,3)` 顶点坐标                                              |
| `faces`                          | `(F,3)` 三角形顶点索引；约定从外部看为逆时针                  |
| `vertex_colors`                  | 可选 `(V,3)` 顶点 RGB                                         |
| `kind`                           | `"mesh"`                                                      |
| `n_vertices` / `n_faces`       | 属性，顶点数 / 三角形数                                         |
| `face_areas()`                   | 返回 `(F,)` 三角形面积                                        |
| `is_watertight()`                | 是否每条无向边恰好由两个面共享                                  |
| `is_manifold()`                  | 是否为闭合拓扑二维流形；不检查自交或面朝向一致性                |
| `signed_volume()` / `volume()` | 有向体积 / 其绝对值；实际包围体积需以闭合、正确朝向的网格为前提 |

### 共有函数

| 函数                                       | 含义                                                             |
| ------------------------------------------ | ---------------------------------------------------------------- |
| `bounds()`                               | 返回轴对齐包围盒 `(lo, hi)`；体素按占用单元计算                |
| `center()` / `size()` / `diagonal()` | 包围盒中心 / 三轴长度 / 对角线长度                               |
| `transform(matrix, inplace=False)`       | 应用 `(4,4)` 仿射矩阵，默认返回副本；`inplace=True` 原地修改 |

体素变换仅支持平移和正的均匀缩放；点云法线随变换更新，含法线时要求线性部分可逆。空 mesh / 体素不适用于包围盒计算及多数转换。

## 2. 转换接口

```python
result = convert(obj, "目标类型", method=None, strict=False, **kwargs)
print(list_conversions())  # 查看当前注册的方法
```

目标名称为 `"pointcloud"`、`"voxelgrid"`、`"mesh"`。`method=None` 选择该方向默认算法，其余参数传入转换函数。转换返回新对象，不修改输入。目前各方法均标记为有损，会发出 `LossyConversionWarning`；`strict=True` 会将其作为异常抛出，而不是提高重建精度。不支持的转换抛出 `UnsupportedConversion`。

### mesh → pointcloud：面积加权采样

```python
pcd = convert(mesh, "pointcloud", method="area", n=10000, normals="face", seed=0)
```

| 参数（默认值）        | 含义                                                     |
| --------------------- | -------------------------------------------------------- |
| `n=None`            | 点数；与 `density` 二选一，两者均省略时取 100000       |
| `density=None`      | 每单位面积的点数，最终数量为 `round(density * 总面积)` |
| `sampling="random"` | 面积加权随机采样；`"blue_noise"` 尚未实现              |
| `normals="vertex"`  | 插值顶点法线；`"face"` 使用面法线；`"none"` 不生成   |
| `colors=True`       | 有顶点颜色时做重心插值                                   |
| `seed=0`            | 随机种子                                                 |

方法：按面积选择三角形，再以平方根重心公式均匀采样。参考 Turk（1990），*Generating Random Points in Triangles*；可对照 [Open3D `sample_points_uniformly`](https://www.open3d.org/docs/release/python_api/open3d.geometry.TriangleMesh.html#open3d.geometry.TriangleMesh.sample_points_uniformly)。

### pointcloud → voxelgrid：占用分箱

```python
vox = convert(pcd, "voxelgrid", method="binning", pitch=0.02)
```

| 参数（默认值）     | 含义                                              |
| ------------------ | ------------------------------------------------- |
| `pitch=None`     | 单元边长；提供后优先使用，忽略 `resolution`     |
| `resolution=256` | 未给 `pitch` 时，用包围盒最长边除以此值求边长   |
| `bounds=None`    | 可指定 `(lo,hi)` 来固定格点；默认使用输入包围盒 |
| `pad=0`          | 网格外扩的单元层数                                |

方法：按格点索引分组去重，组内颜色平均后输出 `[0,1]` float32，法线平均后归一化。与 [PCL VoxelGrid](https://pointclouds.org/documentation/tutorials/voxel_grid.html) 的分箱思想相近，但本库输出占用体素，PCL 示例输出点的质心。

网格包含上端点，当前 `shape = ceil((hi-lo)/pitch) + 2*pad + 1`，因此 `resolution` 不等于最终最长轴的单元数。裁剪依据生成的网格范围，并非严格按原始 `bounds` 盒裁剪。

### mesh → voxelgrid：表面体素化

```python
vox = convert(mesh, "voxelgrid", method="surface", pitch=0.02,
              mode="conservative", batch_size=262144)
```

`pitch=None`、`resolution=256`、`bounds=None` 的含义同上；其余参数：

| 参数（默认值）          | 含义                                                           |
| ----------------------- | -------------------------------------------------------------- |
| `pad=1`               | 网格外扩层数；当前要求各轴网格尺寸至少为 3                     |
| `mode="conservative"` | 用三角形与候选单元的相交关系提取表面壳层                       |
| `mode="thin"`         | 每个投影列取一个深度单元，可能丢失小三角形；`"solid"` 未实现 |
| `colors=True`         | 插值顶点颜色，同一体素多个命中时保留首个颜色                   |
| `normals=True`        | 累计命中面的面积加权法线并归一化                               |
| `batch_size=262144`   | 单批投影候选单元数量上限，不是总内存限制                       |

参考 Schwarz、Seidel（2010），[Fast Parallel Surface and Solid Voxelization on GPUs](https://michael-schwarz.com/research/publ/2010/vox/) 的投影和相交测试思路。本库为 NumPy 实现，不是该论文的完整 GPU 实现；当前输出表面占用，不填充内部。

### voxelgrid → pointcloud：读取体素代表点

```python
pcd = convert(vox, "pointcloud", method="cells", where="surface")
```

| 参数（默认值）        | 含义                                                                    |
| --------------------- | ----------------------------------------------------------------------- |
| `where="all"`       | 每个占用体素输出一点；`"surface"` 仅选表面体素                        |
| `position="center"` | 取单元中心；`"random"` 在单元内均匀随机取点                           |
| `normals="stored"`  | 读取已有法线并归一化；`"exposed"` 累加暴露面的方向；`"none"` 不输出 |
| `seed=0`            | 随机取点种子                                                            |

颜色随所选体素保留。这是按格点定义直接读取，无需重建算法。暴露面判断使用六邻域；薄壁两侧法线可能抵消为零，因此不能将它视为可靠的原始曲面法线估计。

### voxelgrid → mesh：体素边界或等值面

```python
mesh = convert(vox, "mesh")                          # 默认 blocky
smooth = convert(vox, "mesh", method="dual")
checked = convert(vox, "mesh", method="manifold")
mc = convert(vox, "mesh", method="marching_cubes")    # 需要 mc 可选依赖
```

所有方法支持 `colors=True`，控制是否传递体素颜色。

| `method`         | 方法及额外参数                                                                       | 参考                                                                                                                                                                                                                     |
| ------------------ | ------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `blocky`（默认） | 输出暴露体素面。`merge=False` 控制是否合并共面矩形；`weld=True` 控制是否共享顶点 | [Lysenko：Meshing in a Minecraft Game](https://0fps.net/2012/06/30/meshing-in-a-minecraft-game/) 的矩形合并思路                                                                                                           |
| `surface_nets`   | 每个穿过表面的网格单元放置一个顶点，位置取边交点的平均值                             | Gibson（1998），*Constrained Elastic Surface Nets*；支持可选的单元约束弹性松弛（红黑分组更新）                                                                                                                         |
| `dual`           | 按单元内部表面分片分配顶点，减少接触导致的拓扑问题                                   | Schaefer、Ju、Warren（2007），[Manifold Dual Contouring](https://doi.org/10.1109/TVCG.2007.1012)；仅借鉴分片思想，并非完整论文实现                                                                                        |
| `manifold`       | 执行 `dual` 后检查 `is_manifold()`；失败时警告并返回原网格，不自动修复           | 本库检查封装                                                                                                                                                                                                             |
| `marching_cubes` | 调用 scikit-image 的 Lewiner MC；没有 `manifold` 布尔参数                          | Lewiner 等（2003），*Efficient Implementation of Marching Cubes’ Cases with Topological Guarantees*；[scikit-image 接口](https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.marching_cubes) |

`blocky` 保留体素集合的几何边界；`merge=True` 可能出现 T 接点，`weld=False` 不保证按索引闭合。其余提取方法会改变局部形状，并使用稠密标量场。`dual` 和 `manifold` 不承诺所有输入均得到流形结果。

也可直接调用独立函数：

```python
from vil3dtrans.converters.voxelgrid_mesh import voxelgrid_to_mesh_manifold
mesh = voxelgrid_to_mesh_manifold(vox, colors=True)
```

### Surface Nets 弹性迭代

```python
mesh = convert(vox, "mesh", method="surface_nets",
               iterations=20, energy_tol=1e-5)
```

- `iterations=0`：默认关闭平滑，保留边交点平均值；正整数为最大迭代轮数。
- `energy_tol=1e-5`：相邻两轮能量相对变化 `abs(E_old-E_new)/E_old` 不超过此值时提前停止；旧能量为零也停止。`None` 禁用提前停止。
- 能量为去重后的四边形边长平方和（在格点单位中计算），不包括三角化对角线。每轮依次更新两组不相邻顶点，并限制在原始采样单元内。
- 该优化不保体积，不修复非流形连接；极小或细薄结构可能收缩甚至退化。需保留精确体素边界时使用 `blocky`。

约束松弛思路参考 [Gibson 的 Surface Nets 技术报告](https://www.merl.com/publications/docs/TR99-24.pdf)。本库使用边交点平均值初始化与红黑分组更新，不是逐行复现原论文。
