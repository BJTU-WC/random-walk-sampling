# 二维网格随机游走采样

[English](README.md) · [算法源码](src/random_walk_sampling/walk.py) · [运行示例](examples/demo.py)

在二维网格上使用分段偏置随机游走采集不重复的样本。两张掩码分别控制哪些位置可以通行、哪些位置可以采样。结果保留采样顺序和各个位置所属的轨迹段。

![网格随机游走示例及只允许通行区域的局部放大图](docs/example.png)

示例使用 200 × 200 的合成网格。灰色表示障碍物，绿色点表示采样位置，橙色菱形表示每段起点。黄色区域允许通行，但不采样。右图放大了虚线框内的区域。

## 快速运行

使用 Python 3.11 或更高版本，在项目根目录安装并运行示例。

```bash
python -m pip install ".[plot]"
python examples/demo.py --ratio 0.05 --seed 42 --plot --save
```

示例直接在本地生成网格。使用 Python 3.12 和 NumPy 2.3.5 运行时，29,138 个可采样位置中有 1,457 个被采集，共形成 9 段轨迹。取整后的实际采样比例为 5.0003%。

- `--plot` 将示例图保存到 `outputs/example.png`。
- `--save` 将采样结果和运行参数保存到 `outputs/walk.npz`。
- 再次使用相同选项运行时会覆盖对应的示例文件。

仅使用采样功能时，执行 `python -m pip install .` 即可。运行 `python examples/demo.py` 无需安装绘图库。

## 使用自己的网格

下例包含 8,000 个网格单元。障碍物占 400 个单元，另有 400 个单元只允许通行。余下 7,200 个位置可供采样，按 5% 的比例得到 360 个样本。

```python
import numpy as np
from random_walk_sampling import sample_walk

walkable = np.ones((80, 100), dtype=bool)
walkable[20:40, 30:50] = False

eligible = walkable.copy()
eligible[50:54, :] = False

sample = sample_walk(walkable, eligible=eligible, ratio=0.05, seed=42, cell_size_m=5)
assert sample.indices.size == 360
assert np.unique(sample.indices).size == 360
assert not sample.sampled_mask[50:54].any()

print(sample.row_col[:5])
print(sample.segment_ids[:5])
```

### 输入参数

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `walkable` | 必填 | 二维通行掩码，真值表示允许进入 |
| `eligible` | 所有可通行位置 | 与通行掩码同形。只有两张掩码均为真的位置才能采样 |
| `ratio` | `0.05` | 目标采样比例，范围为 [0, 1] |
| `seed` | `42` | 非负整数，用于初始化独立的 NumPy 随机数生成器 |
| `cell_size_m` | `1.0` | 网格间距，单位为米，用于计算局部采样密度和目标距离 |

两张掩码均支持布尔值或数值 0 和 1。复现同一次游走时，请保持掩码、调用参数和 NumPy 版本一致。

### 输出属性

`sample_walk` 返回一个 `WalkSample` 对象。对于大小为 `(H, W)` 的网格，位置从 0 开始按行编号，编号为 `row * W + column`。

| 属性 | 含义 |
| --- | --- |
| `indices` | 依次记录的采样位置编号，互不重复 |
| `row_col` | 每个采样位置的行、列坐标 |
| `segment_ids` | 与采样顺序一一对应的轨迹段编号 |
| `sampled_mask` | 已采样位置的布尔掩码 |
| `eligible_mask` | 通行掩码与采样掩码的交集 |
| `actual_ratio` | 已采样数除以可采样位置数，无可采样位置时为零 |
| `n_segments` | 非空轨迹段数量，包括单点段 |

可用 `sample.row_col[sample.segment_ids == 0]` 取出第一段的采样坐标。输出只记录实际采样位置，穿过只允许通行的区域后，相邻两条记录的坐标可能并不相邻。

## 采样规则

1. **计算预算**。当目标比例为正时，设可采样位置数为 `N`，采样预算为 `min(N, max(1, round(ratio * N)))`。恰好位于两个整数中间时取偶数。目标比例为零或无可采样位置时返回空结果。
2. **选择起点**。优先从采样数相对于配额较少的区域中选取尚未采样的位置。每段起点均计入预算。
3. **选择下一步**。在八邻域内排除障碍物、已采样位置、走过的边和会与已有对角步交叉的移动。根据方向连续性、区域覆盖、局部采样密度和靠近临时目标的程度评分。以 0.78 的概率选取得分最高的移动方向，其余情况下按得分比例随机抽取。
4. **分段与重启**。达到单段配额、步数上限或无路可走时结束当前段。各段共享已采样位置集合。若达到全局步数上限后仍有剩余预算，则从剩余可采样位置中补足，每个补充位置单独成段。

当取整后的预算覆盖所有可采样位置时，函数按行优先顺序返回全部位置，并统一标为第 0 段。该顺序不保证空间连续。各项参数和停止条件见[算法源码](src/random_walk_sampling/walk.py)。

## 测试

```bash
python -m unittest discover -s tests -v
```

## 许可证

[MIT](LICENSE)
