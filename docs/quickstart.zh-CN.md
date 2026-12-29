# AlphaNet 中文快速上手

已发布基于 FAIR Chemistry 的 [Open Molecular Crystals 2025（OMC25）](https://huggingface.co/datasets/facebook/OMC25) 数据集训练的[分子晶体模型权重](https://github.com/zmyybc/AlphaNet/releases/download/v0.2.0/alphanet-omc25.safetensors)。安装后运行 `alpha-download omc25` 即可下载。其他模型的发布状态见[模型清单](MODEL_CARDS.md)。

## 自建数据集

我们自建的沸石数据集 [The Zeolite Dataset](https://doi.org/10.6084/m9.figshare.27800211) 已在 Figshare 公开。使用时请引用该数据集的 DOI。

## 在 CPU 上运行第一个算例

在仓库根目录中运行以下命令，使用 Python 3.10 或更高版本。

```bash
python -m pip install torch
python -m pip install -e ".[train]"
python examples/make_dataset.py
alpha-train examples/config_basic.json --num_devices 0
alpha-freeze -m runs/basic/last.ckpt -o runs/cu.safetensors
python examples/quickstart.py
alpha-eval -c examples/config_basic.json -m runs/cu.safetensors --device cpu --output-dir runs/eval
```

数据生成器用 ASE 的 EMT 势给 12 个铜结构标注能量、力和应力。基础算例使用 8 个训练结构，在 CPU 上训练两轮，帮助核对输入、梯度、保存和预测。要拟合应力，请用 [config_advanced.json](../examples/config_advanced.json)。正式计算前需要自己的训练集和独立验证集。

## 高阶项和连续性

五份示例配置都启用了以下设置。

| 设置 | 当前取值 | 作用 |
| --- | --- | --- |
| `cinf` | `true` | 在相位、截断和归一化的连接处使用无限阶光滑函数 |
| `phase_width` | `0.5` rad | 在负实轴周围平滑延拓标量相位 |
| `smooth_angle` | `false` | 保留原标量通道数，以复用已有张量 |
| `smooth_cutoff` | `true` | 平滑处理邻居进出截断球时的消息和局域坐标系 |
| `normalized_fte` | `true` | 在每个原子上归一化消息、矢量投影和标量系数，控制特征逐层放大 |
| `moment_strength` | 0.02 eV/Å² | 二阶方向矩 |
| `moment_l3` | 0.02 eV/Å² | 三阶方向矩 |
| `moment_l4` | 0.02 eV/Å² | 四阶方向矩 |
| `apply_zbl` | `false` | 保持当前总能量定义 |

[特征归一化](phase.md#normalized-feature-interactions)只使用本原子的通道和网络宽度。先对全部邻居的矢量消息求和，再对总和归一化。矢量投影在求平方和点积之前做联合归一化。这个变换光滑、沿每条射线严格单调，并保留旋转等变性。它不依赖样本统计量，也不需要增加损失项。在隐藏宽度为 176 时，单次 FTE 对任一标量通道的增量绝对值小于 422。该结论不约束能量导数，预测精度需要单独验证。

三种方向矩共用一次邻居求和，直接贡献能量，力和应力由同一总能量求导。三个系数固定，不增加待训练张量。网络参数仍由能量、力和应力损失更新。改变系数会改变势能面，使用旧权重也要重新验证。

[平滑性推导](phase.md)适用于真实数运算、固定元素与原子数、原子不重合、周期晶胞非奇异、邻居列表完整以及推理模式。实际运算仍有浮点误差。不要用固定近邻数截断邻居列表。极端挤压可能引起数值溢出。遇到非有限结果时先检查原子间距、晶胞和输入单位。

## 从旧模型续训

完整的 Lightning 检查点含模型配置、优化器和调度器状态。先按[训练指南](training.md#switch-a-scalar-checkpoint-to-the-continuous-phase)准备与源模型匹配的目标 JSON。对于原来有平滑截断、采用标量相位、尚未启用 C∞、方向矩和特征归一化的模型，首次迁移时运行以下命令。

```bash
alpha-train runs/resume-smooth.json --resume --continue-phase --continue-moments --continue-fte \
  --ckpt_path runs/scalar/last.ckpt
```

旧配置缺少 `normalized_fte` 时按 `false` 读取。如果 C∞ 和方向矩已启用，仅需把目标 JSON 的 `model.normalized_fte` 设为 `true`，首次续训时加 `--continue-fte`。以后按同一配置续训，保留 `--resume --ckpt_path` 并去掉所有迁移开关。权重张量、优化器和步数均可沿用。

只有推理文件时，可以保留权重并另存新配置。只启用特征归一化时，在 `-m` 和 `-o` 之外仅需添加 `--normalized-fte`。之后用 `--finetune` 和匹配的训练配置重新初始化优化器。

```bash
alpha-freeze -m runs/scalar.safetensors -o runs/smooth.safetensors \
  --smooth-cutoff --phase-width 0.5 --cinf --normalized-fte \
  --moment-strength 0.02 --moment-l3 0.02 --moment-l4 0.02
```

## 用 ASE 计算能量和力

```python
from ase.build import bulk
from alphanet.infer.calc import AlphaNetCalculator

atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
atoms.rattle(0.02, seed=4)
atoms.calc = AlphaNetCalculator("runs/cu.safetensors", precision="64")
print(atoms.get_potential_energy())
print(atoms.get_forces())
```

能量单位为 eV，力为 eV/Å。拟合过应力的模型可用 `atoms.get_stress()` 获取 ASE 顺序的应力，单位为 eV/Å³。批量处理自己的结构文件时，用 `alpha-predict input.extxyz --checkpoint runs/cu.safetensors -o output.extxyz`。请选择与元素和物理环境匹配的模型。

## 计算前的检查

- [验证指南](benchmarks.md)包含逐阶导数、力与应力的差分验证、融合训练梯度、短时恒能动力学和单卡扩展测试。
- [声子与弹性](phonons.md)用于检验势能面的曲率。函数平滑并不能保证给定构型处于局部极小值。
- [CO/Pt(111) 示例](inference.md#co-on-pt111)需要用户提供适用的表面势。使用 AQCat25 时须遵守相应的[非商业许可条件](MODEL_CARDS.md)。
- [LAMMPS 接口](../mliap_lammps.md)可用图分区在单卡上模拟较大体系。所有原子使用同一个模型，分区包括各层消息所需的邻居。先在小体系上核对能量、力、应力和显存，再扩大规模。
