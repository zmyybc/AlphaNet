# AlphaNet 中文快速上手

安装后可以下载四套预训练权重。

- [MPtrj-sAlex 模型](https://github.com/zmyybc/AlphaNet/releases/download/v0.2.2/alphanet-mptrj-salex.safetensors)通过 `alpha-download mptrj-salex` 下载。
- [OMat24 模型](https://github.com/zmyybc/AlphaNet/releases/download/v0.2.2/alphanet-omat24.safetensors)通过 `alpha-download omat24` 下载。
- [分子晶体模型](https://github.com/zmyybc/AlphaNet/releases/download/v0.2.1/alphanet-omc25.safetensors)使用 FAIR Chemistry 的 [OMC25 数据集](https://huggingface.co/datasets/facebook/OMC25)训练。运行 `alpha-download omc25` 下载。
- [表面催化模型](https://github.com/zmyybc/AlphaNet/releases/download/v0.2.1/alphanet-aqcat25.safetensors)使用 SandboxAQ 的 [AQCat25 数据集](https://huggingface.co/datasets/SandboxAQ/aqcat25-dataset)训练。运行 `alpha-download aqcat25` 下载，仅限[非商业用途](https://creativecommons.org/licenses/by-nc-sa/4.0/)。

MPtrj-sAlex、OMat24 和 OMC25 权重采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，署名后可用于商业用途、改编和再分发。AQCat25 权重采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)，限非商业用途，分享改编版本时须采用相同许可。

[权重许可和署名示例](WEIGHTS_LICENSE.md) · [模型清单](MODEL_CARDS.md)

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

## 单卡大体系加速

对于三维周期、与坐标轴对齐的正交晶胞，可以用 [ASE 分块计算器](inference.md#single-gpu-domain-inference) 或 [LAMMPS 的 fix external 接口](../mliap_lammps.md#large-cells-with-fix-external)。每个原子都用同一套完整的 AlphaNet 模型。当前接口支持四层、176 个隐藏通道、8 个径向基函数的加和势。

- **GPU 建图。** 按空间网格查找截断半径内的邻居，用压缩稀疏行格式存储邻接关系。每个分区只负责一组原子的能量，周围的原子提供消息传递所需的完整邻域。
- **分块求力。** 随着消息传递逐层向中心推进，参与计算的范围逐步缩小。每个原子的能量只计一次。对分区能量求导时，边界外的原子也会受力，所有分区的贡献用 FP64 累加。
- **融合计算。** 将消息生成和聚合放在同一个 GPU 内核中，减少中间张量的读写。默认的 `fp32` 使用单精度网络计算。`balanced` 和 `fast` 把矩阵乘法拆成三次 Tensor Core 运算，用 FP32 累加来近似单精度结果。切换预设前，在相同构型上比较能量、力和应力。
- **控制显存。** 减小 `block` 能降低单次计算的激活内存，但会增加边界处的重复计算。`window` 控制每次从主机送入 GPU 的图分区数。`vram_gib` 为 PyTorch 活跃分配设置软目标。固定调度可启用 CUDA Graph 回放，减少重复启动内核的开销。回放与 `vram_gib` 需分别使用。

### 运行千万原子硅基准

按 [安装指南](installation.md) 和 [LAMMPS 指南](../mliap_lammps.md) 配置 Linux、CUDA 和单进程 LAMMPS。先用本地硅模型在 216 个原子上核对两种预设。下列命令在仓库根目录运行。

```bash
export ALPHANET_CHECKPOINT=weights/alphanet-omat24.safetensors
python scripts/benchmark_domains.py --preset fp32 --repeat 3 --steps 1 --output si-fp32.json
python scripts/benchmark_domains.py --preset fast --repeat 3 --steps 1 --output si-fast.json
```

[OMat24 权重](MODEL_CARDS.md)待发布。确认主机内存和显存预算后，将 `--repeat` 改为 108，金刚石硅超胞包含 10,077,696 个原子。`fast` 会自动选择 5 × 4 × 4 的体心立方空间分区网格。

```bash
python scripts/benchmark_domains.py --preset fast --repeat 108 --steps 3 --output si-10m.json
```

[基准指南](benchmarks.md#single-gpu-molecular-dynamics)说明如何核对初态和末态、记录每步耗时和显存。实际速度取决于 GPU、邻居数、模型配置和预设。

## 计算前的检查

- [验证指南](benchmarks.md)包含逐阶导数、力与应力的差分验证、融合训练梯度、短时恒能动力学和单卡扩展测试。
- [声子与弹性](phonons.md)用于检验势能面的曲率。函数平滑并不能保证给定构型处于局部极小值。
- [CO/Pt(111) 示例](inference.md#co-on-pt111)需要用户提供适用的表面势。使用 AQCat25 时须遵守相应的[非商业许可条件](MODEL_CARDS.md)。
