# 卫星状态感知与多星协同估计软件

本工程用于卫星目标的多模态状态估计、多星协同估计、通信拓扑仿真、鲁棒性测试及结果可视化。软件支持雷达、红外和光学三类量测，可在 Windows 与 Ubuntu 环境中从源码运行，也可以构建为不依赖 Python、Conda 或 Visual Studio Code 的独立程序。

当前软件版本：`0.4.0`。

## 1. 主要功能

- 单观测星多模态目标状态估计；
- 多观测星分布式协同估计；
- 雷达、红外和光学三模态量测生成与可视化；
- CANN 量测处理及目标状态表征；
- 固定拓扑、动态拓扑、通信延迟、丢包和节点失联仿真；
- 模态缺失和节点失联鲁棒性测试；
- P05、P07、R06、R08、P09、F10、F11 等验收测试入口；
- 位置、速度和派生加速度误差统计；
- JSON、CSV、NPZ 和可视化录像结果保存；
- Windows、Ubuntu 独立运行包构建。

## 2. 工程目录

| 目录 | 说明 |
|---|---|
| `adapters/` | 三模态量测适配、原始传感器数据和物理前端 |
| `brain_inspired/` | CANN 及脑启发量测处理模块 |
| `cooperative/` | 多节点协同估计、CI、通信与拓扑处理 |
| `configs/` | 软件默认配置和验收配置 |
| `experiments/` | 仿真、验收测试和可视化启动入口 |
| `interfaces/` | 模块输入输出接口与数据结构 |
| `orbital_core/` | 轨道动力学与状态传播 |
| `pipelines/` | 单星和多星估计流程 |
| `scenarios/` | Walker 星座和双边星群场景 |
| `tracking/` | 目标初始化、关联与滤波 |
| `visualization/` | 设置窗口、回放窗口和结果展示 |
| `packaging/` | Windows、Ubuntu 独立程序构建脚本 |
| `docs/` | 设计、验证和验收相关文档 |

程序运行后会自动创建 `results/`，用于保存仿真、验收测试和可视化数据。精简源码交付包不包含历史运行结果。

## 3. 运行环境

建议环境：

- Python 3.10 或更高版本；
- NumPy、SciPy、Matplotlib；
- PySide6；
- Windows 10/11 或 Ubuntu 22.04 x86_64。

安装基础依赖：

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-visualization.txt
```

需要执行测试时，可额外安装：

```bash
python -m pip install -r requirements-test.txt
```

需要构建独立程序时，可额外安装：

```bash
python -m pip install -r requirements-build.txt
```

## 4. 启动软件

在工程根目录执行：

```bash
python -m experiments.run_v15_visualization_launcher
```

Windows 使用指定 Conda 环境时，可以执行：

```cmd
"D:\Anaconda3\envs\state_estimate\python.exe" -m experiments.run_v15_visualization_launcher
```

Ubuntu 使用 Conda 环境时，可以执行：

```bash
conda activate state_estimate_linux
python -m experiments.run_v15_visualization_launcher
```

## 5. 设置页面

设置页面包含以下主要区域：

- **Constellation**：配置 Walker 星座、我方观测卫星和目标卫星；
- **Simulation dynamics**：配置仿真时长、步长和随机种子；
- **Measurements visibility**：配置启用模态、可见性和模态缺失窗口；
- **Filter integrity**：选择单星估计或多星协同估计架构；
- **Communication topology**：配置通信拓扑、延迟、丢包等参数；
- **CANN output**：配置 CANN 输出与可视化；
- **Acceptance tests**：运行冻结的验收测试配置并查看结果。

自由配置用于功能演示和参数检查。验收测试页面中的配置用于指标测试，同一对照关系中的场景、初始状态、原始量测、噪声、目标集合和评分时段保持一致。

单种子、120 s 全时长模式可用于现场验收。随机种子可在页面中选择，测试报告应同时记录所选种子、配置和输出目录。

## 6. 可视化结果

运行结束后，软件可以打开回放窗口，主要显示：

- 双边星群三维位置；
- 我方观测星到目标星的观测关系；
- 配置拓扑、活动拓扑、正常信息流和延迟信息流；
- 选中目标的真实轨迹和估计轨迹；
- 选中目标误差与全目标群体统计结果；
- 位置、速度和派生加速度误差；
- 雷达、红外和光学原始量测；
- CANN 轨道相位和局部径向/切向活动；
- 估计覆盖率、可见性比例和运行事件。

关闭回放窗口后，可在设置页面选择 **Open recording**，重新打开已有录像目录。

也可以通过命令打开录像：

```bash
python -m experiments.run_v15_visualization_window <录像目录>
```

## 7. 结果文件

主要输出位于 `results/`：

- `summary.json`：测试配置、汇总指标和判定结果；
- `gui_outcome.json`：设置页面显示的最终结果；
- `report.csv` 或其他 CSV：便于人工检查的表格结果；
- `arrays.npz`：轨迹、误差、量测等数组；
- `module_bundle.json`：模块级输出和元数据；
- `recording/`：可视化回放数据；
- 三模态原始数据：光学/红外焦平面图像、雷达距离-多普勒数据及对应量测信息。

NPZ 文件可以使用 NumPy 查看：

```python
import numpy as np

data = np.load("arrays.npz", allow_pickle=False)
print(data.files)
for name in data.files:
    print(name, data[name].shape, data[name].dtype)
```

## 8. 三模态量测距离变化展示

F11 用例用于展示目标距离变化时雷达、红外和光学原始量测的变化过程，不用于评价成像精度。运行后可以逐距离查看三类量测，也可以查看距离变化并列总览。

该用例保存：

- 光学和红外原始图像；
- 雷达复数 IQ 与距离-多普勒功率数据；
- 量测提取结果；
- 物理源参数；
- 仅用于展示的增强图像。

展示增强数据不会送入估计器，滤波使用保存的原始传感器数据及其提取量测。

## 9. 接口与环境检查

执行基础跨平台接口检查：

```bash
python -m examples.run_cross_platform_smoke
```

接口符合性测试和 Ubuntu 环境测试也可以在设置页面的验收测试入口中执行。Postman 或 Packet Sender 可用于人工演示，但自动判定由程序自身完成。

## 10. Windows 独立程序构建

在 PowerShell 中执行：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\packaging\build_windows.ps1 `
  -PythonExe D:\Anaconda3\envs\state_estimate\python.exe
```

构建完成后，交付包位于 `release/`。

## 11. Ubuntu 独立程序构建

建议使用 Ubuntu 22.04 x86_64：

```bash
sudo apt install -y libxcb-cursor0
conda activate state_estimate_linux
python -m pip install -r requirements-build.txt
bash packaging/build_linux.sh
```

构建脚本会生成独立运行目录，执行接口检查和无显示 GUI 检查，最后生成：

```text
release/SatelliteStateEstimation-Ubuntu-x86_64-0.4.0-rc3.tar.gz
```

Windows 和 Ubuntu 安装包必须分别在对应操作系统中构建，不能跨系统直接复用构建结果。

## 12. 离线部署

目标电脑不需要连接 GitHub。可在能够联网的开发机或虚拟机中更新源码并构建，然后通过 U 盘、共享文件夹或局域网复制独立运行包。

Ubuntu 部署示例：

```bash
tar -xzf SatelliteStateEstimation-Ubuntu-x86_64-0.4.0-rc3.tar.gz
cd SatelliteStateEstimation
chmod +x SatelliteStateEstimation
./SatelliteStateEstimation
```

建议同时传递 SHA-256 校验文件，并在目标电脑上执行：

```bash
sha256sum SatelliteStateEstimation-Ubuntu-x86_64-0.4.0-rc3.tar.gz
```

校验值一致表示文件传输完整。

## 13. 使用注意事项

- 请在具有写权限的目录中运行软件；
- 独立运行包必须整体解压，不要只复制主程序；
- 验收测试完成后应保存完整结果目录和对应配置；
- 不要把不同场景、随机种子或评分时段的结果直接作为成对对照；
- 原始数据、展示增强数据和滤波输入在结果文件中分别记录；
- `results/`、`build/` 和 `dist/` 均为本地生成目录，不属于精简源码交付内容。

## 14. 源码版本

使用 Git 仓库时，可通过以下命令记录当前版本：

```bash
git branch --show-current
git rev-parse --short HEAD
git status --short
```

离线源码交付包不包含 `.git/` 历史。需要继续协作开发时，应使用完整 Git 仓库；仅需查看源码、运行或重新构建时，可以使用精简源码包。
