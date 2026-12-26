# 卫星目标协同估计算法交付包说明

## 1. 交付包用途

本交付包读取甲方提供的红蓝双方J2000轨道状态与侦测事件，生成三模态仿真
观测，并执行目标初始化、状态滤波、协同估计和类脑状态计算。

目标真值只用于仿真光学、红外、雷达观测图片及计算估计误差，不作为滤波器
输入。算法侧使用带噪量测完成状态估计。

本包采用文件调用方式，不包含UDP或HTTP通信服务。甲方负责写入输入文件、启动
脚本并在进程成功退出后读取输出文件。

## 2. 目录说明

```text
PartyAOrbitalEstimator-Delivery/
├─ input/
│  ├─ input.json                 固定输入文件
│  └─ README.txt                 输入目录简要说明
├─ output/                       固定输出目录，运行后直接生成结果
├─ adapters/                     三模态传感器及图片生成
├─ brain_inspired/               类脑状态计算
├─ cooperative/                  协同拓扑与信息处理
├─ experiments/                  当前运行所需的多目标前端与身份评估
├─ interfaces/                   甲方输入解析、输出生成和固定目录启动逻辑
├─ orbital_core/                 轨道动力学和滤波基础模块
├─ pipelines/                    估计流水线
├─ scenarios/                    场景数据结构
├─ tracking/                     多目标初始化、关联、滤波和航迹管理
├─ requirements-party-a-runtime.txt
├─ run_party_a.sh                Ubuntu启动脚本
├─ run_party_a.bat               Windows启动脚本
└─ run_party_a_fixed.py          Python启动入口
```

目录中的Python源码均为当前算法实际运行依赖，不包含测试、验收、打包或GUI开发
文件。

## 3. 运行环境

建议使用Python 3.10，并安装以下依赖：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-party-a-runtime.txt
```

Windows激活虚拟环境：

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements-party-a-runtime.txt
```

## 4. 输入文件

输入路径固定为：

```text
input/input.json
```

每次调用前，甲方使用新的完整JSON替换该文件。输入采用UTF-8编码，坐标系为
J2000，状态顺序为 `[x,y,z,vx,vy,vz]`，位置单位为米，速度单位为米每秒。

## 5. 调用方式

Ubuntu：

```bash
bash run_party_a.sh
```

Windows：

```bat
run_party_a.bat
```

Java调用Ubuntu示例：

```java
ProcessBuilder builder = new ProcessBuilder(
    "bash", "/opt/party_a_algorithm/run_party_a.sh"
);
Process process = builder.start();
int exitCode = process.waitFor();
```

退出码为 `0` 表示计算完成；非零表示输入校验、环境或算法执行失败。

## 6. 输出文件

结果直接写入固定目录：

```text
output/
├─ estimated_trajectory.json     状态估计轨迹
├─ display_telemetry.json        误差、类脑状态、量测及图片路径
├─ summary.json                  本次运行摘要和算法诊断
├─ input_snapshot.json           本次算法实际读取的输入快照
└─ display_images/               光学、红外和雷达展示图片
```

`display_telemetry.json` 保留原展示遥测的顶层字段和逐帧字段。每个帧对象新增
`observationGroups`，其中包含三模态量测、协方差、有效标志和 `imagePath`，
不再保存原始 17×17 数值矩阵。
原量测文件的顶层协议信息保存在 `measurementMetadata` 中。因此不再单独生成
`measurement_observations.json`。

`imagePath` 是相对于 `output/` 的路径，例如：

```text
display_images/frame_000000/obs_90001_target_70001_infrared.png
```

场景全程无侦测事件时仍生成合法输出，`summary.json` 中的算法状态为
`NO_OBSERVATIONS`。

## 7. 重复调用和异常处理

算法先在临时目录完成全部计算，成功后再整体替换 `output/`，因此甲方不会读到
半成品。新一次调用成功后，上一批输出被替换；如需长期保存，应在再次调用前复制
`output/`。如果新一次调用失败，上一批成功输出保持不变，错误堆栈写入包根目录的
`party_a_last_error.log`。

同一交付目录不允许并发调用。启动时会创建 `.party_a_run.lock`，进程正常退出后
自动删除。

## 8. 建议读取顺序

1. 等待启动进程退出；
2. 检查退出码是否为 `0`；
3. 读取 `output/summary.json`；
4. 确认 `algorithm.status` 为 `COMPLETED` 或 `NO_OBSERVATIONS`；
5. 再读取轨迹、展示遥测及图片。
