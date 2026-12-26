# 甲方双阵营单向观测批处理接口

## 固定目录启动方式（推荐交付方式）

部署目录中的固定路径为：

```text
input/input.json                  甲方输入
output/estimated_trajectory.json 状态估计轨迹
output/display_telemetry.json    遥测、量测、类脑数据和图片路径
output/summary.json              运行摘要
output/display_images/           三模态展示图片
```

Ubuntu调用 `bash run_party_a.sh`，Windows调用 `run_party_a.bat`。脚本从自身
所在目录解析输入输出路径，不依赖Java进程的当前工作目录。也可以设置
`PYTHON_EXE` 指定Python解释器；未设置时优先使用部署根目录的 `.venv`。

启动器首先把 `input/input.json` 复制为本次运行的 `input_snapshot.json`，算法
只读取该快照，避免甲方在计算期间更新输入造成前后帧混用。全部JSON和图片先写入
临时目录；成功后才整体替换 `output/`。失败不会破坏上一次成功结果。

同一部署目录只允许一个计算进程。并发调用会因
`.party_a_run.lock` 存在而返回非零退出码。进程正常或异常退出都会清理锁；
只有操作系统强制终止时可能残留，确认没有算法进程后才可人工删除。

运行依赖见 `requirements-party-a-runtime.txt`：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-party-a-runtime.txt
bash run_party_a.sh
```

## 调用方式

甲方 Java 程序可以通过子进程启动当前命令：

```powershell
python -m examples.run_party_a_batch_estimation `
  "C:\input\scene.json" `
  --output "C:\output\run-001" `
  --scene-id "run-001" `
  --topology ring `
  --seed 0 `
  --image-size 17 `
  --image-output-stride 60
```

命令成功时退出码为 `0`，并在标准输出打印 `PARTY-A-BATCH-1.0`
摘要 JSON。输入校验或算法执行失败时返回非零退出码，并在标准错误中给出原因。

输出目录必须是新目录，或者不包含本接口的输出文件；程序不会覆盖已有结果。

## 已确认的输入语义

- 顶层必须各有一个 `type=red` 和 `type=blue` 对象。
- `info` 按北京时间、1 s 间隔严格递增，红蓝帧的时间必须逐帧一致。
- `sats` 是完整快照，状态顺序为 `[x,y,z,vx,vy,vz]`。
- 坐标系为 J2000，位置单位为 m，速度单位为 m/s。
- 卫星 ID 在红蓝双方全局唯一，并在 `sats`、`myId`、`enemyId` 中统一。
- `myId` 和 `enemyId` 相对所属阵营解释：红方的 `myId` 是红方卫星，
  蓝方的 `myId` 是蓝方卫星。
- 程序根据非空事件所在阵营自动选择 `RED_OBSERVES_BLUE` 或
  `BLUE_OBSERVES_RED`。同一个文件当前只允许运行一个估计方向；若红蓝双方事件
  同时非空，会拒绝输入，避免把两套航迹混写到同一个输出。
- `myId` 或 `enemyId` 无观测时两者均写空数组。两个数组均非空时，
  当前按 `myId × enemyId` 生成观测对；典型场景为多个 `myId` 对一个
  `enemyId`。
- 每帧 `sats` 仍是该时刻的完整快照，但阵营卫星名单允许随时间变化。若估计窗口
  内发生阵营转移，当前方向的敌方航迹在转移前一帧结束；例如目标由蓝方转入红方
  后，不再继续作为蓝方目标输出或评分。
- 甲方可以提供全程完整轨道状态，只在实际有观测的若干时间段填写红方事件数组。
  无观测帧写 `"myId":[], "enemyId":[]`；算法在已有航迹时执行预测/滑行，
  后续恢复观测后继续进行关联和滤波更新。
- 轨迹文件输出系统航迹管理器的公共目标后验，而不是绑定某一颗固定红方卫星的
  局部视图；因此观测星轮换时不会因为代表节点变化而错误清空系统轨迹。
- 支持严格 JSON，也兼容甲方示例中的 `//` 行注释；正式交换建议使用 UTF-8
  严格 JSON。
- 若红蓝事件全程为空，程序不启动量测仿真和估计算法；`summary.json` 标记
  `NO_OBSERVATIONS`，其他输出保持合法 JSON，但结果数组为空。

## 真值隔离

蓝方 `sats` 状态只用于：

1. 生成雷达、红外、光学原始量测图；
2. 生成带噪量测；
3. 在算法结束后计算状态估计误差。

进入目标无标签跟踪器前会移除目标真实 ID。滤波器、关联器、类脑量测预处理和
协同共识均不直接读取蓝方真值状态。

## 输出文件

| 文件 | 内容 |
|---|---|
| `estimated_trajectory.json` | 兼容旧版 `TRAJECTORY-2.0` 的蓝方目标估计轨迹 |
| `display_telemetry.json` | 原误差和类脑字段，并合入三模态量测及展示图片路径 |
| `display_images/` | Tango-like卫星模型光学/红外和雷达展示PNG |
| `summary.json` | 运行方向、场景规模、告警、算法诊断和输出路径 |

类脑方向采用现行绝对轨道相位：

```json
{
  "directionPhaseType": "ABSOLUTE_ARGUMENT_OF_LATITUDE",
  "directionZeroReference": "ASCENDING_NODE"
}
```

输出保留三模态量测值、协方差和有效标志，不再写入原始 17×17 数值矩阵；同时
默认生成展示PNG。光学和红外PNG为256×256，雷达PNG为129×129，采用公开尺寸
构造的Tango-like简化模型（主机体、太阳能板、附属件、材料和雷达散射点）。
这些PNG属于展示层，字段固定标记为
`PRESENTATION_ONLY_NOT_FILTER_INPUT`，不会反馈给滤波器。若部署环境只安装数值
依赖，可使用 `--no-display-images` 关闭PNG生成。

`display_telemetry.json` 每帧新增 `observationGroups`；其中每个
`modalities[]` 条目均包含稳定字段 `imagePath`。生成展示图
时该字段是相对于输出目录的PNG路径；关闭展示图或该帧被图片抽样跳过时为
`null`。为兼容已生成数据，原有 `displayImage` 字段在图片存在时继续保留。

`--image-output-stride N` 只控制展示PNG每隔多少个估计帧保存
一次；三模态量测生成、滤波、协同估计和类脑预处理仍逐帧执行。长场景建议设置为
`60` 或 `120`，避免合并后的 `display_telemetry.json` 和PNG数量过大。

## 初始化阶段

当前算法从无目标身份量测执行初轨确定。甲方接口使用雷达距离与多模态视线的
直接短弧初值，并使用J2动力学把速度修正到首帧历元；该过程不读取目标真值身份或
真值状态。前几帧可能没有可输出的有效目标轨迹，
此时 `satelliteList` 和 `cannBySatellite` 可以为空；初始化完成后开始持续输出估计。
