# 甲方卫星目标估计程序

## 固定目录源码调用

源码交付方式下，输入固定为 `input/input.json`。执行Ubuntu的
`bash run_party_a.sh` 或Windows的 `run_party_a.bat`，结果直接写入 `output/`。
失败调用不会覆盖最近一次成功结果。环境依赖见
`requirements-party-a-runtime.txt`。

本目录可独立运行，不要求安装Python、Conda或开发工具。Java程序只需启动
Windows下的 `PartyAOrbitalEstimator.exe` 或Ubuntu下的
`PartyAOrbitalEstimator`，等待退出码并读取输出目录。程序包不可跨操作系统
混用，Ubuntu程序必须在Ubuntu x86_64环境构建。

## 调用示例

```powershell
.\PartyAOrbitalEstimator.exe `
  "C:\input\scene.json" `
  --output "C:\output\run-001" `
  --scene-id "run-001" `
  --topology ring `
  --seed 0 `
  --image-size 17 `
  --image-output-stride 60
```

Ubuntu调用方式：

```bash
chmod +x ./PartyAOrbitalEstimator
./PartyAOrbitalEstimator \
  /data/input/scene.json \
  --output /data/output/run-001 \
  --scene-id run-001 \
  --topology ring \
  --seed 0 \
  --image-size 17 \
  --image-output-stride 60
```

## Ubuntu构建

必须在Ubuntu x86_64机器或容器内构建，Windows不能直接生成Linux可执行文件：

```bash
python3 -m venv .venv-party-a-build
source .venv-party-a-build/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-party-a-build.txt
bash packaging/build_party_a_linux.sh
```

构建脚本会运行带图片的冒烟测试，并生成：

```text
release/PartyAOrbitalEstimator-Ubuntu-x86_64-1.0.0-rc1.tar.gz
release/PartyAOrbitalEstimator-Ubuntu-x86_64-1.0.0-rc1.tar.gz.sha256
```

## Windows精简构建

不要直接使用包含Intel MKL的Anaconda环境打包，否则会额外携带数百MB动态库。
在源码根目录使用普通CPython 3.10创建隔离环境：

```powershell
py -3.10 -m venv build\venv_party_a_package
.\build\venv_party_a_package\Scripts\python.exe -m pip install --upgrade pip
.\build\venv_party_a_package\Scripts\python.exe -m pip install `
  -r requirements-party-a-build.txt
powershell -ExecutionPolicy Bypass -File packaging\build_party_a_windows.ps1 `
  -PythonExe .\build\venv_party_a_package\Scripts\python.exe
```

构建脚本默认检查产物中是否存在MKL动态库，发现后会拒绝归档，防止精简包
意外退化。确实需要保留MKL时才使用 `-AllowMkl`。

不需要展示PNG时增加 `--no-display-images`。成功退出码为 `0`；输入或算法
错误返回非零退出码，并在控制台输出错误信息。输出目录不得包含同名结果文件，
程序不会覆盖已有正式结果。

## 输出

- `estimated_trajectory.json`：状态估计轨迹；
- `display_telemetry.json`：估计误差、类脑数据、三模态量测和展示图片路径；
- `display_images/`：光学、红外、雷达展示PNG；
- `summary.json`：运行状态、方向、规模和算法诊断。

Java应在进程退出码为 `0` 后读取 `summary.json`，并确认
`algorithm.status` 为 `COMPLETED` 或 `NO_OBSERVATIONS`。完整Java示例位于
`java_example/PartyAEstimatorClient.java`。

`VERSION.txt` 记录版本、源码提交、工作区是否包含未提交修改以及构建时间。
交付时应同时提供与该二进制包对应的源码压缩包。

运行机的glibc版本不能低于构建机。若需要兼容多个Ubuntu版本，应在计划支持的
最老Ubuntu版本上构建并分别在目标版本上验证。正式交付包当前面向Ubuntu
x86_64，不包含ARM64版本。
