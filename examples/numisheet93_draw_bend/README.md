# NUMISHEET ’93 · 钢板冲压与回弹

打开 `case.py` 就能看到钢材表、板厚、厚度层数、压边力、冲程和卸载设置。材料、板料网格、圆角工具、接触、约束和三个加载步骤均由项目直接定义；改动它们就是另一个模型。默认设置对应基准，单位为 N、mm、MPa。分发包中 `reference/` 是已完成的历史结果，不参与求解。

**准备一次。** 需要带编译工具、PETSc/MUMPS 的 FEniCSx 0.11 环境（推荐 Python 3.11；Windows 用 WSL2）。在该环境中进入解压目录；为避免更改原环境，用独立环境安装随包附带的 #209 开发版：

```sh
python -m venv --system-site-packages ../draw-bend-env
source ../draw-bend-env/bin/activate
python -m pip install --no-index --no-deps --ignore-installed wheels/*.whl
```

已在同一提交环境运行源码示例时，无需上述安装。查看器另需 AgentFEM viewer 依赖。在没有 FEniCSx 的机器上，应先按 AgentFEM 安装指南建立求解环境。

**完整运行：**

```sh
agentfem check
agentfem run --name full
```

冲头前进 70 mm 后卸载：移除工具，将工具最后施加的力逐步降到零，计算板料的自由回弹。使用单进程。历史参考路径约需 1 小时 40 分钟；新公共步骤的整程耗时尚未单独测量。每次运行自动分配新目录。

**先试再续：** 若这是项目的第一次运行，可以改用下面两行。若已有运行，将 `001-trial` 换成本次终端显示的目录。

```sh
agentfem run --name trial -- --until 0.125
agentfem run --name continued -- --resume outputs/001-trial/forming/states/stroke-0.125
```

续跑可再加 `--until 0.25` 做短程验证；不指定终点就完成卸载。每一整毫米以及指定停点保存一次检查点。成形结束后也可从 `stroke-70` 直接做卸载。检查点包含工具位置、三处摩擦历史、位移与五层材料历史。整个项目可以移动路径；改了 `case.py` 或 `steel.csv` 就是另一条路径。旧分发包用原版本继续读取，不要改检查点中的身份标记。

**查看最近一次结果：**

```sh
agentfem inspect
agentfem verify
agentfem-view outputs
```

在查看器中选择运行和 `results.xdmf`。可看节点位移 `U`（mm）、单元中心转角 `UR_CELL`（rad），以及五个厚度层各自的等效塑性应变（单元平均）。层号从负法向侧到正法向侧；各 Gauss 点离中面的距离见 `result.json` 的 `processing.reference_offset`。动画横坐标是加载路径，不是秒。完整卸载后还可在 `forming/` 找到两边缘的轮廓 CSV；短跑只发布已完成的成形状态，不给出回弹角。

[Abaqus 公开案例](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEEXARefMap/simaexa-c-springback.htm) · [原基准的测角方法和独立对照](https://github.com/haoming-luo/agentfem/blob/a90148d3/evidence/contact/numisheet93-signed-release.md)
