# NUMISHEET ’93 · 钢板冲压与回弹

打开 `case.py` 就能看到钢材表、板厚、厚度层数、压边力和冲程。项目描述四个阶段：模具就位、施加压边力、冲压、卸载回弹。单位为 N、mm、MPa。ZIP 里只有项目说明、`agentfem.toml`、`case.py` 和 `steel.csv`，运行时才生成结果。

**准备一次。** 在已安装 #209 梁壳功能的 AgentFEM 环境中，进入解压目录即可运行。已发布的 0.5.2 没有这些壳步骤。如果已有 FEniCSx 0.11、PETSc/MUMPS 和编译工具，可在其环境中另建一个环境，从已验证的提交安装，不覆盖原环境：

```sh
python -m venv --system-site-packages ../draw-bend-env
source ../draw-bend-env/bin/activate
python -m pip install --no-deps --ignore-installed "agentfem @ https://github.com/haoming-luo/agentfem/archive/a20c4e3bb39b0ab23054a50852c7e655521ddd68.tar.gz"
```

若拿到与当前系统和 Python 匹配的开发版 wheel，可把最后一行的网址参数换成该 wheel 的本地路径。查看器另需 AgentFEM viewer 依赖。没有求解环境时先按 [AgentFEM 安装指南](https://github.com/haoming-luo/agentfem/blob/0b6c703b/INSTALL.md) 建立环境，Windows 走 WSL2。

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
