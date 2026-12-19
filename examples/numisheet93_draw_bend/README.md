# NUMISHEET ’93 · 钢板冲压与回弹

打开 `case.py` 就能看到钢材表、板厚、厚度层数、压边力和冲程。项目描述四个阶段：模具就位、施加压边力、冲压、卸载回弹。单位为 N、mm、MPa。ZIP 里只有项目说明、`agentfem.toml`、`case.py` 和 `steel.csv`，运行时才生成结果。

**怎样读这个模型。** 三件模具共用钢板接触属性，运动和受力分别指定。板厚的一半已计入法向定律的间隙，接触面偏移取零。压边板先按位移就位，再从实际反力逐渐加载到 175 N。冲压期间保持压边力，卸载时移除模具，将上一收敛状态的接触面力逐步降至零。固定增量阶段的坐标表示加载进度，不能当作秒。

**材料表。** `steel.csv` 按列名读取无量纲塑性应变 `plastic_strain` 和屈服应力 `yield_stress_MPa`。允许调整列序和增加备注列。平台不自动换算单位或重排数据，Hill48 模型要求塑性应变从零严格递增，屈服应力为正且不下降。

**选择网格。** 默认保留三角壳基准。使用 0.5.5 Track B 的四节点壳时，在 `case.py` 中只改一行：

```python
cell_type, nx = "quadrilateral", 350
```

冲压方向间距为 0.5 mm，宽度方向一个单元。两种网格使用相同的材料、工具、五层积分、冲程和卸载流程。两边各取 351 个固定材料位置比较轮廓。网格记录在 `result.json` 的 `metadata.sheet_mesh`。换网格请从零开始；续跑时沿用原项目文件。

**运行环境。** 用与项目匹配的 AgentFEM 版本，单进程运行。已有 FEniCSx 0.11、PETSc/MUMPS 和编译工具时，可从仓库根目录安装：

```sh
python -m venv --system-site-packages ../draw-bend-env
source ../draw-bend-env/bin/activate
python -m pip install --no-deps --ignore-installed .
agentfem doctor
cd examples/numisheet93_draw_bend
```

**完整运行：**

```sh
agentfem check
agentfem run --name full
```

冲头前进 70 mm 后卸载。移除工具，将工具最后施加的力逐步降到零，计算板料的自由回弹。使用单进程，每次运行自动分配新目录。[已测试的原生加速构建](https://github.com/haoming-luo/agentfem/blob/e949722d6d05c974c7547cb97559eb9b6ab6d7a7/docs/reference/core_audit_054.md)在一台 Apple 芯片 Mac 上用时约 3 分 10 秒，含首次编译和结果写出。其他机器和未启用原生加速的安装用时不同。

**先试再续：** 若这是项目的第一次运行，可以改用下面两行。若已有运行，将 `001-trial` 换成本次终端显示的目录。

```sh
agentfem run --name trial -- --until 0.125
agentfem run --name continued -- --resume outputs/001-trial/forming/states/stroke-0.125
```

续跑可再加 `--until 0.25` 做短程验证；不指定终点就完成卸载。每一整毫米以及指定停点保存一次检查点。成形结束后也可从 `stroke-70` 直接做卸载。检查点包含工具位置、三处摩擦历史、位移与五层材料历史。整个项目可以移动路径。改了 `case.py` 或 `steel.csv` 就是另一条路径。旧分发包用原版本继续读取，不要改检查点中的身份标记。

把 `0.125` 改为 `35`，并把目录改为 `stroke-35`，即可从半程续跑。续跑目录的第一帧是恢复点；与前段核对时只算一次。冲头功是累计值，两段末值不能相加。

**查看最近一次结果：**

```sh
agentfem inspect
agentfem verify
agentfem-view outputs
```

在查看器中选择运行和 `results.xdmf`。可看节点位移 `U`（mm）、单元中心转角 `UR_CELL`（rad），以及五个厚度层各自的等效塑性应变（单元平均）。层号从负法向侧到正法向侧；各 Gauss 点离中面的距离见 `result.json` 的 `processing.reference_offset`。动画横坐标是加载路径，不是秒。完整卸载后还可在 `forming/` 找到两边缘的轮廓 CSV；短跑只发布已完成的成形状态，不给出回弹角。

[Abaqus 公开案例](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEEXARefMap/simaexa-c-springback.htm) · [原基准的测角方法和独立对照](https://github.com/haoming-luo/agentfem/blob/a90148d3/evidence/contact/numisheet93-signed-release.md)


**回弹测量。** 卸载后查看 `result.json` 的 `metadata.released_profile`。两条边分别报告侧壁角、曲率半径及沿材料坐标递增方向的外翼缘有符号角。翼缘主测量窗口为 130–165 mm，复核窗口为 135–160 mm。对照区间为 −23° 至 −9°，仅用于这两条边、两个窗口的翼缘角。侧壁角和曲率半径单独报告。修改几何或材料后需重新核对基准适用性。短程运行不评价回弹。

加载历程用增量计数。就位占一个增量，压紧占 16 个增量，随后每增量冲压 0.125 mm。冲程按本阶段起点计算，修改压紧步数时，输出站点仍按冲程选取。峰值续算仅恢复接触状态并卸载，无额外冲压增量。
