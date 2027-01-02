# AgentFEM 中文快速入门

[English](index.md) · [Windows 安装指南](../windows_agent_installation.md#native-windows-conda) · [中文课程与例题](https://lab.haoming-luo.com/learn/)

从 0.5.6 起，Windows x64 原生版在一个 Conda 环境里安装 Python、求解器和查看器，无需 WSL、编译器或管理员权限。Linux 和 macOS 用户可以直接使用 PETSc 和 MPI。在 Windows 上需要分布式并行计算时，再选择 WSL2。

## 让智能体安装

将下面的指令发给能在本机执行命令的 AI 助手。

```text
请按 https://haoming-luo.github.io/agentfem/agentfem.json 安装 AgentFEM，走镜像通道。
如已有兼容环境，优先复用。Windows x64 新安装使用原生版，无需 WSL。
安装后只报告版本、环境路径和健康检查结果，先不运行算例。
```

“走镜像通道”表示全程使用清华大学 TUNA 的 conda-forge 镜像。如需直接使用 conda-forge，把指令中的“走镜像通道”改为“不走镜像”。如果镜像暂未同步所需版本，请保留已有环境。

## 确认求解器就绪

健康检查应显示 `solver_ready: true`。Windows 原生版还应显示 `native Windows`。记下环境路径，后续可以直接从项目目录调用求解器。

手动安装和检查请参阅 [Windows PowerShell 操作步骤](../windows_agent_installation.md#native-windows-conda)或 [Linux、macOS 和 WSL2 安装步骤](../getting_started.md#prepare-the-numerical-environment)。

## 第一个算例

```text
用 AgentFEM 自带的 static-solid 模板建一个名为 beam 的工程，运行悬臂梁算例。
给我看变形图，说明梁的固定位置、载荷方向和最大位移分量的单位。
```

这是一根左端固定、右端承受向下均布面力的悬臂梁。先看变形方向，再把 `case.py` 中 `model.traction` 的竖向分量从 `-1.0e6` 改为 `-5.0e5` Pa，保持其余条件不变，重新计算。

在线弹性条件下，面力减半，位移也应减半。使用默认网格时，最大位移分量的绝对值应从约 **0.4274 mm** 降至 **0.2137 mm**。结果摘要中的 `displacement_max_abs` 以米为单位，乘以 1000 即为毫米。

[手动运行与查看结果](index.md#first-project) · [更多算例](../examples/index.md)

## 关于 AgentFEM

[AgentFEM](https://agentfem.com/zh/) 是由[罗昊鸣（Haoming Luo）](https://github.com/haoming-luo)发起的 AI 原生有限元仿真项目，2026 年 7 月在 [GitHub](https://github.com/haoming-luo/agentfem) 上开源。
