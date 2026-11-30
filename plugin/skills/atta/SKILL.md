---
name: atta
description: Atta 1.3.1beta 白板参数化 CAD 内核与本地 ATTA-SEED v1 种子库（0 内置配方，70 纯几何算子，2D 约束草图，四通道非视觉感知，RBF/SLSQP/NSGA-II 求解，20 副稀疏 SE(3) 装配，随仓 52 个本地验证种子与 14 个工具）。用于从零构建 3D 零件与闭环装配、非视觉自检、检索/萌发/复用本地种子、多目标优化、公差/运动分析与 GLB/OBJ/STL/STEP/DXF/SVG 交付。
---

# Atta 1.3.1beta — 白板怪物内核与本地种子库

单位：公开参数/约束/探针一律 **mm + deg**；内核和 Blender 场景是**米**（转换只在边界发生，参数里永远不要做米制换算）。
坐标：`+Z` 向上，`+X` 向右，`+Y` 向后。回转体轴线默认 `+Z`，底面落在 `z=0`。

## 核心工作流（14 个工具）

1. **先 `atta_doctor`**：首次会话确认 `version == "1.3.1beta"` 且 `ok == true`。
2. **白板优先 + 按需调种子**：
   - 内核默认 0 内置配方（`recipes == []`），鼓励直接写 Spec v3 `kind: "graph"` 或 `kind: "assembly"`；
   - 需要经典基础件或复用特征时，调 `atta_seed(op="search", query=..., symmetry=..., cavity=..., similar_to=...)` 检索随仓 **52 个本地种子**（含全部 46 个旧版配方转化 + 4 个 `macro` 基因 + 2 个 SE(3) 装配，两阶段仅返回精简卡片）；
   - 直接用：`atta_seed(op="sprout", seed=..., params=..., build=true)`；魔改：`atta_seed(op="eject", seed=...)`；白板图内原位复用宏：在 `graph.macros` 中写 `{"$seed": "macro.mounting_boss"}`；沉淀新作品：`atta_seed(op="distill", ...)` 过统一四关 `seed_gate` 存入本地工作区种子库。
3. **先查算子再建模**：调 `atta_catalog` 查看全部 70 算子与 20 装配副；善用 `vars`、`when`、`repeat`、`macros`、`$expr` 曲线函数，以及 `extrude`/`revolve`/`sweep` 原生支持的 `args.sketch` 2D 约束草图（可先调 `atta_spec(op="sketch")` 预解 DOF 与冲突归因）。
4. **四通道非视觉感知自检**：建完后优先调用 `atta_describe(model_id=..., perceive=True, channels="all", braille=True)` 检查 SEM 边缘、X-Ray 壁厚/穿层、BVH 雷达对称/空腔声呐、三轴 Reeb 信息素骨架瓶颈与装配声呐干涉，不要盲目靠渲染图猜尺寸。
5. **多目标参数优化**：调用 `atta_variant(spec=..., ranges=..., targets=..., objective=..., strategy="auto|surrogate|slsqp|nsga2")`，支持直接对白板 `graph` 及四通道感知指标求解。
6. **高级 SE(3) 装配分析**：调用 `atta_assembly(op="mass_properties|sweep_motion|tolerance_stack|seat_contact|resolve_collisions", ...)`，修复结果可 `commit=true` 落盘为新 `model_id`。
7. **三态验收与交付**：以 `atta_verify` 的 `verdict == "pass"` 为准，交付走 `atta_deliver`（GLB/OBJ/STL/BLEND/STEP/DXF/SVG）。
