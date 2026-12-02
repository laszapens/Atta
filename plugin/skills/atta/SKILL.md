---
name: atta
description: Atta 1.3.2beta (sculpt-prism) 白板参数化 CAD 与曲面雕刻内核（0 内置配方，77 纯几何算子，真四边半锐化 SubD、样条自由曲面、方案 4 局部 ROI 稀疏窄带 SDF 雕刻 + 保棱 Dual Contouring、STM 贴面探针 / 激光曲率梳 / 50ms 无头泥塑与斑马纹、2.5D 表面雕刻画布、四通道非视觉感知、20 副 SE(3) 装配、统一四边资产与 Blender OpenVDB/QuadriFlow 回流验收）。
---

# Atta 1.3.2beta (`sculpt-prism`) 白板与曲面雕刻工作流

单位：公开参数/约束/探针/雕刻指令一律 **mm + deg**；内核和 Blender 场景是**米**（转换只在边界发生，参数里不要做米制换算）。
坐标：`+Z` 向上，`+X` 向右，`+Y` 向后。回转体轴线默认 `+Z`，底面落在 `z=0`。

1. **先自检再建模**：首次会话先跑 `atta_doctor`，确认 `version == "1.3.2beta"` 且 `ok == true`。
2. **无内置配方**：本内核刻意清空了所有内置配方与预设（`recipes == []`）。始终直接编写 `kind: "graph"` 或 `kind: "assembly"` 的 Spec v3 文档。
3. **先查算子再建模**：首次会话调 `atta_catalog` 查看全部 **77 个纯几何算子**、20 种装配约束副与 `sketch_2d` 21 种 2D 约束；新增曲面与雕刻算子包括：`subd_cage`（真 Quad 控制笼 + DeRose 半锐化折痕）、`loft_spline`（纵向样条放样 + 3D 导向轨）、`curve_network`（2D 三视图蓝图曲线 → 3D 光滑曲面/壳）、`stitch_patches`（多片 NURBS 缝合 + G1 检测）、`sculpt_field`（方案 4 局部 ROI 稀疏 SDF 雕刻）、`canvas_sculpt`（2.5D STM 画布回投）、`surface_displace`（自适应局部程序化微雕）。
4. **宏观四通道 + 微距物理仪器双感知闭环**：
   - 宏观几何与装配体检：优先调用 `atta_describe(model_id=..., perceive=True, channels="all", braille=True)` 检查 SEM/X-Ray/雷达/Reeb 骨架。
   - 曲面顺滑度与精细雕刻体检：调用 `atta_sculpt(op="micro_scan", model_id=..., channels="all")` 运行 **STM 贴面针尖显微镜**（无畸变测准刻槽/浮雕毫米残差）、**3D 激光断面曲率梳**（定量 `fairness_score` 与 G1/G2 断层检测）及 **50ms 纯无头光学扫描仪**（MatCap 泥塑 + Zebra 斑马纹 PNG 自动流式回传多模态视觉）。
5. **方案 4 局部精雕与 2.5D 表面画布（带接口冻结保护与语义权重扩散）**：
   - 粗模定好骨架与接口后，调用 `atta_sculpt(op="sculpt", model_id=..., ops=[...], roi_bbox_mm=..., freeze_ports=[...], base_tag="body", post_smooth_iters=2, commit=True, optical=True)` 在窄带稀疏 SDF 中做 `smooth_union`/`curve_carve`/`clay_blob`/`pinch_crease`/`local_smooth`/`procedural_micro`/`relief_2d` 雕刻并通过 Hermite QEF Dual Contouring 保棱提取（默认启用保特征纯切向光顺 + 单元格安全内缩消除体素阶梯纹与细槽自交；任意 op 可带 `tag`/`label`，`smooth_union` 会沿熔合圆角平滑扩散 `[0..1]` 语义顶点权重并输出 `face_tags` / OBJ `g` 分组）。
   - 需要精细浮雕/面板缝/纹理时，走 `atta_sculpt(op="canvas_export")` 展平弯曲局部为 2D 毫米画布（标出红色端口禁区），再用 `atta_sculpt(op="canvas_apply", strokes=[...] | heightmap=..., vdm=...)` 投回 3D。
6. **真四边生产资产与标尺回流验收**：调用 `atta_sculpt(op="quad_asset", model_id=..., backend="auto"|"native"|"blender", freeze_ports=[...])` 输出保留真实四边形、折痕权重、端口顶点权重、语义材质顶点组（OpenVDB/QuadriFlow 后经 BVH 重心插值自动继承到 `.blend` Vertex Groups 与 `QuadMesh.weights`）与 UV 的 `.obj`/`.glb`/`.blend` 资产，自动执行回流标尺验收（3D Hausdorff/Chamfer/IoU + 端口漂移守卫 + 水密校验）。
7. **三态验收与交付**：以 `atta_verify` 的 `verdict == "pass"` 为准，交付走 `atta_deliver`。
8. **参数优化、高级装配与本地种子库**：继续支持 `atta_variant`（RBF/SLSQP/NSGA-II）、`atta_assembly`（20 副 SE(3) 运动扫掠/公差堆栈/碰撞修复）与 `atta_seed`（本地 52 认证种子与 `$seed` 宏复用）。
9. **复杂装配直连 Python SDK**：当构建超复杂多部件装配体、直接通过脚本导入 `atta` 时，请查阅 `docs/PYTHON_SDK.md`（速查内部米制 API 签名、`mesh.is_watertight` / `topology()["closed"]`、`sculpt` 全部笔刷字段、`tag` 语义权重扩散与 `atta.blender.runtime.refine_quad`）。
