# Atta v1.4.0beta（`forma-hands`）交付质量清单

每次交付都应能从 Spec v3 重建模型，并用同一 `model_id` 追溯尺寸、几何判决和产物。支持按 `intent`（`manufacture` | `asset` | `scene` | `concept`）分级验收，截图适合讨论外观，验收依据是 `atta_inspect` 的测量结果和校验回执。

## 1. 准备可重建的模型

- [ ] 用 `atta_module(action="doctor")` 查看依赖和工作区。建模、校验、原生预览和网格导出都可以在没有 Blender 的环境中运行。
- [ ] 单件用 Spec v3 的 `model.kind="graph"`，装配用 `"assembly"`。默认内核没有内置配方。复用设计时通过 `seeds` 模块的 `atta_seed` 搜索、检查参数，再用 `sprout` 实例化或 `eject` 取出规格。只提供四个核心工具的宿主可把以下参数传给 `atta_module`。

```json
{"action":"call","module":"seeds","op":"search","args":{"kind":"part","limit":3}}
```

- [ ] 先用 `atta_model(op="validate", spec=...)` 检查结构，再用 `op="preflight"` 检查引用和构建条件。查看 `data.ok`、`errors[]` 和修正建议。
- [ ] 用 `atta_model(spec=..., quality="draft")` 迭代。记录返回的 `model_id`。修改参数或切换交付精度后，针对最终模型重新校验。

## 2. 以几何证据验收

调用 `atta_inspect(model_id=..., verify=true)`。以下路径均相对于返回值的 `data`。

| 检查 | 单实体应满足的条件 | 证据 |
|---|---|---|
| 闭合、边和绕向 | `closed=true`，边界边、非流形边和绕向不一致的边均为 0 | `facts.closed`、`facts.boundary_edges`、`facts.non_manifold_edges`、`facts.inconsistent_winding_edges` |
| 退化和自交 | 无零面积三角面，检查自交结果及警告 | `verify.checks[]`、`verify.issues[]` |
| 连通性 | 单件通常为 1，多个独立件按设计核对 | `facts.n_components` |
| 拓扑 | 属数与通孔和把手数量相符。例如一块只有一个贯通孔的板应为 1 | `facts.genus` |
| 尺寸和体积 | 包围盒符合图纸，实体体积为正 | `facts.bbox_mm.size`、`facts.volume_mm3` |

装配还要检查零件位置、配合残差、自由度和干涉。需要运动或公差分析时，用 `atta_module` 调用 `assembly` 的 `sweep_motion` 或 `tolerance_stack`，保留相应报告。

## 3. 把尺寸和工艺要求写进检查

下面是一组示例验收窗口。实际数值应来自图纸或已确认的工艺要求。把这些参数连同最终 `model_id` 传给 `atta_inspect`。

```json
{
  "verify": true,
  "level": "strict",
  "wall": true,
  "constraints": {
    "bbox": {"x": [78, 82], "z": [59, 61]},
    "volume_mm3": [40000, 46000],
    "min_wall_mm": 2.5,
    "closed": true,
    "n_components": 1
  }
}
```

- [ ] 核对单位。默认规格使用毫米和角度，内核几何使用米。`facts.bbox_mm.size` 的三个数依次对应 X、Y、Z。
- [ ] 对壁厚设定 `min_wall_mm` 并查看对应检查。低于限值在 `standard` 下会告警，在 `strict` 下会失败。射线采样是近似测量（`exact=false`）。若结果为 `skipped` 或没有可测对面，需另行确认关键截面。
- [ ] 按工艺复核悬垂与支撑、深腔刀具可达性、孔边距和相邻特征间距。对承力区域单独核对局部壁厚与载荷条件。
- [ ] 如需反求参数，可调用 `atta_module(action="call", module="solver", op="solve", args=...)`，提供 `base`、`ranges` 和 `targets`。遇到 `infeasible`，先核对最接近的候选及偏差。对可行解仍需重新测量。

## 4. 形状、边缘与外观

- [ ] 从主尺寸推导比例。用 `perception` 模块的 `perceive` 查看轮廓和截面，核对对称性、装配方向和有意保留的负空间。
- [ ] 禁止在三角网格上做倒角。硬表面用 B-Rep 的 `fillet` 或 `chamfer`，通过面标签和边选择器限定操作范围。检查选边数量、剩余壁厚和孔口尺寸。功能锐边按图纸保留。
- [ ] 有机表面用 `sdf_blend` 或 `sculpt_field` 中的 `smooth_union` 等 SDF 过渡。保护接口，再检查连通性和局部尺寸。
- [ ] 需要图像时使用 `atta_inspect(preview=true, preview_modes=["quad","zebra"])`。`native_numpy` 支持 `quad`、`zebra`、`curvature`、`normal`、`depth`、`matcap`。要求摄影棚渲染或 `.blend` 时再使用可选的 `blender_studio`。

## 5. 判决和交付

| `verify.verdict` | 处理方式 |
|---|---|
| `pass` | 核对所有用户要求均有证据，再交付 |
| `degraded` | 阅读警告并修正。明确接受遗留问题后才设 `allow_degraded=true`，如实报告例外 |
| `fail` | 停止交付，根据 `issues[]` 和 `fix` 修改模型并重测 |

`atta_deliver` 会重新执行 `standard` 校验。若验收用过自定义约束或 `strict`，请另存那次 `atta_inspect` 的回执，随交付清单一起提供。

- [ ] 核对 `status="ok"`。`blocked` 表示判决阻止了导出，`partial` 表示部分格式失败，需查看 `errors[]`。
- [ ] 检查 `manifest_path`、`files[]`、文件大小及 `sha256`。原生网格格式包括 `glb`、`3mf`、`stl` 和 `obj`。工程图使用 `dxf` 或 `svg_drawing`。
- [ ] 需要解析 STEP 时检查 `build123d` 和图操作支持情况。遇到 `brep_unsupported` 时说明缺失的能力，保留原始规格。
- [ ] 最终答复列明 `model_id`、判决及级别、关键尺寸、文件路径和遗留限制。把实测值、近似值和设计假设分开。
