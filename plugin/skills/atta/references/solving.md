# 参数求解

使用 `atta_module` 调用 `solver`。持久 MCP 会话启用该模块后也可直接调用 `atta_solve`。先用 `atta_model` 构建含 `model.params` 的图，将返回的 `model_id` 填入 `base`，也可直接传入 `spec`。

以下参数用于调整带孔板的孔半径 `r`。把示例 ID 换成实际值。

```json
{
  "action": "call", "module": "solver", "op": "solve",
  "args": {
    "base": "<model_id>",
    "ranges": {"r":[2,6]},
    "targets": {"volume_mm3":[18750,18850]},
    "constraints": {"closed":true,"genus":1},
    "strategy":"auto", "max_evaluations":40
  }
}
```

## 变量、目标和策略

- 用 `ranges` 指定区间，`initial` 指定起点，`free` 和 `fixed` 控制变量。装配参数按 `part.param` 寻址。
- `targets` 接受单值、区间、`{"target":80,"tol":1.5}` 或单边限值。常用指标有 `bbox_x`、`bbox_y`、`bbox_z`、`volume_mm3`、`min_wall_mm`、`genus`、`n_components`。`constraints` 沿用校验语义，例如壁厚是下限。
- `op="sample"` 用于采样，`"solve"` 用于反求。可选择 `lhs`、`rbf`、`slsqp` 或 `cobyla` 等策略。多目标权衡使用 `op="pareto"` 并给出 `objective`。
- 每次评估都会构建几何，先限制变量和预算。装配还可检查 `dof`、`collisions`、`interference_mm3`、`min_clearance_mm` 和 `mate_conflicts`。

## 读结果

找到解时，对 `solution.model_id` 重新调用 `atta_inspect` 检查实际尺寸和判决。如果 `status="infeasible"`，报告最接近的候选、偏差和放宽约束的代价。若耗尽预算，说明当前预算内没有找到可行解。确认最终方案后再用 `atta_deliver`。
