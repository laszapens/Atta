# Spec v3 参考

将完整对象放入 `atta_model` 的 `spec`。默认单位为毫米和角度，+Z 向上。单件用 `graph`，多件定位用 [`assembly`](assembly.md)。

```json
{
  "schema":"atta.spec/v3", "name":"plate",
  "model":{
    "kind":"graph", "units":"mm", "output":"cut",
    "params":{"r":4},
    "features":[
      {"id":"plate","op":"box","args":{"size":[60,40,8],"center":[0,0,4]}},
      {"id":"bore","op":"cylinder","args":{"radius":{"$param":"r"},"height":12,"center":[0,0,4]}},
      {"id":"cut","op":"difference","inputs":["plate","bore"]}
    ]
  },
  "constraints":{"genus":1,"n_components":1}
}
```

`features[].id` 在图中唯一。`inputs` 指向依赖节点。`output` 指定结果，省略时默认取最后一个节点。用 `{"$param":"r"}` 引用参数，使用 `{"$expr":"r * 2"}` 表示受限算术。

## 常用操作

| 类别 | 操作示例 |
|---|---|
| 实体 | `box`、`cylinder`、`sphere`、`cone`、`torus`、`polyhedron` |
| 轮廓与曲面 | `extrude`、`revolve`、`loft_spline`、`curve_network`、`sweep`、`nurbs_surface` |
| 布尔与变换 | `union`、`difference`、`intersection`、`mirror`、`pattern_linear`、`pattern_polar` |
| 精确边缘 | B-Rep `fillet`、`chamfer`。需要支持上游图操作的 CAD 后端 |
| 有机建模 | `sdf_blend`、`sculpt_field`、`subd_cage`、`canvas_sculpt` |
| 工程与生成 | `hole`、`rib`、`boss`、`shape_grammar`、`lsystem` |

`revolve` 的 `profile_rz` 使用半径和高度。`extrude` 与 `revolve` 可使用带标记的轮廓段或约束草图。圆角的 `args.radius` 和倒角的 `args.length` 都是长度。把选择器放在 `args.edges`，例如 `{"parallel":"z","expect_count":4}`。可用 `on_face`、`common_edge_of`、`from_feature`、`concave`、`convex`、`length_min`、`length_max` 或 `exclude` 缩小范围。用 `not_on_face` 保护一个或多个面标签。

## 建模流程

1. `op="validate"` 做结构校验，`"preflight"` 查引用与构建风险。查看 `data.ok` 和错误路径。
2. `"propose"` 显示假设，`"compile"` 生成编译结果，`"sketch"` 单独求解草图。
3. `"build"` 构建并返回 `model_id`。传 `model_id` 与 `patches` 可重建修改后的模型。`"patch"` 只生成修改后的规格和差异。
4. 用 `atta_inspect` 校验最终版本，再调用 `atta_deliver`。

需要复用设计时，通过 `atta_module` 访问 `seeds` 模块的 `search`、`inspect`、`sprout` 和 `eject` 操作。
