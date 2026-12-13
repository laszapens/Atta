# 装配与配合

单件用 Spec v3 的 `graph`。需要相对定位、运动或装配校验时，在 `atta_model.spec` 中使用 `kind="assembly"`，为各零件保留独立 ID。

## 示例

```json
{
  "schema": "atta.spec/v3",
  "name": "pin_on_plate",
  "model": {
    "kind": "assembly",
    "parts": [
      {"id":"plate","fixed":true,"graph":{"features":[
        {"id":"plate","op":"box","args":{"size":[80,60,10],"center":[40,30,5]}}
      ]}},
      {"id":"pin","graph":{"features":[
        {"id":"pin","op":"cylinder","args":{"radius":5,"height":30,"center":[40,30,25]}}
      ]}}
    ],
    "mates": [
      {"id":"m1","type":"concentric","a":"plate","b":"pin",
       "port_a":"axis_z","port_b":"axis_z","offset_mm":20}
    ],
    "solver": {"max_nfev":200,"tolerance_mm":0.01}
  }
}
```

`a` 和 `b` 引用零件，`port_a` 和 `port_b` 指定端口。示例使用包围盒轴。实际装配可在每个零件的 `ports` 内声明 `name`、`origin_mm`、`axis` 和 `x_axis`，用真实接口确定基准。

## 20 种配合

- 几何约束包括 `coincident`、`concentric`、`axis`、`plane`、`distance`、`angle`、`tangent`、`parallel`、`perpendicular`、`point_on_plane`。
- 连接和运动约束包括 `lock`、`insert`、`gear`、`hinge`、`slider`、`ball_joint`、`cylindrical`、`slot`、`screw`、`rack_pinion`。

## 检查

`atta_inspect` 返回装配信息和校验回执。核对各零件闭合性、配合残差 `residual_mm`、自由度 `assembly.dof.dof`、冲突和干涉。示例中的销轴可自由旋转，预期保留一个自由度。对有意保留的运动，按设计行程检查碰撞。

把以下参数传给 `atta_module` 可读取分析方法。`assembly` 支持 `mass_properties`、`sweep_motion`、`tolerance_stack`、`seat_contact` 和 `resolve_collisions` 等操作。

```json
{"action":"skill","module":"assembly"}
```

用 `atta_deliver` 导出。核对 GLB 的零件名及装配位置。需要 STEP 时还须检查每个零件是否有解析表示，确认导出报告没有遗漏零件。
