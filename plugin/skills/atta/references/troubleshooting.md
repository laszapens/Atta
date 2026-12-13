# DSH 排错

外层 `ok` 表示工具调用是否成功。失败时检查 `error.code`、`error.path`、`error.details` 和 `error.fix`。成功时仍需看 `data.ok`、`data.status`、`data.verify.verdict` 以及 `warnings`。

| 症状 | 排查方法 |
|---|---|
| 只有 `atta_plugin_status` | 查看宿主包解析记录，检查 DSH 版本和重复安装 |
| `python_missing` | 确认 `config.python` 或 `ATTA_PYTHON` 指向可导入 `atta` 的解释器。显式指定后不会自动切换 |
| `unknown_tool` 或 `unknown_module` | DSH 提供 `atta_model`、`atta_inspect`、`atta_deliver`、`atta_module`。用 `atta_module(action="list")` 查模块名和操作 |
| `bad_arguments` 或 `ignored_argument` | 核对字段和类型。模块参数放入 `args`，`action`、`module` 和 `op` 放外层 |
| `spec_invalid` 或 `spec_compile_failed` | 用 `atta_model(op="validate",spec=...)` 定位错误，然后预检。按 `details` 修正参数、依赖、面标签或边选择器 |
| `no_models` | 确认 `ATTA_HOME` 与模型 ID。用相同工作区重试 |
| `brep_unsupported` | 检查 STEP 对上游图操作的要求。需要解析几何时调整图并重新校验 |
| 缺少 Blender | 使用原生预览和网格导出。需要 `blender_studio` 时再检查 `ATTA_BLENDER` |
| `timeout` | 减少预览模式、求解预算或单次任务规模，核对宿主及 CLI 时限 |

## 校验失败

1. 通过 `atta_module(action="doctor",args={"deep":true})` 检查环境。构建最小复现规格并保留失败回执。
2. 对最终 `model_id` 运行 `atta_inspect`。读 `verify.issues[]` 的级别和修正建议。用 `compare_to` 与先前版本比较，必要时加 `preview=true` 查看原生诊断图。
3. 通过 `atta_model(model_id=...,patches=...)` 修正并重测。壁厚告警需复核局部尺寸和采样范围。
4. `fail` 阻止交付。`degraded` 需要处理警告或取得明确许可。若 `atta_deliver` 返回 `partial`，核对 `files[]` 和 `errors[]`，报告未生成的格式。
