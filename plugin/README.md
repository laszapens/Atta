# @atta/dsh-atta

Atta 1.4.0beta (`forma-hands`) 的 DSH 插件（通用 3D 建模双手与零 Blender CAD/SDF 内核）。插件本身不包含几何内核，只是把 Atta 的工具接口
包装成 DSH 工具（`atta_*`），所有几何计算都交给 Atta 引擎：

- Spec v3 的 `graph` 或 `assembly` 建模。内核没有内置配方，可通过 `seeds` 搜索 52 个本地种子。原生导出和诊断图无需 Blender。
- 结构事实：bbox、体积、质心、拓扑、壁厚、曲率、ray/silhouette/section/clearance 探针与原生 `native_numpy` 多视图诊断图
- 三态 verify（`pass | degraded | fail`）+ receipt + `issues[].fix`
- 7 个按需懒加载乐高模块：`assembly`、`solver`、`sculpt`、`perception`、`seeds`、`design`、`blender_studio`

## 几条实现约定

1. **加载时不抛异常。** 模块在宿主 import 时一旦抛错，所有工具都会消失，宿主只报一句
   `failed to import`，看不到真正原因。所以所有「可能解析不到」的东西（宿主的
   `defineTool`、schemastery、Python 解释器、仓库根）都走"返回结果并记录试过什么"
   的函数。解析失败就**降级**：只注册一个 `atta_plugin_status` 工具，说明原因与修法，
   插件本身仍然加载。
2. **所有返回值走同一个 sanitize 出口。** 宿主用比 `JSON.stringify` 严格得多的
   walker 校验返回值：一个 `undefined`、`NaN`、`Infinity`、`-0`、`Date`、`Map`、
   循环引用或类实例，整个返回值就会被判为 `tool returned invalid output`，即使工具
   本身已经执行成功。所以返回前统一做 sanitize，并把改动过的地方记在回执里。
3. **工具名与全局状态都带命名空间。** 只用 `atta_*`，不写 `globalThis`。这样同一个
   profile 里可以同时装 `dsh-blender-plugin`（它的 `blender_*` 工具）而互不干扰。

## 安装

插件不假设自己装在仓库里：`link:`、registry 安装、Windows/macOS 都能用。

```bash
# 1) 引擎可 import（三选一）
python3 -c "import atta"                    # 已 pip install atta
# 或：在 Atta 仓库里  python3 -m pip install -e .
# 或：export ATTA_ROOT=/path/to/atta-checkout

# 2) 把插件装进 profile（三选一）
python3 -m atta.agent.install dsh --create   # 写 profile 的 dependency + bundle + symlink
# 或：dsh plugin add /path/to/Atta/plugin
# 或：dsh plugin add https://github.com/laszapens/Atta.git     <- 仓库根，不是 plugin/

# 3) 重启 DSH，调用 atta_module(action="doctor")
```

> **Git 地址填仓库根。** DSH 判定"是不是插件"看的是**装进来的那个包**的
> `package.json` 有没有 `dsh.bundle`。仓库根的 [`package.json`](../package.json)
> 是安装壳：包名同为 `@atta/dsh-atta`，`main` 与 `dsh.bundle.patch` 都指到 `plugin/`。
> 填 `...Atta.git#path:/plugin`（pnpm 9+ 的子目录写法）也行，但没必要；
> 但**不要**指向没有根目录 package.json 的旧提交，那样装进来的是 `@laszapens/atta@0.0.0`
> 空占位包，插件管理器会拒绝："这个包没有声明组合包，不能作为插件管理"。

## 排障：工具不见了

宿主无法注册核心工具时，查看 `atta_plugin_status` 的诊断或 DSH 日志。

| 回执里的现象 | 含义 | 修法 |
|---|---|---|
| `DEGRADED ... cannot resolve @deepseek-ai/dsh-tools` | 插件找不到宿主 API | 从 DSH 自己的安装启动 DSH；升级 DSH 后重启 |
| `no Python interpreter can 'import atta'` | 找不到能 import atta 的解释器 | `pip install -e <repo>`，或设 `ATTA_PYTHON` |
| `ALREADY LOADED` | 同一个包被装了两遍（bundle + 注入器） | 只保留一条安装路径，删掉注入器那条 |
| 工具能调，但结果是 `python_missing` | 解释器 pin 错了 | 修 `ATTA_PYTHON`，或不设它让插件自动探测 |

解释器探测顺序：`config.python` → `ATTA_PYTHON` → 仓库内 `.venv`/`venv`/`env` →
`python3` → `python`（Windows 另加 `py -3`）。**显式指定的（前两项）失败时不会回退**，
因为悄悄换一个环境跑出来的结果可能不对，不如直接报错。

## 四个核心工具

| 工具 | 用法 |
|---|---|
| `atta_model` | 传 `spec` 校验、预检、编译、求解草图或构建。基于 `model_id` 与 `patches` 重建 |
| `atta_inspect` | 测量、三态校验、`probe`、`compare_to` 和 `preview=true` 原生 PNG |
| `atta_deliver` | 重新校验后导出文件和清单。STEP 需要可映射的 B-Rep 和 `build123d` |
| `atta_module` | 用 `list`、`skill`、`call` 逐步发现并使用模块，用 `doctor` 检查环境 |

DSH 的注册表固定为这四项。每次调用单独启动 CLI，模型记录保存在工作区。需要可选模块时把下面的参数传给 `atta_module`。

```json
{"action":"call","module":"seeds","op":"search","args":{"kind":"part","limit":3}}
```

持久 MCP 会话可以通过 `enable` 或 `profile` 增加直接工具。插件的 JavaScript `callTool` 也兼容 `atta_seed` 等直接名称。DSH 中请继续用 `action="call"`。完整步骤见[随附技能](skills/atta/SKILL.md)。

## 配置

```yaml
# profile 里该 bundle 的 config
- id: atta
  name: '@atta/dsh-atta'
  config:
    python: /opt/venv/bin/python    # 可选：pin 解释器（失败不回退）
    workspace: /path/to/project     # 可选：模型产物落哪（默认 cwd）
    timeoutScale: 2                 # 可选：把工具超时整体放大
```

## CLI 契约

插件不 import Python，而是调用主包提供的 CLI：

```bash
python3 -m atta --json tool <name> --args-file <tmp.json>
```

结果首行是 JSON 信封，包含 `ok`、`tool`、`data`、`error` 和 `ms`，如有参数警告会保留 `warnings`。调用成功后还需查看 `data.verify.verdict` 或 `data.status`。宿主支持附件时，最多附加三张去重后的 PNG。

## 默认超时

| 工具 | 秒 |
|---|---|
| `atta_model` | 600 |
| `atta_inspect` | 300 |
| `atta_deliver` | 1800 |
| `atta_module` | 1800 |

## 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `ATTA_PYTHON` | 自动探测 | 运行 CLI 的解释器；也可用 `config.python` |
| `ATTA_ROOT` | 向上查找 | Atta 引擎根（pip 安装时不需要） |
| `ATTA_HOME` | `cwd` | 模型/产物工作区 |

## 交付依据

- 以 `atta_inspect` 的 `verify.verdict` 作为判决。`pass`、`degraded`、`fail` 要分别报告。
- `min_wall_mm` 是射线采样近似。用 `strict` 检查关键壁厚，并确认检查未被跳过。
- 硬表面使用 B-Rep `fillet` 或 `chamfer`，有机表面用 SDF 过渡。禁止网格倒角。
- `atta_deliver` 默认只接受通过的模型。允许降级需明确传 `allow_degraded=true`，失败始终阻止交付。

## 自检

在仓库根目录运行 `node plugin/test/smoke.mjs`。核心检查可离线运行。引擎可用时会核对 Python 参数、调用种子模块、建模、检查 PNG 附件并导出 GLB。安装了 DSH 宿主包时还会调用真实的 `defineTool` 和 `snapshotJsonValue`。指定 `DSH_HOME` 可以使用独立的测试 profile。CI 设置 `ATTA_REQUIRE_DSH_HOST=1` 来确保宿主校验器可用。
