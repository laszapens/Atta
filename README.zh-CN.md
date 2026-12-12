# Atta

<img src="docs/assets/mark.svg" width="88" align="right" alt="Atta mark">

**[English](README.md) | 中文**

Atta 是一个**零 Blender 依赖**、面向 LLM Agent 设计的参数化 CAD 与 SDF 雕刻内核。零件用一份声明式 JSON Spec v3 描述，Atta 在纯 Python（`numpy` / `scipy` / `manifold3d` / `trimesh`）中算出几何、做完测量与三态验收回执、原生渲染多视图诊断图，并直接导出 `.glb` / `.3mf` / `.stl` / `.obj` / `.step` / `.dxf` / `.svg_drawing` —— 全程**无需安装或启动 Blender**。

**当前版本：atta-1.3.6beta（`gauss-core`）**（Python 侧 `1.3.6b0`，插件包 `1.3.6-beta.0`）。默认仅暴露 **4 个核心 MCP 工具**（`atta_model`、`atta_inspect`、`atta_deliver`、`atta_module`，约 1,000 schema token）+ **7 个按需懒加载乐高模块**（`assembly`、`solver`、`sculpt`、`perception`、`seeds`、`design`、`blender_studio`），0 个内核硬编码配方（纯白板内核），**随仓附带 52 个本地 `ATTA-SEED v1` 认证种子**，77 个纯几何算子、20 种工业装配副、21 种 2D 约束草图约束、53 种材质、10 项 DFM/设计规则。**Blender 彻底降级为严格可选插件**（隔离在 `blender_studio` 懒加载模块中）。

**1.3.6beta（`gauss-core`）核心升级（WP1–WP10 底层算法全面重写）**：
- **底层几何与求解器重构**：纯 NumPy 8-bin SAH `MeshBVH` + 二阶 Barill 快速环绕数；解析稀疏 CSR 李代数 SE(3) 雅可比与闭式运动学链（**371×**）+ 21 约束高斯-牛顿 2D 草图求解（**29×**）；Schaefer–Ju–Warren 256 构型流形 Dual Contouring（0 非流形边）+ `HalfspaceIntersection` 精确凸包偏置（**401×**）+ Schur-KKT TPMS（**17×**）；CSR 稀疏矩阵 SubD、可分离 NURBS 与 Piegl–Tiller Gordon 曲面（`9e-16 m`）；Vector Heat Method 测地线与 `uint64` 无锁零 SciPy 预览光栅器；QEM/Liepa 网格修复与解析梯度 RBF + 向量化 NSGA-II（**10.6×**）。
- **`libfive`/`Fidget` 区间八叉树裁剪与 `OpenVDB` 窄带水平集算子（`_interval.py`、`fieldtree.py`、`sculpt.py`）**：保守区间算术两级分块裁剪（**8.57×**，裁剪 **93.99%–99.24%** 体素且网格逐字节哈希完全一致）+ Russo–Smereka 子像素 Eikonal 重初始化（梯度误差 `8.9824 -> 0.0291`）及 `morph_offset`/`open`/`close`/曲率平滑。
- **BVH 工业级 DFM、Merkle 增量缓存与 B-Rep 工业选择器（`design.py`、`features.py`、`brep.py`）**：`printability` 悬空孤岛检测、`moldability` 双向 BVH 倒扣射线检测、`machinability` 有符号凹凸边 + 3/6 轴刀具可达性、第 10 项 `structural` 截面惯性矩/颈缩/长细比审计；`features.py` 线程安全 Merkle 增量 DAG 缓存（**5.85×–6.10×**）；`brep.py` $O(F)$ 拓扑追踪与 `concave`/`convex`/`not_on_face`/`length_min`/`length_max`/`exclude` 选择器。

完整说明见 [RELEASE-1.3.6beta.md](docs/RELEASE-1.3.6beta.md)、[RELEASE-1.3.5beta.md](docs/RELEASE-1.3.5beta.md)、[HANDOFF_ATTA_1.3.5BETA.md](HANDOFF_ATTA_1.3.5BETA.md) 与 [V1.3.5_ARCHITECTURE.md](docs/V1.3.5_ARCHITECTURE.md)。

## 基本思路

- **先测量，再出图。** `atta_inspect` 毫秒级返回包围盒、体积、拓扑、壁厚、空间探针、3D 对比及可选 `native_numpy` 诊断图；渲染图用于肉眼判断，不替代几何验收。
- **spec 就是模型。** `model_id` 保存的是重建步骤而不是二进制网格，同一份 Spec v3 重建的几何哈希完全一致。
- **三种判定。** `verify` 返回 `pass` / `degraded` / `fail` 并附回执。`atta_deliver` 只导出 `pass`（`degraded` 需显式传 `allow_degraded=true`）。
- **报错带修法。** 每个错误都带 `code`、指向 spec 的 `path` 与可直接执行的 `fix` 提示。
- **零 Blender 核心。** 建模、测量、验收、多模式预览及 `.glb`/`.3mf`/`.stl`/`.obj`/`.step`/`.dxf`/`.svg_drawing` 导出均**不需要 Blender**；只有 `.blend`、EEVEE/Cycles 棚拍渲染和 Blender 侧 QuadriFlow 重拓扑才使用可选 `blender_studio` 模块。
- **倒角铁律。** 绝不对普通三角网格做 `finish.bevel_mm` 倒角；硬表面走精确 B-Rep `fillet`/`chamfer`，有机形态走 SDF 过渡。

## 安装

```bash
git clone https://github.com/laszapens/Atta.git atta && cd atta
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
```

可选依赖：

```bash
pip install -e ".[brep]"     # 解析式 STEP 导出（build123d / OpenCASCADE）
pip install -e ".[drawing]"  # DXF 工程图导出（ezdxf）
pip install -e ".[dev]"      # pytest + jsonschema，跑测试用
pip install -e ".[all]"      # 以上全部
```

需要 **Python ≥ 3.10**。核心依赖（`numpy`、`scipy`、`trimesh`、`manifold3d`、`pillow`）会随 `pip install -e .` 一起装上。

## 快速上手

```bash
python3 -m atta doctor --deep                                     # 1. 环境自检（无需 Blender）
python3 -m atta model --spec-file examples/bracket/spec.json      # 2. 构建 Spec v3 特征图（亚秒级）
python3 -m atta inspect --wall --preview --preview-modes quad,zebra,curvature  # 3. 测量 + 验收 + 原生诊断图
python3 -m atta deliver --formats glb,3mf,stl,obj,step,dxf,svg_drawing         # 4. 验收门禁 + 原生多格式导出
```

`model` 会打印 `model_id`，后续命令默认复用最近一次构建的模型。任何命令加 `--json` 都会输出原始 `{ok, data, error}` 信封。

如需直接复用随仓 52 个 `ATTA-SEED v1` 认证本地种子（含全部 46 个旧版经典配方）：

```bash
python3 -m atta module call seeds --op sprout --args '{"seed":"product.mug","build":true}'
```

## 4 工具渐进式 MCP 与 7 个按需乐高模块

默认 `core` 配置仅暴露 **4 个核心工具（总计约 1,000 token）**，彻底消除上下文膨胀：

| 核心工具 | 用途 |
|---|---|
| `atta_model` | 基于 Spec v3 建模、打补丁、校验、预检、提案、编译或求解 2D 草图（`mm`/`deg`，`+Z` 朝上）。 |
| `atta_inspect` | 测量几何事实（含 SIR/DangEL/FluxEE）、执行三态 `verify` 回执、探针/3D 对比（`compare_to`），以及零 Blender `native_numpy` 诊断预览图（`quad`/`zebra`/`curvature`/`normal`/`depth`/`matcap`）。 |
| `atta_deliver` | 强制执行 `verify` 门禁并原生导出 `.glb`/`.3mf`/`.stl`/`.obj`/`.dxf`/`.svg_drawing`/解析式 `.step` 与 manifest（`.blend` 或 `studio_render=true` 自动路由至可选 `blender_studio`）。 |
| `atta_module` | 渐进式模块与 Profile 管理器：`action="list"\|"profile"\|"enable"\|"disable"\|"skill"\|"call"\|"doctor"`。 |

### 7 个按需懒加载乐高模块（`atta/modules/`）

使用前可先调用 `atta_module(action="skill", module="<模块名>")` 按需阅读对应精简技能文档（`atta/skills/<模块名>.md`），既可通过 `atta_module(action="call", ...)` 单次调用，也可通过 `atta_module(action="enable", ...)` 动态挂载为独立工具（自动推送 `notifications/tools/list_changed`）：

| 懒加载模块 | 独立工具名 | 能力范围 |
|---|---|---|
| `assembly` | `atta_assembly` | 20 种工业装配副、稀疏李代数 SE(3) 求解、`mass_properties`、`sweep_motion`、`tolerance_stack`、`seat_contact`、`resolve_collisions`。 |
| `solver` | `atta_solve` | 参数反求与优化（`lhs`、自适应 `rbf`、约束 `slsqp`/`cobyla`、NSGA-II `pareto` 前沿与拐点）。 |
| `sculpt` | `atta_sculpt` | 真四边 `QuadMesh` + DeRose 半锐化 SubD、样条/NURBS 曲面、方案 4 局部稀疏 SDF 雕刻 + `freeze_ports`、2.5D 画布、STM/激光曲率/光学 `micro_scan` 与 `QuadAsset`。 |
| `perception` | `atta_perceive` | 4 通道非视觉感知（`sem_xray` CT、BVH `radar`/空腔声呐/FFT 对称性、三轴 Reeb `pheromone` 骨架）、构造追溯 `trace`、对比 `compare`。 |
| `seeds` | `atta_seed` | 本地 `ATTA-SEED v1` 种子库（`search`/`inspect`/`sprout`/`eject`/`distill`/`gate`/`stats`），开箱挂载 52 个认证种子。 |
| `design` | `atta_design` | DFM 制造/设计规则审查（`printability`、`moldability`、`machinability`、`stability`）与 `conjure` 原型生成。 |
| `blender_studio` | `atta_studio` | 可选 Blender EEVEE/Cycles 棚拍渲染、`.blend` 导出与 OpenVDB/QuadriFlow `refine_quad`。 |

### 运行时 Profile（`--profile` / `ATTA_PROFILE`）

| Profile | 核心工具（4） | 预启用懒加载模块 | MCP 总工具数 |
|---|---|---|---|
| `core` *(默认)* | `atta_model`、`atta_inspect`、`atta_deliver`、`atta_module` | *(无 — 零重模块内存开销)* | 4 |
| `mechanical` | 核心 4 工具 | `assembly`、`solver`、`design` | 7 |
| `sculpt` | 核心 4 工具 | `sculpt`、`perception` | 6 |
| `studio` | 核心 4 工具 | `blender_studio` | 5 |
| `full` | 核心 4 工具 | 全部 7 个模块 | 11 |

## 不只是基本体

- **Python SDK 速查表**：直连 `atta` 编写复杂装配或自定义雕刻脚本？详见 [PYTHON_SDK.md](docs/PYTHON_SDK.md)（米制/毫米制边界、`mesh.is_watertight`、`sculpt` 笔刷参数、语义 `tag` 权重扩散与 `refine_quad`）。
- **精确 CAD 与草图**：`extrude`/`revolve` 支持声明式 2D `segments`（`line`/`arc`/`tangent_arc`/`circle`），支持面 `tags` 与 `common_edge_of`/`on_face`/`from_feature` 拓扑选边，OCCT 共享拓扑细分使网格与 STEP 同源。见 [CAD_FEATURES.md](docs/CAD_FEATURES.md)。
- **2D 工程图**：`atta_deliver(formats=["dxf","svg_drawing"])` 导出分层 DXF 与三视图+轴测 SVG 工程图（B-rep 支持时走 OCCT HLR，否则自动回退纯 numpy `mesh_hlr`）。
- **NURBS、SubD、稀疏雕刻、有界场与语法**：DeRose 半锐化真四边 `subd_cage`、双三次 `coons`/三次 `gordon`/导向轨 `loft_spline`/三视图 `curve_network`、曲率自适应 NURBS + `stitch_patches`、方案 4 局部稀疏 SDF `sculpt_field`、2.5D `canvas_sculpt`、`field_tree` 与 `shape_grammar`/`lsystem`。见 [NURBS.md](docs/NURBS.md)、[FIELD_TREE.md](docs/FIELD_TREE.md)、[GRAMMAR.md](docs/GRAMMAR.md)。
- **模块装配**：定向端口、确定性 attach、20 种装配副/DOF、碰撞检查与精确/网格混合 STEP。见 [MODULE_ASSEMBLY.md](docs/MODULE_ASSEMBLY.md)。
- **生物形态**：衣壳、硅藻、神经元、穿孔阀、晶格壳、环堆叠等纯几何算子。
- **外观**：贴图、相机和带贴图导出由独立的 `basid` 包负责，通过可选 [atta.look](docs/BASID.md) 接入。Atta 本身只管几何。

## Spec v3

Spec 是纯 JSON，支持三种模型类型：`graph`（白板内核主入口）、`assembly`（多零件 SE(3) 装配体）以及 `recipe`（保留为运行时动态扩展槽；全部 46 个旧版配方已迁移为 `seeds/` 下的纯声明式 `ATTA-SEED v1` 种子）。

一个带精确 B-Rep 倒角的 `graph` spec 示例（所有长度单位均为 **mm**）：

```json
{
  "schema": "atta.spec/v3",
  "name": "bracket-01",
  "material": "aluminum",
  "model": {
    "kind": "graph",
    "output": "out",
    "features": [
      {"id": "plate", "op": "box", "args": {"size": [80, 50, 10], "center": [0, 0, 5]}},
      {"id": "boss",  "op": "cylinder", "args": {"radius": 14, "height": 22, "center": [0, 0, 11]}},
      {"id": "u",     "op": "union", "inputs": ["plate", "boss"]},
      {"id": "out",   "op": "fillet", "inputs": ["u"], "args": {"radius": 1.6, "edges": {"common_edge_of": ["plate", "boss"]}}}
    ]
  },
  "constraints": {"bbox": {"x": [75, 85], "y": [45, 55]}}
}
```

共 **77 个纯几何算子**，覆盖基本体、工程特征、曲线/自由曲面与雕刻、布尔/阵列/变形、精确 `fillet`/`chamfer`、隐式场、文法、`macro`（支持 `{"$seed": "..."}` 本地种子导入）、文字与生物形态；支持拓扑 `vars`、条件 `when`、`repeat` 循环、21 种原生 2D 约束草图及安全白名单 `{"$expr": "..."}`。

## 接入 Agent

### MCP 宿主

```bash
python3 -m atta.agent.install claude     # Claude Desktop 配置
python3 -m atta.agent.install cursor     # Cursor 配置
python3 -m atta.agent.install zcode      # 合并进 ~/.zcode/cli/config.json
python3 -m atta.agent.mcp --profile core # 或直接启动 MCP 服务（core|mechanical|sculpt|studio|full）
```

### Antigravity

```bash
python3 -m atta.agent.install antigravity --print    # 预览 plugin.json 与 mcp_config.json
python3 -m atta.agent.install antigravity --create   # 写入/同步 ~/.gemini/config/plugins/atta
```

工作区隔离挂载（`.agents/plugins/atta/`）与 `--profile core` 指南见 [INSTALL_ANTIGRAVITY.md](INSTALL_ANTIGRAVITY.md)。

### DSH

```bash
python3 -m atta.agent.install dsh            # 试运行，列出会改动哪些 profile
python3 -m atta.agent.install dsh --create   # 写入依赖 + bundle + 软链接
```

从 Git 安装时填**仓库根目录**地址：

```bash
dsh plugin --profile web add https://github.com/laszapens/Atta.git
# Web 端：插件 → 添加插件 → Git 仓库，填同一个地址
```

### ZCode

```bash
python3 -m atta.agent.install zcode-plugin
# 根据 .mcp.json.example 生成 plugins/atta/.mcp.json（本机专用，已加入 gitignore）
```

在 ZCode 中：**插件市场 → 添加 → 添加插件市场**，粘贴本仓库的 `plugins/` 目录，再选 **个人 → dev-atta-local → Atta 1.3.6beta → 安装**。

### HTTP 接口

```bash
python3 -m atta.agent.http --port 8765

curl -s localhost:8765/health
curl -s localhost:8765/tools
curl -s "localhost:8765/manifest?format=openai"
curl -s -X POST localhost:8765/call -H 'content-type: application/json' \
     -d '{"tool":"atta_module","args":{"action":"call","module":"seeds","op":"sprout","args":{"seed":"product.mug","build":true}}}'
```

只监听本机回环地址，无鉴权，请勿暴露到外网。

## 没有 Blender 时能做什么

| 能力 | 无 Blender | 有 Blender（`blender_studio`） |
|---|---|---|
| `atta_model`、`atta_inspect`（`verify`/`wall`/`probe`/`compare_to`） | **完全可用** | 可用 |
| `atta_inspect(preview=true)`（`quad`/`zebra`/`curvature`/`normal`/`depth`/`matcap` PNG） | **完全可用**（原生 `native_numpy`，数十毫秒） | 可用 |
| `atta_deliver`（`.glb`、`.3mf`、`.stl`、`.obj`） | **完全可用**（原生 `trimesh` + 纯 Python 3MF） | 可用 |
| `atta_deliver`（`.step`、`.dxf`、`.svg_drawing`） | **完全可用**（解析式 OCCT / `mesh_hlr`） | 可用 |
| 懒加载模块：`assembly`、`solver`、`sculpt`（原生）、`perception`、`seeds`、`design` | **完全可用** | 可用 |
| `atta_deliver(formats=["blend"])` 或 `studio_render=true` | 需启用 `blender_studio` | 可用 |
| `sculpt` 的 `quad_asset` 指定 `backend="blender"`（OpenVDB/QuadriFlow） | `backend="auto"` 自动回退原生 | 可用 |

Atta 仅在显式调用 `blender_studio` 时才会查找 `PATH` 或 `ATTA_BLENDER`。调用 `atta_module(action="doctor")` 可查看零 Blender 核心状态与可选 Blender 可用性。

## 常见问题

| 现象 | 原因与解决 |
|---|---|
| `blender_unavailable` / `blender_studio_unavailable` | 仅在显式要求 `.blend`、`studio_render=true` 或 Blender 侧 QuadriFlow 时出现。日常建模、原生预览与 `.glb`/`.3mf`/`.stl`/`.obj`/`.step`/`.dxf`/`.svg_drawing` 导出均不依赖 Blender。 |
| `bevel_policy.action == "skipped_in_core"` | v1.3.5beta+ 禁用泛化三角网格 `finish.bevel_mm` 倒角。硬表面请用 B-Rep `fillet`/`chamfer`，有机形态请用 `sdf_blend`/`sculpt_field`。 |
| `no_models` | 工作区里还没有模型，或 `ATTA_HOME` 指向其他目录。先执行 `atta_model`，或传入已有的 `model_id`。 |
| `unknown_recipe` | Atta 1.3.x 白板内核的预期行为（`0` 内置配方）。请使用 `kind: "graph"`/`"assembly"`，或通过 `atta_module(action="call", module="seeds", op="sprout", args={"seed":"product.mug"})` 调用随仓 52 个认证本地种子。 |
| `deliver` 返回 `status: "blocked"` | `verify` 未通过。按 `verify.issues` 第一条的 `fix` 修改后重建；`degraded` 需显式加 `allow_degraded=true`。 |
| 宿主插件 `import atta` 失败 | 将 `ATTA_PYTHON` 指向 venv 解释器，或用宿主解释器执行 `pip install -e .`。 |
| DSH：`插件安装失败 / 这个包没有声明组合包` | 请切换到包含根目录 `package.json` 的提交，或改填 `...Atta.git#path:/plugin`。 |

## 文档与历史版本

- **Agent 入口**：[`llms.txt`](llms.txt) · [`SKILL.md`](SKILL.md) · [`atta/skills/`](atta/skills/)
- **当前版本（`v1.3.6beta`）**：[`RELEASE-1.3.6beta.md`](docs/RELEASE-1.3.6beta.md) · [`INSTALL_ANTIGRAVITY.md`](INSTALL_ANTIGRAVITY.md) · [`V1.3.5_ARCHITECTURE.md`](docs/V1.3.5_ARCHITECTURE.md)
- **架构与规范**：[`ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`LLM_NATIVE.md`](docs/LLM_NATIVE.md) · [`INTERFACES.md`](docs/INTERFACES.md) · [`PYTHON_SDK.md`](docs/PYTHON_SDK.md) · [`SEEDS.md`](docs/SEEDS.md) · [`QUALITY.md`](docs/QUALITY.md) · [`ROADMAP.md`](docs/ROADMAP.md) · [`SHAPE_COVERAGE.md`](docs/SHAPE_COVERAGE.md)
- **历史版本归档**：[`RELEASE-1.3.5beta.md`](docs/RELEASE-1.3.5beta.md)（[交接文档](HANDOFF_ATTA_1.3.5BETA.md)） · [`RELEASE-1.3.2beta.md`](docs/RELEASE-1.3.2beta.md)（[交接文档](HANDOFF_ATTA_1.3.2BETA.md)） · [`RELEASE-1.3.1beta.md`](docs/RELEASE-1.3.1beta.md)（[交接文档](HANDOFF_ATTA_1.3.1BETA.md)） · [`RELEASE-1.2.3beta.md`](docs/RELEASE-1.2.3beta.md) · [`RELEASE-1.2.2beta.md`](docs/RELEASE-1.2.2beta.md)

## 目录结构

```
atta/             Python 包（零 Blender 模块化内核 + 7 个按需乐高模块）
  core/           atta-core：kernel、原生 export、native_numpy preview、bevel_policy、registry
  modules/        7 个按需懒加载乐高模块（assembly/solver/sculpt/perception/seeds/design/blender_studio）
  skills/         8 份精简按需技能文档（由 atta_module(action="skill") 加载）
  families/       自动加载的纯几何算子模块（白板内核：0 内置 recipe）
  agent/          4 工具渐进式 MCP、HTTP 桥接、manifest、各宿主安装脚本
  blender/        严格隔离的可选 bpy 后端（仅由 blender_studio 加载）
  engine.py       薄兼容门面（<300 行）
seeds/            随仓 52 个只读本地 ATTA-SEED v1 认证种子（part/macro/assembly）
tests/            单元测试、契约测试、雕刻/种子/gauss-core 测试与端到端测试
examples/         graph、内核展示与批处理示例
docs/             架构、接口、SDK、种子库、LLM 设计说明、路线图与历代发布说明
  assets/         logo
plugin/           DSH 插件（lib、skills、bundle patch）
plugins/          ZCode 与 Antigravity 插件定义 + 本地插件市场
llms.txt          面向 LLM/Agent 的精简索引
SKILL.md          根目录精简技能入口
package.json      DSH 插件仓库根安装入口
corpus/bench/     泛化测试留出用例
scripts/          维护脚本（基准测试、种子验收、corpus 校验）
```

## 参与贡献

最有帮助的是附带可复现 spec 的 bug 报告。怎么加 seed、加 feature op、跑测试与代码风格，
见 [CONTRIBUTING.md](CONTRIBUTING.md)。

MIT 许可，见 [LICENSE](LICENSE)。
