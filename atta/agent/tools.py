# -*- coding: utf-8 -*-
"""The twelve agent-facing geometry tools — the single source of truth for every host.

Camera, texture and look authoring live in the separate ``basid`` program,
which cooperates through mesh files and its own MCP tool.

MCP, HTTP, the DSH plugin and the OpenAI/Anthropic manifests all describe the
same surface declared here.  Geometry work is delegated to ``atta.engine``,
imported lazily so this module (and its schemas) can be inspected and tested
without a working engine.

Envelope::

    {"ok": true,  "tool": "...", "data": ..., "error": null, "ms": 1.23}
    {"ok": false, "tool": "...", "data": null, "error": {code, message,
                                                          path, fix}, "ms": ...}

Failures are values.  A traceback never crosses a protocol boundary.
"""

from __future__ import annotations

import base64
import copy
import importlib
import threading
import time
from pathlib import Path
from typing import Any

from atta.errors import AttaError
from atta.version import VERSION

# Modeling is stateful: model -> verify -> preview must observe the same
# workspace.  Serialize calls inside one host process; the MCP server also
# uses a single worker so arrival order is preserved.
_CALL_LOCK = threading.RLock()

__all__ = [
    "TOOLS",
    "TOOL_NAMES",
    "TOOL_BY_NAME",
    "DEFAULT_TIMEOUTS",
    "tool_schemas",
    "call_tool",
    "images_for_result",
]

# --------------------------------------------------------------------------- #
# JSON Schema helpers
# --------------------------------------------------------------------------- #


def _obj(properties: dict, required: list[str] | None = None,
         extra: bool = False) -> dict:
    out: dict = {
        "type": "object",
        "properties": properties,
        "additionalProperties": bool(extra),
    }
    if required:
        out["required"] = list(required)
    return out


_STR = {"type": "string"}
_BOOL = {"type": "boolean"}
_INT = {"type": "integer"}
_JSON = {"type": "object", "additionalProperties": True}
_SPEC = {
    "type": "object",
    "additionalProperties": True,
    "description": "Atta Spec v3 JSON（atta.spec/v3）；不确定字段先调 atta_catalog。",
}


# --------------------------------------------------------------------------- #
# The twelve geometry tools
# --------------------------------------------------------------------------- #

TOOLS: list[dict] = [
    {
        "name": "atta_doctor",
        "description": (
            "引擎自检：引擎版本、Blender 可用性、recipe/spec/feature 数量、"
            "当前构建。开始任何建模前先跑它；失败先修环境，不要直接建模。"
        ),
        "inputSchema": _obj({
            "deep": {**_BOOL, "description": "true 时返回更完整的探测（可能较慢）"},
        }),
    },
    {
        "name": "atta_catalog",
        "description": (
            "能力目录（白板内核默认 0 内置配方，70 纯几何算子 + 20 装配副）。"
            "默认返回紧凑索引（kernel_mode、全部算子名、求解/装配能力）；"
            "查某个 graph 算子的完整参数 schema 用 feature=\"<op>\"；"
            "查外部注册 recipe 用 recipe=\"<id>\"；verbose=true 返回全量。"
        ),
        "inputSchema": _obj({
            "recipe": {
                "type": ["string", "array"],
                "items": _STR,
                "description": "recipe id 或 id 数组；给定时返回这些 recipe 的完整参数 schema",
            },
            "verbose": {**_BOOL,
                        "description": "true 时返回全量目录（含每个 recipe 的完整参数与 "
                                       "feature doc，很大）"},
            "offset": {**_INT,
                       "description": "索引翻页起点（用上一页的 next_offset）；默认 0"},
            "feature": {**_STR,
                        "description": "单个 graph op 的完整 args schema（如 feature=\"revolve\"）"},
        }),
    },
    {
        "name": "atta_spec",
        "description": (
            "Spec v3 入口：validate 校验/归一化（不建几何），propose 补可解释的"
            "设计默认值并返回 assumption_ledger，compile 生成可复查脚本，"
            "patch 对 recipe/graph/assembly 做 locate-then-infill 局部补丁，"
            "preflight 做非构建前置体检（依赖/单位/端口/选择器/可补丁性），"
            "sketch 求解并诊断 2D 几何约束草图（输出坐标/DOF/冲突归因/闭环与 ASCII 预览），schema 返回能力表。"
        ),
        "inputSchema": _obj({
            "op": {
                "type": "string",
                "enum": ["validate", "propose", "compile", "schema", "patch", "preflight", "sketch"],
                "default": "validate",
                "description": "validate | propose | compile | schema | patch | preflight | sketch",
            },
            "spec": _SPEC,
            "patches": {**_JSON,
                        "description": "op='patch' 时传入的局部补丁（recipe 参数 / "
                                       "graph features/add_features/remove_features/output/params / "
                                       "assembly parts）"},
            "assume": {**_BOOL,
                       "description": "validate 时先补设计默认值（等价于 propose + validate）"},
        }),
    },
    {
        "name": "atta_model",
        "description": (
            "建模：白板内核优先传 Spec v3（kind='graph' 或 'assembly'），也兼容外部注册的 recipe；"
            "patches 支持 graph/assembly 的 locate-then-infill 局部修改。返回 model_id + facts。"
            "建完先 atta_describe(perceive=true, channels='all') 读事实，再 atta_verify 出判决。"
        ),
        "inputSchema": _obj({
            "recipe": {**_STR, "description": "外部注册的 recipe id（白板内核默认无内置配方，请优先传 spec）"},
            "spec": _SPEC,
            "params": {**_JSON, "description": "recipe 或 graph 参数覆盖（mm / deg）"},
            "patches": {**_JSON,
                        "description": "refine 补丁：支持 recipe 参数，以及 graph "
                                       "(features/add_features/remove_features/output/params) "
                                       "与 assembly (parts) 的 locate-then-infill 局部编辑"},
            "preset": {**_STR, "description": "recipe preset（默认 nominal）"},
            "quality": {"type": "string", "enum": ["draft", "review", "deliver"],
                        "default": "draft", "description": "draft/review/deliver"},
            "name": {**_STR, "description": "模型名（省略时由 recipe/spec 推导）"},
            "material": {**_STR, "description": "材质名，例如 ceramic / aluminum"},
            "finish": {**_JSON,
                       "description": 'finish：{"bevel_mm":0.8,"smooth_deg":35}'},
        }),
    },
    {
        "name": "atta_variant",
        "description": (
            "参数采样/求解：无 targets 时按 ranges 采样排序；给 targets 或 "
            "solve=true 时用真实草稿网格做约束求解（可行解 + 灵敏度 + 最近可达点），"
            "支持 Pareto。base 是参考模型 id。"
        ),
        "inputSchema": _obj({
            "spec": {**_JSON, "description": "Spec v3 graph 或 assembly 文档（白板内核直接求解，无需 recipe）"},
            "recipe": {**_STR, "description": "外部注册的 recipe id（可选）"},
            "base": {**_STR, "description": "参考模型 id（支持 graph / assembly / recipe）"},
            "count": {**_INT, "default": 6, "description": "初始采样数（默认 6）"},
            "ranges": {**_JSON,
                       "description": '参数区间：{"height":{"min":80,"max":120}} 或 {name:[min,max]}；求解时省略则用参数全界'},
            "strategy": {**_STR, "default": "lhs",
                         "description": "lhs|auto|hybrid|surrogate|compass|nelder-mead|differential-evolution|local|slsqp|cobyla|pareto|nsga2"},
            "seed": {**_INT, "default": 42, "description": "随机种子"},
            "objective": {**_JSON,
                          "description": '目标：{"volume_mm3":"min"} 或 [{metric,direction,weight}]'},
            "targets": {**_JSON,
                        "description": '目标指标（含感知指标如 xray_hollow_ratio / bottleneck_radius_mm）'},
            "constraints": {**_JSON,
                            "description": "与 atta_verify 同口径的约束（求解时按语义转换）"},
            "algebraic_constraints": {"type": "array", "items": _STR,
                                      "description": "高速代数预求解约束表达式，如 ['wall <= r * 0.25']"},
            "max_evaluations": {**_INT,
                                "description": "求解评估预算（默认 max(48,12*count)）"},
            "tolerance": {"type": "number", "default": 0.000001,
                          "description": "归一化可行性容差（默认 1e-6）"},
            "initial": {**_JSON, "description": "求解起点参数"},
            "pareto": {**_BOOL, "description": "true 时返回 NSGA-II Pareto 前沿与 knee 点"},
            "free": {"type": "array", "items": _STR,
                     "description": "只求解这些参数（省略=全部数值参数）"},
            "fixed": {"type": "array", "items": _STR,
                      "description": "固定这些参数"},
            "solve": {**_BOOL, "description": "true 强制进入求解模式"},
            "quality": {"type": "string", "enum": ["draft", "review", "deliver"],
                        "default": "draft", "description": "候选评估质量"},
        }),
    },
    {
        "name": "atta_describe",
        "description": (
            "结构事实与纯文本感知：bbox/体积/质心/拓扑/壁厚/曲率/探针；"
            "perceive=true 返回低功耗 ASCII 轮廓/截面 + 形状特征；trace=true 返回构造步骤；"
            "compare_to=另一个 model_id 返回差异。先读这些，不要靠渲染图猜尺寸。"
        ),
        "inputSchema": _obj({
            "model_id": {**_STR, "description": "模型 id；省略 = 当前模型"},
            "probe": {**_JSON,
                      "description": '探针名/数组/对象：bbox、topology、wall、raycast、silhouette、section、clearance、nearest 等'},
            "wall": {**_BOOL, "description": "true 时跑壁厚射线采样（approx）"},
            "curvature": {**_BOOL, "description": "true 时统计曲率"},
            "perceive": {**_BOOL, "description": "true 时返回纯文本感知包（ASCII 轮廓/截面 + traits）"},
            "views": {"type": "array", "items": _STR,
                      "description": "perceive 视图：front/top/right/left/back/iso（默认 front,top,right）"},
            "res": {**_INT, "description": "ASCII 分辨率（默认 24，范围 8..64）"},
            "sections": {**_JSON,
                         "description": "Z 截面比例：0.5 或 [0.25,0.5,0.75]（默认 0.5）"},
            "compare_to": {**_STR, "description": "对照模型 id；返回轮廓 IoU 与 ASCII +/- 差异"},
            "trace": {**_BOOL, "description": "true 时返回 recipe/graph 的构造步骤与逐步体积"},
            "channels": {**_JSON,
                         "description": "增强非图性感知通道：\"sem_xray\"/\"radar\"/\"pheromone\"/\"all\" 或数组"},
            "braille": {**_BOOL, "description": "true 时在 sem_xray 通道额外输出 2x4 Unicode 盲文高分辨率边缘图"},
        }),
    },
    {
        "name": "atta_verify",
        "description": (
            "严格验收：拓扑 + bbox/体积窗口 + 间隙/干涉 + 壁厚/孔，三态 "
            "pass|degraded|fail，附 receipt。pass 只等于 verdict==pass；degraded 不算 pass。"
        ),
        "inputSchema": _obj({
            "model_id": {**_STR, "description": "模型 id；省略 = 当前模型"},
            "level": {"type": "string", "enum": ["basic", "standard", "strict"],
                      "default": "standard", "description": "验收等级"},
            "constraints": {**_JSON,
                            "description": "bbox/volume_mm3/min_wall_mm/clearance/interference/holes"},
            "reference": {**_STR, "description": "参考模型 id（偏差/间隙对照）"},
        }),
    },
    {
        "name": "atta_preview",
        "description": (
            "判断图与视觉分析：多机位 PNG + 事实卡 + render receipt。"
            "mode=beauty 保留旧判断图；studio/catalog/dark/clay 是带摄影棚灯光、"
            "地面和按零件材质的展示渲染；diagnostic 输出 normal/depth/id/curvature/"
            "deviation 通道。每张 beauty 图附带曝光/Zone/CIELAB/对比度/色度/边缘/"
            "key-fill 统计。图与分析都不是验收判决；几何仍看 atta_verify。"
        ),
        "inputSchema": _obj({
            "model_id": {**_STR, "description": "模型 id；省略 = 当前模型"},
            "views": {"type": "array", "items": _STR,
                      "description": "iso/front/top/left/right/back/hero/hero_l/hero_r"},
            "res": {**_INT, "description": "最长边像素（默认由模式决定）"},
            "samples": {**_INT, "description": "采样数（默认由模式决定）"},
            "quality": {"type": "string", "enum": ["draft", "review", "deliver"],
                        "description": "分辨率档（默认继承模型）"},
            "mode": {"type": "string",
                     "enum": ["beauty", "studio", "catalog", "dark", "clay",
                              "diagnostic"],
                     "description": "beauty/studio/catalog/dark/clay/diagnostic"},
            "lighting": {"type": "string",
                         "enum": ["studio3", "studio", "catalog", "dark", "clay", "none"],
                         "description": "灯光预设（默认由 mode 决定）"},
            "background": {"type": "string",
                           "enum": ["transparent", "dark", "white", "gray", "gradient"],
                           "description": "背景（默认由 mode 决定）"},
            "ground": {**_BOOL, "description": "是否加地面/接触阴影"},
            "lens_mm": {"type": "number", "description": "相机焦距 mm（85 更接近产品摄影）"},
            "exposure": {"type": "number", "description": "曝光补偿（stops）"},
            "look": {**_STR, "description": "AgX look，例如 'AgX - Medium High Contrast'"},
            "ortho": {**_BOOL, "description": "true 时用正交相机"},
            "distance_factor": {"type": "number", "description": "相机距离倍数（<1 更近）"},
            "materials": {
                "type": ["string", "object"], "additionalProperties": True,
                "description": "全局材质名，或按零件覆盖：{part_id: material, '*': material}"},
            "passes": {"type": "array", "items": _STR,
                       "description": "beauty/normal/depth/id/curvature/deviation"},
            "reference": {**_STR, "description": "参考模型 id（deviation 通道用）"},
            "deviation_range_mm": {"type": "number",
                                   "description": "偏差色标上限 mm（默认 p95×2）"},
            "focus": {**_STR, "description": "只框住某个零件 id（微距/局部视图）"},
            "aspect": {"type": ["string", "number"],
                       "description": "画幅宽高比；auto 按投影包围盒，square 正方形"},
            "focus_padding": {"type": "number",
                              "description": "focus 取景外扩比例（默认 0.3）"},
            "outdir": {**_STR, "description": "输出目录（默认 _atta/out）"},
        }),
    },
    {
        "name": "atta_deliver",
        "description": (
            "交付：先 verify；非 pass 即 block（degraded 需 allow_degraded=true）。"
            "通过后导出 GLB/OBJ/STL + manifest（sha256 + verify receipt）；"
            "图形子集可用 formats=[\"step\"] 交付解析 B-rep；"
            "可用 formats=[\"dxf\", \"svg_drawing\"] 导出 2D 工程图（支持 OCCT HLR / mesh HLR 回退）。"
        ),
        "inputSchema": _obj({
            "model_id": {**_STR, "description": "模型 id；省略 = 当前模型"},
            "formats": {"type": "array", "items": _STR,
                        "description": "glb/obj/stl/blend/step/dxf/svg_drawing，默认 glb/obj/stl"},
            "outdir": {**_STR, "description": "输出目录（默认 _atta/out）"},
            "allow_degraded": {**_BOOL,
                               "description": "true 才允许 degraded 交付；pass 不受影响"},
            "name": {**_STR, "description": "导出文件名 stem"},
            "materials": {
                "type": ["string", "object"], "additionalProperties": True,
                "description": "导出用材质（与 atta_preview 同形）。带 texture_set 时 "
                               "GLB 内嵌贴图、OBJ 旁写 .mtl+PNG；省略 = 用模型自身的预设名"},
        }),
    },
    {
        "name": "atta_run",
        "description": (
            "一次调用跑多步流水线（model→describe→verify→preview→deliver）。"
            "步骤可命名、结果按 name 找回；禁止嵌套 atta_run。默认遇错即停。"
        ),
        "inputSchema": _obj({
            "steps": {
                "type": "array",
                "items": {"type": "object", "additionalProperties": True},
                "description": '[{"tool":"atta_model","args":{...},"name":"build"}, ...]；'
                               "也接受引擎的 {\"op\", \"args\", \"as\"} 形状",
                "minItems": 1,
            },
            "stop_on_error": {**_BOOL, "default": True, "description": "遇错即停（默认 true）"},
        }, required=["steps"]),
    },
    {
        "name": "atta_conjure",
        "description": (
            "语义尺寸与外部原型插槽：白板内核默认无内置原型/风格预设；支持尺寸解析、"
            "provenance 标注，以及通过 atta.conjure 外部注册的自定义原型与风格。"
        ),
        "inputSchema": _obj({
            "label": {**_STR, "description": "语义标签，如 'a battered rifle magazine'、'一颗星球'"},
            "seed": {**_INT, "default": 0,
                     "description": "确定性种子：同 label+seed+style 必得同一结果；换 seed 得变体"},
            "style": {**_STR, "default": "neutral",
                      "description": "风格：neutral/brutal/elegant/organic/industrial/scifi/fantasy/ancient"},
            "size_mm": {"type": "array", "items": {"type": "number"},
                        "minItems": 3, "maxItems": 3,
                        "description": "可选：直接指定包围盒 [x,y,z] mm（标记为 measured）"},
            "scale": {**{"type": "number"}, "default": 1.0, "description": "整体缩放系数"},
            "constraints": {"type": "object", "additionalProperties": True,
                            "description": '{"max_mm":[x,y,z]} 或 {"min_mm":[...]} 夹紧发明的包围盒'},
            "build": {**_BOOL, "default": False,
                      "description": "true 时按发明的构建方案真正建模并提交 model_id"},
            "quality": {"type": "string", "enum": ["draft", "review", "deliver"],
                        "default": "draft"},
        }, required=["label"]),
    },
    {
        "name": "atta_design",
        "description": (
            "设计法则检查。verify 只判“是不是合法实体”，它判“形体读不读得懂、"
            "能不能造”：轮廓可读性（缩小后是否还认得出）、负空间、形体三级层次、比例、对称、"
            "可打印性（最小壁厚/悬垂）、可脱模（拔模角）、可加工（内角半径）。"
            "每条返回 ok/value/advice；ok=null 表示不适用。模型可以通过 verify 却在这里失败——"
            "这正是它存在的意义。"
        ),
        "inputSchema": _obj({
            "model_id": {**_STR, "description": "模型 id；省略则用最近一个"},
            "rules": {"type": "array", "items": {"type": "string"},
                      "description": "只跑指定规则：readability/negative_space/"
                                     "form_hierarchy/proportion/symmetry/printability/"
                                     "moldability/machinability"},
            "target_size_mm": {"type": "array", "items": {"type": "number"},
                               "minItems": 3, "maxItems": 3,
                               "description": "目标包围盒，用于比例误差检查"},
            "min_wall_mm": {**{"type": "number"}, "default": 0.8},
            "max_overhang_deg": {**{"type": "number"}, "default": 45.0},
            "min_draft_deg": {**{"type": "number"}, "default": 1.0},
            "tool_radius_mm": {**{"type": "number"}, "default": 3.0},
            "readability_threshold": {**{"type": "number"}, "default": 0.90},
        }),
    },
    {
        "name": "atta_assembly",
        "description": (
            "高级装配分析与修复：对已有装配 model_id 或内联 assembly Spec v3 执行 "
            "mass_properties（四面体精确质量/质心/3x3惯量/抗倾覆稳定裕度）、"
            "sweep_motion（热启动闭环运动扫掠与动态碰撞/包络检查）、"
            "tolerance_stack（WC/RSS 3σ/Monte-Carlo 公差堆栈）、"
            "seat_contact（两零件沿轴精确贴合）与 resolve_collisions（碰撞自动退让修复，"
            "commit=true 可落盘为新 model_id）。"
        ),
        "inputSchema": _obj({
            "op": {
                "type": "string",
                "enum": ["mass_properties", "sweep_motion", "tolerance_stack",
                         "seat_contact", "resolve_collisions"],
                "default": "mass_properties",
                "description": "mass_properties | sweep_motion | tolerance_stack | seat_contact | resolve_collisions",
            },
            "model_id": {**_STR, "description": "已有装配体 model_id；省略且未传 spec 时取当前模型"},
            "spec": _SPEC,
            "quality": {"type": "string", "enum": ["draft", "review", "deliver"],
                        "description": "构建质量档（默认继承模型或 draft）"},
            "densities": {**_JSON, "description": "mass_properties: 按零件覆盖密度 g/cm^3，如 {\"base\": 7.85}"},
            "gravity_axis": {"type": "array", "items": {"type": "number"},
                             "minItems": 3, "maxItems": 3,
                             "description": "mass_properties: 重力方向向量（默认 [0, 0, -1]）"},
            "support_band_mm": {"type": "number", "default": 1.0,
                                "description": "mass_properties: 接地接触带高度 mm（默认 1.0）"},
            "driver": {**_JSON,
                       "description": "sweep_motion: 驱动器 {\"mate_id\",\"field\",\"values\"} 或 {\"part\",\"kind\",\"axis\",\"values\"}"},
            "check_collision": {**_BOOL, "default": True,
                                "description": "sweep_motion: 每帧做精确布尔碰撞检查"},
            "check_clearance": {**_BOOL, "default": True,
                                "description": "sweep_motion: 每帧采样最小间隙"},
            "clearance_threshold_mm": {"type": "number", "default": 5.0,
                                       "description": "sweep_motion: 间隙采样阈值 mm"},
            "max_nfev": {**_INT, "default": 200, "description": "sweep_motion: 单帧最大求解步数"},
            "tol_mm": {"type": "number", "default": 0.02,
                       "description": "sweep_motion/seat_contact: 求解或贴合精度 mm"},
            "tolerances": {"type": "array", "items": _JSON,
                           "description": "tolerance_stack: 公差项数组 [{\"id\",\"mate_id\"|\"part\",\"field\"|\"param\",\"tol_mm\"}]"},
            "measurement": {**_JSON,
                            "description": "tolerance_stack: 测量项 {\"kind\":\"port_distance\"|\"clearance\"|\"bbox\", ...}"},
            "monte_carlo": {**_INT, "default": 0,
                            "description": "tolerance_stack: Monte-Carlo 抽样次数（0 表示跳过）"},
            "seed": {**_INT, "default": 42, "description": "tolerance_stack: 随机种子"},
            "fixed_part": {**_STR, "description": "seat_contact: 固定参考零件 id"},
            "moving_part": {**_STR, "description": "seat_contact: 沿轴滑动贴合的零件 id"},
            "axis": {"type": "array", "items": {"type": "number"},
                     "minItems": 3, "maxItems": 3,
                     "description": "seat_contact: 移动零件滑动方向（默认 [0, 0, -1]）"},
            "target_gap_mm": {"type": "number", "default": 0.0,
                              "description": "seat_contact: 贴合后保留的目标间隙 mm"},
            "max_travel_mm": {"type": "number", "default": 200.0,
                              "description": "seat_contact: 最大搜索行程 mm"},
            "target_clearance_mm": {"type": "number", "default": 0.2,
                                    "description": "resolve_collisions: 修复后保留的目标间隙 mm"},
            "max_iters": {**_INT, "default": 8,
                          "description": "resolve_collisions: 最大迭代次数"},
            "commit": {**_BOOL, "default": False,
                       "description": "seat_contact/resolve_collisions: true 时将修复后装配提交为新 model_id"},
        }),
    },
    {
        "name": "atta_seed",
        "description": (
            "ATTA-SEED v1 本地去中心化几何种子库：支持 part（单件）、assembly（装配）与 "
            "macro（可复用局部特征基因）。op=search 按语义标签+四通道表型密码子+以形搜形"
            "两阶段检索（仅返精简卡片）；inspect 查完整参数与质量回执；sprout 萌发为 Spec/"
            "直接构建 model_id；eject 破壳拆回可读 Spec 供魔改；distill/gate 将白板作品"
            "提炼并过统一四关铁血质量门禁（安全/敏感度/LHS压测/四通道重算）后落盘入库。"
        ),
        "inputSchema": _obj({
            "op": {
                "type": "string",
                "enum": ["search", "inspect", "sprout", "eject", "distill",
                         "gate", "delete", "stats", "rebuild_index"],
                "default": "search",
                "description": "search | inspect | sprout | eject | distill | gate | delete | stats | rebuild_index",
            },
            "query": {**_STR, "description": "search: 中英文自然语言关键词"},
            "seed": {**_STR, "description": "inspect/sprout/eject/delete: 种子 16位哈希、名称或完整 AS1:... URI"},
            "kind": {"type": "string", "enum": ["part", "assembly", "macro"],
                     "description": "过滤或指定种子类型：part | assembly | macro"},
            "domain": {**_STR, "description": "工程领域：enclosure/bracket/transmission/fastener/fluid/robotics/optics/architecture/furniture/surface/lattice/organic/consumer/general"},
            "process": {**_STR, "description": "制造工艺：fdm_print/sla/cnc_3axis/injection/sheet_metal/any"},
            "tags": {"type": "array", "items": _STR, "description": "多标签过滤（search）或标注（distill）"},
            "genus": {**_INT, "description": "search: 精确拓扑亏格过滤"},
            "genus_min": {**_INT, "description": "search: 最小亏格"},
            "genus_max": {**_INT, "description": "search: 最大亏格"},
            "symmetry": {**_STR, "description": "search: 旋转对称阶，如 Cinf / C4 / C20"},
            "cavity": {**_STR, "description": "search: 空腔类型 solid_core(0) | open_cavity(1o) | sealed_cavity(1s) | through_passage(1t)"},
            "wall_min_mm": {"type": "number", "description": "search: 最小壁厚下限 mm"},
            "wall_max_mm": {"type": "number", "description": "search: 最小壁厚上限 mm"},
            "similar_to": {"type": ["string", "array", "object"],
                           "description": "search: 以形搜形目标（model_id、种子名/哈希或 12D 表型向量）"},
            "limit": {**_INT, "default": 8, "description": "search: 返回卡片上限（默认 8）"},
            "params": {**_JSON, "description": "sprout/eject: 参数覆盖字典；或 distill 时的参数表"},
            "preset": {**_STR, "description": "sprout/eject: 使用种子内置 preset 名称"},
            "build": {**_BOOL, "default": True, "description": "sprout: true 时直接建模落盘返回 model_id"},
            "register": {**_BOOL, "default": False, "description": "sprout: true 时同时注册到当前会话动态配方表"},
            "quality": {"type": "string", "enum": ["draft", "review", "deliver"], "default": "draft"},
            "name": {**_STR, "description": "distill/gate/sprout: 种子名称或构建产物名"},
            "spec": _SPEC,
            "macro": {**_JSON, "description": "distill/gate: macro 基因定义对象（含 arity/params/features）"},
            "model_id": {**_STR, "description": "distill/gate: 直接从已有工作区 model_id 提炼"},
            "params_schema": {**_JSON, "description": "distill/gate: 显式参数范围 schema {k: {type,default,min,max}}"},
            "summary": {**_STR, "description": "distill/gate: 一句话用途摘要"},
            "constraints": {"type": "array", "items": _STR, "description": "distill/gate: 合法参数约束表达式数组"},
            "presets": {**_JSON, "description": "distill/gate: 精选参数预设字典"},
            "parent": {**_STR, "description": "distill/gate: 父种子 16 位哈希（进化谱系指针）"},
            "genus_rules": {"type": "array", "items": _JSON, "description": "distill/gate: 合法变拓扑规则"},
            "thin_feature": {**_BOOL, "default": False, "description": "distill/gate: 允许小于 0.35mm 的微细薄壁"},
            "dry_run": {**_BOOL, "default": False, "description": "distill: true 时只验货不入库"},
            "check_sensitivity": {**_BOOL, "default": True, "description": "distill/gate: 是否执行参数敏感度检测"},
            "n_lhs": {**_INT, "default": 6, "description": "distill/gate: 拉丁超立方压测样本数"},
            "hub_root": {**_STR, "description": "可选覆盖种子库目录（默认工作区 .atta/seeds）"},
        }),
    },
    {
        "name": "atta_sculpt",
        "description": (
            "Atta 1.3.2beta 精细雕刻、科学微距感知、2.5D 表面画布与四边资产工具："
            "op='sculpt' 执行方案 4 局部 ROI 稀疏窄带 SDF 雕刻 + 端口冻结保护 + Hermite QEF 保棱双轮廓提取；"
            "op='canvas_export' 用离散指数映射（STM）将弯曲局部展平为带红框端口禁区的 2D 毫米画布 PNG；"
            "op='canvas_apply' 将 2D 矢量笔画/高度图/RGB VDM 投影回 3D 表面雕刻；"
            "op='micro_scan' 运行 STM 贴面微距探针、激光断面曲率梳（G1/G2 顺滑评分）与 50ms 纯无头 MatCap 泥塑/斑马纹光学扫描（PNG 自动回传多模态视觉）；"
            "op='quad_asset' 产出真四边形+半锐化折痕+顶点权重+UV 资产（支持纯无头 native 或 Blender OpenVDB/QuadriFlow 后端）并执行回流标尺验收。"
        ),
        "inputSchema": _obj({
            "op": {
                "type": "string",
                "enum": ["sculpt", "canvas_export", "canvas_apply", "micro_scan", "quad_asset"],
                "default": "micro_scan",
                "description": "sculpt | canvas_export | canvas_apply | micro_scan | quad_asset",
            },
            "model_id": {**_STR, "description": "目标模型 id（省略时默认最近模型）"},
            "spec": _SPEC,
            "reference_model_id": {**_STR, "description": "参考基准模型 id（用于 STM 残差、偏差热力图或回流标尺对比）"},
            "ops": {"type": "array", "items": _JSON,
                    "description": "sculpt: 声明式雕刻笔刷列表（smooth_union/smooth_subtract/curve_carve/curve_ridge/clay_blob/inflate/dent/pinch_crease/local_smooth/procedural_micro/relief_2d，单位 mm）"},
            "voxel_size_mm": {"type": "number", "description": "sculpt: 稀疏窄带体素尺寸 mm"},
            "roi_bbox_mm": {"type": "array", "description": "sculpt: 局部精修包围盒 [[xmin,ymin,zmin],[xmax,ymax,zmax]] mm"},
            "freeze_ports": {"type": "array", "items": _JSON,
                             "description": "装配接口冻结保护区 [{\"id\",\"origin\":[x,y,z],\"axis\":[dx,dy,dz],\"radius\":r,\"height\":h,\"falloff\":f}] mm"},
            "freeze_boxes": {"type": "array", "items": _JSON,
                             "description": "冻结保护盒 [{\"min\":[...],\"max\":[...],\"falloff\":f}] mm"},
            "qef_lambda": {"type": "number", "default": 0.05, "description": "sculpt: Dual Contouring QEF 正则化系数"},
            "sharp_angle_deg": {"type": "number", "default": 35.0, "description": "sculpt: 锐利折痕提取二面角阈值 deg"},
            "clamp_margin": {"type": "number", "default": 0.0, "description": "sculpt: QEF 单元格钳位余量（0.0=安全内缩防细槽自交）"},
            "post_smooth_iters": {**_INT, "default": 2, "description": "sculpt: 保特征纯切向光顺迭代次数（0 禁用，消除体素等高线阶梯纹且零体积收缩）"},
            "reproject_sdf": {**_BOOL, "default": False, "description": "sculpt: 光顺后是否显式牛顿回投影到三线性 SDF=0"},
            "base_tag": {**_STR, "default": "base", "description": "sculpt: 基础主体语义标签名（配合 op.tag 实现跨部件平滑权重扩散）"},
            "band_voxels": {**_INT, "default": 3, "description": "sculpt: 窄带半宽体素层数（2..12）"},
            "max_bricks": {**_INT, "default": 16000, "description": "sculpt: 8x8x8 稀疏砖块上限"},
            "center_mm": {"type": "array", "items": {"type": "number"}, "description": "STM/canvas: 曲面目标中心点 [x,y,z] mm"},
            "radius_mm": {"type": "number", "description": "STM/canvas: 展平半径 mm"},
            "up_hint": {"type": "array", "items": {"type": "number"}, "description": "STM/canvas: 切空间上方向参考矢量"},
            "canvas_spec": {**_JSON, "description": "canvas_apply: canvas_export 返回的坐标帧规格（省略时按 center_mm/radius_mm 自动建立）"},
            "strokes": {"type": "array", "items": _JSON, "description": "canvas_apply: 2D 矢量雕刻指令（line/polyline/arc/circle/rect/polygon/noise，单位 mm）"},
            "heightmap": {"type": ["string", "array"],
                          "description": "canvas_apply: 2D 高度图/VDM 的 PNG 路径或数值二维数组"},
            "depth_mm": {"type": "number", "default": 2.0, "description": "canvas_apply: 位移最大深度 mm"},
            "canvas_mode": {"type": "string", "enum": ["mesh", "sdf"], "default": "mesh",
                            "description": "canvas_apply: mesh（自适应局部细分位移）| sdf（投影入稀疏 SDF）"},
            "vdm": {**_BOOL, "default": False, "description": "canvas_apply: true 时按切空间 RGB 矢量位移图（支持倒扣）解析"},
            "max_edge_mm": {"type": "number", "description": "canvas_apply: 局部 ROI 自适应细分最大边长 mm"},
            "edge_falloff": {"type": "number", "default": 0.15, "description": "canvas_apply: 画布边缘柔化衰减比例"},
            "channels": {"type": ["string", "array"],
                         "description": "micro_scan: 诊断通道 stm | laser | optical | all（默认全部）"},
            "grid_res": {**_INT, "default": 48, "description": "micro_scan/stm: STM 采样网格分辨率"},
            "plane_origin_mm": {"type": "array", "items": {"type": "number"}, "description": "micro_scan/laser: 激光剖切平面原点 mm"},
            "plane_normal": {"type": "array", "items": {"type": "number"}, "description": "micro_scan/laser: 激光剖切平面法向"},
            "roi_center_mm": {"type": "array", "items": {"type": "number"}, "description": "micro_scan: 局部聚焦中心 mm"},
            "roi_radius_mm": {"type": "number", "description": "micro_scan: 局部聚焦半径 mm"},
            "views": {"type": ["string", "array"], "description": "optical: 视角列表（iso/front/top/right 等）"},
            "modes": {"type": ["string", "array"], "description": "optical: 渲染诊断模式（matcap/zebra/curvature/deviation）"},
            "res": {**_INT, "default": 384, "description": "optical/canvas: 图像分辨率像素"},
            "zebra_freq": {"type": "number", "default": 10.0, "description": "optical/zebra: 斑马纹条纹频率"},
            "backend": {"type": "string", "enum": ["auto", "native", "blender"], "default": "auto",
                        "description": "quad_asset: 后端选择 auto | native（纯无头）| blender（OpenVDB+QuadriFlow）"},
            "refine": {**_JSON, "description": "quad_asset: 精修参数（voxel_size_mm/smooth_iters/subsurf_levels/quadriflow/target_faces/preserve_sharp）"},
            "exports": {**_JSON, "description": "quad_asset: 导出路径字典 {\"obj\":..., \"glb\":..., \"blend\":...}"},
            "crease_angle_deg": {"type": "number", "default": 35.0, "description": "quad_asset: 折痕边提取角度阈值 deg"},
            "uv_mode": {"type": "string", "enum": ["smart", "angle", "box", "none"], "default": "smart",
                        "description": "quad_asset: UV 展开模式"},
            "port_tol_mm": {"type": "number", "default": 0.5, "description": "端口冻结漂移验收容差 mm"},
            "max_hausdorff_mm": {"type": "number", "description": "quad_asset: 可选包络最大 Hausdorff 漂移上限 mm"},
            "optical": {**_BOOL, "default": False, "description": "true 时顺带生成 50ms 泥塑/斑马纹 PNG 供多模态查看"},
            "commit": {**_BOOL, "default": False, "description": "true 时将雕刻/精修产物提交为工作区新 model_id"},
            "name": {**_STR, "description": "提交产物名称"},
            "outdir": {**_STR, "description": "诊断 PNG / 导出文件目录"},
        }),
    },
]

_VERSION_TAG = "[Atta v%s] " % VERSION
for _tool in TOOLS:
    _desc = str(_tool["description"]).lstrip()
    if _desc.startswith("[Atta"):
        _desc = _desc.partition("]")[2].lstrip()
    _tool["description"] = _VERSION_TAG + _desc

TOOL_NAMES: tuple[str, ...] = tuple(t["name"] for t in TOOLS)
TOOL_BY_NAME: dict[str, dict] = {t["name"]: t for t in TOOLS}

#: Long-running tools get a host-side default; callers may override with
#: ``call_tool(..., timeout=...)``.
DEFAULT_TIMEOUTS: dict[str, float] = {
    "atta_model": 600.0,
    "atta_variant": 1200.0,
    "atta_preview": 3600.0,
    "atta_deliver": 600.0,
    "atta_run": 1800.0,
    "atta_assembly": 600.0,
    "atta_seed": 300.0,
    "atta_sculpt": 600.0,
}

_KNOWN_LIST = ", ".join(TOOL_NAMES)


# --------------------------------------------------------------------------- #
# Argument / error plumbing
# --------------------------------------------------------------------------- #


def _schema_keys(name: str) -> set[str]:
    tool = TOOL_BY_NAME.get(name) or {}
    props = (tool.get("inputSchema") or {}).get("properties") or {}
    return set(props)


def _clean_args_with_warnings(name: str, arguments: Any) -> tuple[dict, list[dict]]:
    if arguments is None:
        return {}, []
    if not isinstance(arguments, dict):
        raise AttaError(
            "bad_arguments",
            "arguments must be a JSON object, got %s" % type(arguments).__name__,
            path="arguments",
            fix='pass {"key": value}',
        )
    keys = _schema_keys(name)
    cleaned: dict[str, Any] = {}
    warnings: list[dict] = []
    valid_hint = ", ".join(sorted(keys)) or "(none)"
    for k, v in arguments.items():
        if k not in keys:
            warnings.append({
                "code": "ignored_argument",
                "argument": str(k),
                "path": str(k),
                "message": "unknown argument %r for %s was ignored" % (k, name),
                "fix": "valid arguments for %s: %s" % (name, valid_hint),
            })
            continue
        if v is not None:
            cleaned[k] = v
    return cleaned, warnings


def _clean_args(name: str, arguments: Any) -> dict:
    cleaned, _ = _clean_args_with_warnings(name, arguments)
    return cleaned


#: A failure without a patch is a dead end for an agent.  When an error carries
#: no ``fix`` of its own we substitute the best generic patch for its family.
_FALLBACK_FIX = {
    "bad_arguments": "call atta_catalog (or atta_spec op='schema') and copy the "
                     "field names from the schema instead of guessing",
    "engine_unavailable": "run atta_doctor; if atta.engine is missing, "
                          "pip install -e . (or -e '.[all]') in the Atta checkout",
    "timeout": "raise the host timeout, or split the work (model draft -> "
               "preview one view) so no single call is long",
    "file_not_found": "call atta_model / atta_preview first so the artifact "
                      "exists, then retry with an absolute path",
    "internal_error": "run atta_doctor --deep, then retry the same call with "
                      "the minimal args needed to reproduce",
}


def _error_from(exc: BaseException) -> dict:
    """Normalise any exception into {code, message, path, fix}."""
    if isinstance(exc, AttaError):
        payload = exc.to_dict()
        code = str(payload.get("code") or "atta_error")
        out = {
            "code": code,
            "message": str(payload.get("message") or exc),
            "path": payload.get("path"),
            # An AttaError may carry fix=None.  An agent cannot act on that, so
            # fall back to the family patch rather than shipping a null.
            "fix": payload.get("fix") or _FALLBACK_FIX.get(
                code, "run atta_doctor, then retry with the minimal args"),
        }
        if "details" in payload:
            out["details"] = payload["details"]
        return out

    if isinstance(exc, ModuleNotFoundError) and (
            exc.name in {"atta.engine", "atta"} or "atta.engine" in str(exc)):
        return {
            "code": "engine_unavailable",
            "message": "atta.engine is not available: %s" % exc,
            "path": "atta.engine",
            "fix": "实现 atta/engine.py（见 docs/INTERFACES.md 的 Engine 签名），"
                   "或 pip install -e . 后确认 import atta.engine 可用",
        }
    if isinstance(exc, TimeoutError):
        return {
            "code": "timeout",
            "message": str(exc) or "operation timed out",
            "path": None,
            "fix": "提高 timeout，或把任务拆小；Blender 渲染/导出可能确实需要更久",
        }
    if isinstance(exc, FileNotFoundError):
        return {
            "code": "file_not_found",
            "message": str(exc),
            "path": getattr(exc, "filename", None),
            "fix": "检查路径是否存在，或先运行 atta_model / atta_preview 生成产物",
        }
    if isinstance(exc, (ValueError, TypeError, KeyError)):
        return {
            "code": "bad_arguments",
            "message": "%s: %s" % (type(exc).__name__, exc),
            "path": None,
            "fix": "对照 atta_catalog 的 schema 修正参数类型/取值",
        }
    return {
        "code": "internal_error",
        "message": "%s: %s" % (type(exc).__name__, exc),
        "path": None,
        "fix": "这是引擎内部错误；先用 atta_doctor 自检，再带 args 复现",
    }


def _engine():
    """Import atta.engine lazily so the contract is testable standalone."""
    try:
        return importlib.import_module("atta.engine")
    except Exception as exc:  # noqa: BLE001 - converted to a value below
        raise AttaError(
            "engine_unavailable",
            "atta.engine is not available: %s" % exc,
            path="atta.engine",
            fix="实现 atta/engine.py（见 docs/INTERFACES.md 的 Engine 签名），"
                "或 pip install -e . 后确认 import atta.engine 可用",
        ) from exc


# --------------------------------------------------------------------------- #
# Handlers (one per tool)
# --------------------------------------------------------------------------- #


def _doctor(engine, args: dict) -> Any:
    return engine.doctor(deep=bool(args.get("deep", False)))


#: One short line per recipe in the default (index) catalogue.
_CATALOG_SUMMARY_KEYS = ("id", "name", "tags", "n_params", "expected_genus",
                         "material")
#: Longest one-line summary kept in the index (full text via recipe=<id>).
_CATALOG_SUMMARY_CHARS = 72
#: Recipe ids shown per index page.  The index is the payload an agent reads
#: before it has picked a target, so it stays small and says how to page.
_CATALOG_PAGE = 14


def _one_line(text: Any, limit: int = _CATALOG_SUMMARY_CHARS) -> str | None:
    """First sentence/clause of a description, cut on a word-ish boundary."""
    if not isinstance(text, str):
        return None
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    cut = flat[:limit]
    for sep in ("。", "；", "，", ". ", "; ", ", "):
        pos = cut.rfind(sep)
        if pos >= limit // 2:
            return cut[:pos + len(sep)].rstrip()
    return cut.rstrip() + "…"


def _lean_features(features: Any) -> Any:
    """Just the op names.  Arg names for one op come from ``feature=<op>``.

    A 25-op table of arg lists costs ~2 KB for information an agent needs only
    *after* it has chosen an op and is writing a graph, so the index keeps the
    vocabulary and pushes the schema behind a filter.
    """
    if not isinstance(features, dict):
        return features
    return sorted(features)
#: Fields that are already small and are what an agent needs to plan a build.
_CATALOG_KEEP_KEYS = ("version", "recipes", "features", "constraints", "solve",
                      "assembly", "perception", "views", "formats", "units",
                      "qualities", "quality_profiles", "finish", "verbs",
                      "loops", "materials")
#: Materials ship full PBR blocks; the index only needs name/label/category.
_MATERIAL_SUMMARY_KEYS = ("name", "label", "category")


def _catalog_index(full: dict, limit: int = _CATALOG_PAGE) -> dict:
    """Compact catalogue: what an agent needs to *choose*, nothing more.

    The per-recipe parameter schema is the bulk of the payload and only matters
    once a recipe has been chosen, so it moves behind ``recipe=<id>``.  Feature
    prose (``doc``) and material PBR blocks move to ``verbose=true``.  Nothing is
    silent: ``truncated`` / ``total_*`` / ``returned_*`` / ``omitted`` / ``hint``
    state exactly what was left out and how to get it.
    """
    out: dict = {}
    if "version" in full:
        out["version"] = full["version"]
    if "kernel_mode" in full:
        out["kernel_mode"] = full["kernel_mode"]
    if "graph_control_flow" in full:
        out["graph_control_flow"] = full["graph_control_flow"]

    recipes = [r for r in (full.get("recipes") or []) if isinstance(r, dict)]
    page = recipes[:max(0, int(limit))]
    index = []
    for r in page:
        row = {"id": r.get("id")}
        summary = _one_line(r.get("description"))
        if summary:
            row["summary"] = summary
        # genus and param count are the two numbers that decide feasibility.
        if r.get("expected_genus") is not None:
            row["genus"] = r.get("expected_genus")
        if r.get("n_params") is not None:
            row["n_params"] = r.get("n_params")
        index.append(row)
    out["recipes"] = index

    materials = full.get("materials")
    if isinstance(materials, list):
        # name -> label is all an agent needs to pick one; PBR lives in
        # verbose.  A dict keeps 47 entries under 1 KB.
        out["materials"] = {
            m.get("name"): m.get("label") for m in materials
            if isinstance(m, dict) and m.get("name")
        }

    if "features" in full:
        out["features"] = _lean_features(full["features"])
    if "constraints" in full:
        out["constraints"] = sorted(full["constraints"])
    if "solve" in full:
        solve = full["solve"]
        if isinstance(solve, dict):
            out["solve"] = {"metrics": solve.get("metrics"),
                            "strategies": solve.get("strategies")}
        else:
            out["solve"] = solve

    # Small declarative blocks are folded into one container.  They are cheap
    # individually but every top-level key costs the model a scan.
    caps = {}
    for key in ("assembly", "sketch_2d", "perception", "views", "formats", "units",
                "qualities", "quality_profiles", "finish", "verbs", "loops"):
        if key in full:
            caps[key] = full[key]
    if caps:
        out["capabilities"] = caps

    out["truncated"] = len(page) < len(recipes) or True
    out["total_recipes"] = len(recipes)
    out["returned_recipes"] = len(index)
    out["omitted"] = ["recipes[].params", "recipes[].constraints",
                      "recipes[].description", "features[].doc",
                      "features[].arity", "materials[].pbr"]
    out["hint"] = ('某个 recipe 的完整参数用 atta_catalog(recipe="<id>")；'
                   '缺的 recipe 用 offset= 翻页；全量用 verbose=true')
    if len(page) < len(recipes):
        out["next_offset"] = len(page)
    return out


def _catalog_selected(full: dict, wanted: list[str]) -> dict:
    """Full parameter schema for the requested recipes only."""
    recipes = {r.get("id"): r for r in (full.get("recipes") or [])
               if isinstance(r, dict)}
    found, missing = [], []
    for rid in wanted:
        key = str(rid)
        if key in recipes:
            found.append(recipes[key])
        else:
            missing.append(key)
    out: dict = {"version": full.get("version"), "recipes": found}
    if missing:
        out["missing"] = missing
        out["missing_hint"] = ("unknown recipe id(s); call atta_catalog with no "
                               "arguments to list valid ids")
    if "features" in full:
        out["features"] = full["features"]
    if "constraints" in full:
        out["constraints"] = full["constraints"]
    if "solve" in full:
        out["solve"] = full["solve"]
    out["hint"] = "只返回被请求的 recipe 的完整参数；其余 recipe 用 index 查询"
    return out


def _catalog(engine, args: dict) -> Any:
    verbose = bool(args.get("verbose", False))
    wanted = args.get("recipe")
    wanted_feature = args.get("feature")

    def _full() -> Any:
        return engine.catalog(verbose=True)

    if wanted_feature:
        full = _full()
        features = full.get("features") if isinstance(full, dict) else None
        if not isinstance(features, dict):
            # Unknown engine shape: never reshape something we do not recognise.
            return full
        op = str(wanted_feature).strip()
        if op not in features:
            raise AttaError(
                "bad_arguments", "unknown feature op: %r" % op,
                path="feature",
                fix="use one of: %s" % ", ".join(sorted(features)),
            )
        return {"feature": op, "schema": features[op],
                "hint": "其余 op 用 atta_catalog 默认索引（features 列出全部 op 名）"}
    if wanted:
        ids = [wanted] if isinstance(wanted, str) else list(wanted)
        ids = [str(x) for x in ids if x]
        # A filtered lookup needs the full recipe records even when the caller
        # did not ask for verbose.
        full = _full()
        if not isinstance(full, dict) or "recipes" not in full:
            return full
        return _catalog_selected(full, ids)
    if verbose:
        full = engine.catalog(verbose=True)
        if isinstance(full, dict):
            # Explicitly requested, so nothing is removed — but an agent that
            # reached for it by reflex gets an honest size warning plus the
            # cheap path out, appended rather than dropped.
            import json as _json
            kb = len(_json.dumps(full, ensure_ascii=False)) // 1024
            full = dict(full)
            full["warning"] = (
                "verbose=true returned the full catalogue (~%d KB). Prefer "
                "atta_catalog(recipe=\"<id>\") or feature=\"<op>\" next time." % kb)
        return full
    full = engine.catalog(verbose=False)
    if not isinstance(full, dict) or "recipes" not in full:
        # A host/test double with a different shape: pass it straight through so
        # the envelope contract stays the only thing we guarantee.
        return full
    offset = args.get("offset")
    if offset:
        try:
            start = max(0, int(offset))
        except (TypeError, ValueError):
            raise AttaError("bad_arguments", "offset must be an integer",
                            path="offset", fix="pass offset=30 (next_offset)")
        recipes = [r for r in (full.get("recipes") or []) if isinstance(r, dict)]
        page = recipes[start:start + _CATALOG_PAGE]
        out = _catalog_index({**full, "recipes": page})
        out["offset"] = start
        out["total_recipes"] = len(recipes)
        nxt = start + len(page)
        if nxt < len(recipes):
            out["next_offset"] = nxt
        else:
            out.pop("next_offset", None)
        return out
    return _catalog_index(full)


def _spec(engine, args: dict) -> Any:
    op = str(args.get("op") or "validate").strip().lower()
    allowed = {"validate", "propose", "compile", "schema", "patch", "preflight", "sketch"}
    if op not in allowed:
        raise AttaError(
            "bad_arguments",
            "unknown spec op: %r" % op,
            path="op",
            fix="use one of: %s" % ", ".join(sorted(allowed)),
        )
    kwargs: dict[str, Any] = {
        "spec": args.get("spec"),
        "op": op,
        "assume": bool(args.get("assume", False)),
    }
    if op == "patch" or args.get("patches") is not None:
        kwargs["patches"] = args.get("patches")
    return engine.spec(**kwargs)


def _model(engine, args: dict) -> Any:
    return engine.model(
        recipe=args.get("recipe"),
        spec=args.get("spec"),
        params=args.get("params"),
        patches=args.get("patches"),
        preset=args.get("preset") or "nominal",
        quality=args.get("quality") or "draft",
        name=args.get("name"),
        material=args.get("material"),
        finish=args.get("finish"),
    )


def _variant(engine, args: dict) -> Any:
    count = int(args.get("count", 6))
    if count < 1:
        raise AttaError("bad_arguments", "count must be >= 1",
                        path="count", fix="pass count >= 1")
    seed = int(args.get("seed", 42))
    return engine.variant(
        recipe=args.get("recipe"),
        base=args.get("base"),
        count=count,
        ranges=args.get("ranges"),
        strategy=args.get("strategy") or "lhs",
        seed=seed,
        objective=args.get("objective"),
        constraints=args.get("constraints"),
        quality=args.get("quality") or "draft",
        targets=args.get("targets"),
        max_evaluations=args.get("max_evaluations"),
        tolerance=(float(args["tolerance"]) if args.get("tolerance") is not None
                   else 1e-6),
        initial=args.get("initial"),
        pareto=bool(args.get("pareto", False)),
        free=args.get("free"),
        fixed=args.get("fixed"),
        solve=bool(args.get("solve", False)),
        spec=args.get("spec"),
        algebraic_constraints=args.get("algebraic_constraints"),
    )


def _describe(engine, args: dict) -> Any:
    views = args.get("views")
    if isinstance(views, str):
        views = [v.strip() for v in views.split(",") if v.strip()]
    return engine.describe(
        model_id=args.get("model_id"),
        probe=args.get("probe"),
        wall=bool(args.get("wall", False)),
        curvature=bool(args.get("curvature", False)),
        perceive=bool(args.get("perceive", False)),
        views=views,
        res=int(args.get("res", 24)),
        sections=args.get("sections"),
        compare_to=args.get("compare_to"),
        trace=bool(args.get("trace", False)),
        channels=args.get("channels"),
        braille=bool(args.get("braille", False)),
    )


def _verify(engine, args: dict) -> Any:
    level = str(args.get("level") or "standard").strip().lower()
    if level not in {"basic", "standard", "strict"}:
        raise AttaError("bad_arguments", "unknown verify level: %r" % level,
                        path="level", fix="use basic | standard | strict")
    return engine.verify(
        model_id=args.get("model_id"),
        level=level,
        constraints=args.get("constraints"),
        reference=args.get("reference"),
    )


def _preview(engine, args: dict) -> Any:
    views = args.get("views")
    if isinstance(views, str):
        views = [v.strip() for v in views.split(",") if v.strip()]
    if views is not None and not isinstance(views, list):
        raise AttaError("bad_arguments", "views must be an array of strings",
                        path="views", fix='pass ["iso","front","top"]')
    return engine.preview(
        model_id=args.get("model_id"),
        views=views,
        res=int(args["res"]) if args.get("res") is not None else None,
        samples=int(args["samples"]) if args.get("samples") is not None else None,
        quality=args.get("quality"),
        mode=args.get("mode") or "beauty",
        outdir=args.get("outdir"),
        lighting=args.get("lighting"),
        background=args.get("background"),
        ground=args.get("ground"),
        lens_mm=(float(args["lens_mm"]) if args.get("lens_mm") is not None else None),
        exposure=(float(args["exposure"]) if args.get("exposure") is not None else None),
        look=args.get("look"),
        materials=args.get("materials"),
        passes=args.get("passes"),
        ortho=args.get("ortho"),
        distance_factor=(float(args["distance_factor"])
                         if args.get("distance_factor") is not None else None),
        reference=args.get("reference"),
        deviation_range_mm=(float(args["deviation_range_mm"])
                            if args.get("deviation_range_mm") is not None else None),
        focus=args.get("focus"),
        aspect=args.get("aspect"),
        focus_padding=(float(args["focus_padding"])
                       if args.get("focus_padding") is not None else None),
    )


def _deliver(engine, args: dict) -> Any:
    formats = args.get("formats")
    if isinstance(formats, str):
        formats = [f.strip() for f in formats.split(",") if f.strip()]
    if formats is not None and not isinstance(formats, list):
        raise AttaError("bad_arguments", "formats must be an array of strings",
                        path="formats", fix='pass ["glb","obj","stl"]')
    return engine.deliver(
        model_id=args.get("model_id"),
        formats=formats,
        outdir=args.get("outdir"),
        allow_degraded=bool(args.get("allow_degraded", False)),
        name=args.get("name"),
        materials=args.get("materials"),
    )


def _run(engine, args: dict) -> Any:
    steps = args.get("steps")
    if steps is None:
        raise AttaError("bad_arguments", "atta_run requires steps",
                        path="steps",
                        fix='pass [{"tool":"atta_model","args":{...}}]')
    if not isinstance(steps, list) or not steps:
        raise AttaError("bad_arguments", "steps must be a non-empty array",
                        path="steps", fix="pass at least one step")
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            raise AttaError("bad_arguments",
                            "steps[%d] must be an object" % index,
                            path="steps[%d]" % index,
                            fix='each step is {"tool": "...", "args": {...}}')
    return engine.run(
        steps=steps,
        stop_on_error=args.get("stop_on_error", True) is not False,
    )


def _conjure(engine, args: dict) -> Any:
    label = args.get("label")
    if not isinstance(label, str) or not label.strip():
        raise AttaError("bad_arguments", "atta_conjure requires a label",
                        path="label",
                        fix='pass label="rifle magazine" or label="一颗星球"')
    style = str(args.get("style") or "neutral").strip().lower()
    from atta import conjure as _conjure_mod
    if style not in _conjure_mod.STYLES:
        raise AttaError("bad_arguments", "unknown style %r" % style,
                        path="style",
                        fix="use one of: " + ", ".join(sorted(_conjure_mod.STYLES)))
    return engine.conjure(
        label,
        seed=int(args.get("seed", 0) or 0),
        style=style,
        size_mm=args.get("size_mm"),
        scale=float(args.get("scale", 1.0) or 1.0),
        constraints=args.get("constraints"),
        build=bool(args.get("build", False)),
        quality=str(args.get("quality") or "draft"),
    )


def _design(engine, args: dict) -> Any:
    rules = args.get("rules")
    if isinstance(rules, str):
        rules = [r.strip() for r in rules.split(",") if r.strip()]
    return engine.design(
        model_id=args.get("model_id"),
        rules=rules,
        target_size_mm=args.get("target_size_mm"),
        min_wall_mm=float(args.get("min_wall_mm", 0.8)),
        max_overhang_deg=float(args.get("max_overhang_deg", 45.0)),
        min_draft_deg=float(args.get("min_draft_deg", 1.0)),
        tool_radius_mm=float(args.get("tool_radius_mm", 3.0)),
        readability_threshold=float(args.get("readability_threshold", 0.90)),
    )


def _assembly(engine, args: dict) -> Any:
    op = str(args.get("op") or "mass_properties").strip().lower()
    allowed = {"mass_properties", "sweep_motion", "tolerance_stack",
               "seat_contact", "resolve_collisions"}
    if op not in allowed:
        raise AttaError("bad_arguments", "unknown assembly op: %r" % op,
                        path="op", fix="use one of: %s" % ", ".join(sorted(allowed)))
    kwargs: dict[str, Any] = {
        "op": op,
        "model_id": args.get("model_id"),
        "spec": args.get("spec"),
        "quality": args.get("quality"),
    }
    for key in ("densities", "gravity_axis", "driver", "tolerances",
                "measurement", "fixed_part", "moving_part", "axis"):
        if key in args:
            kwargs[key] = args[key]
    for key in ("support_band_mm", "clearance_threshold_mm", "tol_mm",
                "target_gap_mm", "max_travel_mm", "target_clearance_mm"):
        if key in args:
            kwargs[key] = float(args[key])
    for key in ("max_nfev", "monte_carlo", "seed", "max_iters"):
        if key in args:
            kwargs[key] = int(args[key])
    for key in ("check_collision", "check_clearance", "commit"):
        if key in args:
            kwargs[key] = bool(args[key])
    return engine.assembly(**kwargs)


def _seed(engine, args: dict) -> dict:
    kwargs: dict[str, Any] = {"op": args.get("op", "search")}
    for key in (
        "query", "seed", "kind", "domain", "process", "tags",
        "symmetry", "cavity", "similar_to", "params", "preset",
        "quality", "name", "spec", "macro", "model_id", "params_schema",
        "summary", "constraints", "presets", "parent", "genus_rules",
        "hub_root",
    ):
        if key in args:
            kwargs[key] = args[key]
    for key in ("genus", "genus_min", "genus_max", "limit", "n_lhs"):
        if key in args:
            kwargs[key] = int(args[key])
    for key in ("wall_min_mm", "wall_max_mm"):
        if key in args:
            kwargs[key] = float(args[key])
    for key in ("build", "register", "thin_feature", "dry_run", "check_sensitivity"):
        if key in args:
            kwargs[key] = bool(args[key])
    return engine.seed(**kwargs)


def _sculpt(engine, args: dict) -> dict:
    kwargs: dict[str, Any] = {"op": args.get("op", "micro_scan")}
    for key in (
        "model_id", "spec", "reference_model_id", "ops", "roi_bbox_mm",
        "freeze_ports", "freeze_boxes", "base_tag", "center_mm", "up_hint",
        "canvas_spec", "strokes", "heightmap", "canvas_mode", "channels",
        "plane_origin_mm", "plane_normal", "roi_center_mm", "views", "modes",
        "backend", "refine", "exports", "uv_mode", "name", "outdir",
    ):
        if key in args:
            kwargs[key] = args[key]
    for key in (
        "voxel_size_mm", "qef_lambda", "sharp_angle_deg", "clamp_margin",
        "radius_mm", "depth_mm", "max_edge_mm", "edge_falloff",
        "roi_radius_mm", "zebra_freq", "crease_angle_deg", "port_tol_mm",
        "max_hausdorff_mm",
    ):
        if key in args:
            kwargs[key] = float(args[key])
    for key in ("post_smooth_iters", "band_voxels", "max_bricks", "grid_res", "res"):
        if key in args:
            kwargs[key] = int(args[key])
    for key in ("reproject_sdf", "vdm", "optical", "commit"):
        if key in args:
            kwargs[key] = bool(args[key])
    return engine.sculpt(**kwargs)


_HANDLERS = {
    "atta_doctor": _doctor,
    "atta_catalog": _catalog,
    "atta_spec": _spec,
    "atta_model": _model,
    "atta_variant": _variant,
    "atta_describe": _describe,
    "atta_verify": _verify,
    "atta_preview": _preview,
    "atta_deliver": _deliver,
    "atta_run": _run,
    "atta_conjure": _conjure,
    "atta_design": _design,
    "atta_assembly": _assembly,
    "atta_seed": _seed,
    "atta_sculpt": _sculpt,
}


# --------------------------------------------------------------------------- #
# Public dispatcher
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Reply ergonomics: cap runaway arrays, keep the readable text first
# --------------------------------------------------------------------------- #

#: Longest list echoed in full.  Beyond this an agent gets a head/tail plus an
#: explicit "truncated" marker instead of thousands of profile points or rays.
MAX_ARRAY = 64
#: Hard cap on a single serialised string field (ASCII blocks stay well under).
MAX_STRING = 20000


def _truncate_array(values: list) -> Any:
    """Keep a prefix/suffix and say so; never silently shrink a payload."""
    n = len(values)
    if n <= MAX_ARRAY:
        return values
    head = MAX_ARRAY // 2
    tail = MAX_ARRAY - head
    return {
        "truncated": True,
        "n_total": n,
        "n_shown": MAX_ARRAY,
        "note": "array truncated; %d of %d items elided — use a probe/describe "
                "call with a narrower window instead of reading this in full"
                % (n - MAX_ARRAY, n),
        "head": values[:head],
        "tail": values[-tail:],
    }


def _compact(value: Any, depth: int = 0, key: str | None = None) -> Any:
    """Recursively bound array/string size without renaming any field.

    Also the last line of defence for JSON serialisability: the kernel may hand
    back private helpers (``subject._points`` is an ndarray) or bare numpy
    scalars.  A payload that json.dumps cannot encode would kill the CLI/MCP
    reply *after* the work was done, so private keys are dropped and array-likes
    are converted here rather than letting the protocol boundary raise.
    """
    if depth > 12:
        return value
    # numpy arrays/scalars: tolist() is the documented lossless projection.
    tolist = getattr(value, "tolist", None)
    if callable(tolist) and not isinstance(value, (str, bytes, dict, list, tuple)):
        try:
            value = tolist()
        except Exception:  # noqa: BLE001 - a value we cannot project is dropped
            return None
    if isinstance(value, dict):
        # Underscore keys are private payload helpers (e.g. the subject point
        # cloud the solver consumes), never part of the agent-facing contract.
        return {k: _compact(v, depth + 1, k) for k, v in value.items()
                if not (isinstance(k, str) and k.startswith("_"))}
    if isinstance(value, (list, tuple)):
        # ``images`` drives host attachment lookup (MCP content blocks, the DSH
        # plugin's collectImages); ``files`` is a tiny artifact list.  Both must
        # stay plain lists.  ``steps``/``checks``/``issues`` stay lists too, but
        # their *contents* are still compacted: a run step can embed a whole spec
        # (rings, profile point lists) and would otherwise bypass truncation.
        if key in ("images", "files", "features"):
            return list(value)
        if key in ("steps", "checks", "issues"):
            return [_compact(v, depth + 1, None) for v in value]
        # A list of scalars is data; a list of objects is a record table.
        if len(value) > MAX_ARRAY:
            return _truncate_array(list(value))
        return [_compact(v, depth + 1, key) for v in value]
    if isinstance(value, str) and len(value) > MAX_STRING:
        return value[:MAX_STRING] + ("\n...[truncated %d chars]"
                                     % (len(value) - MAX_STRING))
    return value


#: Keys whose payload an agent reads first; hoisting them keeps the human-facing
#: text (one-line fact card, verdict, fix) ahead of large structured blobs.
_FIRST_KEYS = ("status", "verdict", "ok", "one_line", "text", "model_id", "next")


def _text_first(data: Any) -> Any:
    """Reorder a result dict so the short readable keys lead.  Values unchanged."""
    if not isinstance(data, dict):
        return data
    head = {k: data[k] for k in _FIRST_KEYS if k in data}
    if not head:
        return data
    head.update({k: v for k, v in data.items() if k not in head})
    return head


def _ergonomic(tool: str, data: Any) -> Any:
    """Apply the reply-ergonomics pass.  Additive only: no key is renamed."""
    data = _compact(data)
    # Hoist the readable line *before* reordering: adding it afterwards would
    # append it past the blobs, which is exactly what text-first is meant to
    # prevent.
    if isinstance(data, dict) and not data.get("one_line"):
        one = None
        facts = data.get("facts")
        if isinstance(facts, dict):
            one = facts.get("one_line")
        if not one:
            pack = data.get("perception")
            if isinstance(pack, dict):
                one = pack.get("text")
        if isinstance(one, str) and one:
            data = {**data, "one_line": one}
    return _text_first(data)


def _envelope(tool: str, ok: bool, data: Any, error: dict | None,
              started: float, warnings: list[dict] | None = None) -> dict:
    out = {
        "ok": bool(ok),
        "tool": tool,
        "data": data,
        "error": error,
        "ms": round((time.perf_counter() - started) * 1000.0, 3),
    }
    if warnings:
        out["warnings"] = list(warnings)
    return out


def _run_with_timeout(fn, timeout: float, name: str):
    if timeout <= 0:
        raise AttaError("bad_arguments", "timeout must be > 0",
                        path="timeout", fix="pass seconds > 0")
    box: dict[str, Any] = {}

    def runner():
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - re-raised in caller
            box["error"] = exc

    # Daemon thread: an unkillable engine call must not pin the process after a
    # timeout response has already been returned.
    thread = threading.Thread(target=runner, name="atta-%s" % name, daemon=True)
    thread.start()
    thread.join(float(timeout))
    if thread.is_alive():
        raise AttaError(
            "timeout",
            "%s exceeded %.1fs" % (name, float(timeout)),
            path="timeout",
            fix="提高 timeout 或拆分任务；预渲染/preview 可能需要更久",
        )
    if "error" in box:
        raise box["error"]
    return box.get("value")


def call_tool(name: str, args: Any = None, timeout: float | None = None) -> dict:
    """Call one Atta tool and always return the structured envelope."""
    started = time.perf_counter()
    tool_name = str(name)

    if tool_name not in TOOL_BY_NAME:
        return _envelope(tool_name, False, None, {
            "code": "unknown_tool",
            "message": "unknown tool: %r (known: %s)" % (tool_name, _KNOWN_LIST),
            "path": "tool",
            "fix": "use one of: %s" % _KNOWN_LIST,
        }, started)

    with _CALL_LOCK:
        warnings: list[dict] = []
        try:
            clean, warnings = _clean_args_with_warnings(tool_name, args)
            engine = _engine()
            handler = _HANDLERS[tool_name]
            if timeout is None:
                data = handler(engine, clean)
            else:
                data = _run_with_timeout(
                    lambda: handler(engine, clean), float(timeout), tool_name)
            return _envelope(tool_name, True, _ergonomic(tool_name, data),
                             None, started, warnings=warnings)
        except Exception as exc:  # noqa: BLE001 - the protocol gets values only
            return _envelope(tool_name, False, None, _error_from(exc),
                             started, warnings=warnings)


def tool_schemas() -> list[dict]:
    """MCP ``tools/list`` shape: name / description / inputSchema."""
    return [
        {
            "name": t["name"],
            "description": t["description"],
            "inputSchema": copy.deepcopy(t["inputSchema"]),
        }
        for t in TOOLS
    ]


# --------------------------------------------------------------------------- #
# Image discovery (MCP content blocks)
# --------------------------------------------------------------------------- #


def _iter_image_records(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == "images" and isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        yield item
            else:
                yield from _iter_image_records(value)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_image_records(item)


def _existing_png(raw: Any) -> Path | None:
    if not raw:
        return None
    path = Path(str(raw))
    candidates = [path] if path.is_absolute() else [
        Path.cwd() / path,
        Path(__file__).resolve().parents[2] / path,
    ]
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved.is_file() and resolved.suffix.lower() == ".png":
            return resolved
    return None


def images_for_result(result: Any, max_images: int = 3) -> list[dict]:
    """Recursively find ``images[].path`` PNGs and read them as base64.

    Returns records ``{"path", "mime_type", "data_base64"}``.  Silent about
    missing/unreadable files: an MCP response must still carry the JSON facts.
    """
    limit = int(max_images)
    if limit <= 0:
        return []
    out: list[dict] = []
    seen: set[str] = set()
    for record in _iter_image_records(result):
        raw = (record.get("abs_path") or record.get("path")
               or record.get("file"))
        path = _existing_png(raw)
        if path is None or str(path) in seen:
            continue
        try:
            if path.stat().st_size > 20 * 1024 * 1024:
                continue
            data = path.read_bytes()
        except OSError:
            continue
        seen.add(str(path))
        out.append({
            "path": str(path),
            "mime_type": "image/png",
            "data_base64": base64.b64encode(data).decode("ascii"),
        })
        if len(out) >= limit:
            break
    return out
