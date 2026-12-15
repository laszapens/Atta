# -*- coding: utf-8 -*-
"""Self-contained, orthographic mesh inspector for an offline browser."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import time

from atta.errors import AttaError

__all__ = ["viewer_html", "export_viewer"]


def _color_buffers(parts, material_map):
    """Use the same linear palette as GLB. Split only vertices shared across zones."""
    import numpy as np

    from ..appearance import material_slots, vertex_factors

    vertices, triangles, colors = [], [], []
    offset = 0
    for entry in parts:
        mesh = entry["mesh"]
        slots, ids = material_slots(mesh, entry["material"], entry.get("material_map", material_map))
        palette = np.array([[*m["base_color"], m["alpha"]] for m in slots.values()], dtype=np.float32)
        if len(slots) == 1:
            source = slice(None)
            faces = mesh.faces
            rgba = np.repeat(palette, len(mesh.verts), axis=0)
        else:
            keys = mesh.faces * len(slots) + ids[:, None]
            unique, inverse = np.unique(keys.ravel(), return_inverse=True)
            source, slot = np.divmod(unique, len(slots))
            faces = inverse.reshape(-1, 3)
            rgba = palette[slot]
        factors = vertex_factors(mesh)
        if factors is not None:
            rgba *= factors[source]
        vertices.append(mesh.verts[source])
        triangles.append(faces + offset)
        colors.append(np.rint(rgba * 255.).astype(np.uint8))
        offset += len(rgba)
    return np.vstack(vertices), np.vstack(triangles), np.vstack(colors)


def _model_data(mesh, metadata, verify, *, parts=None, material=None, material_map=None,
                bake_ao=False) -> dict:
    import numpy as np

    from .export import _bake_parts, _has_appearance, _normalize_parts

    meta = metadata or {}
    if material is None:
        material = meta.get("material")
    if material_map is None:
        material_map = meta.get("material_map")
    entries = _normalize_parts(mesh, material=material, parts=parts)
    if bake_ao:
        entries = _bake_parts(entries)
    attributes = {}
    if _has_appearance(entries, material_map):
        vertices, triangles, colors = _color_buffers(entries, material_map)
        attributes["colors"] = base64.b64encode(colors.tobytes()).decode("ascii")
        attributes["vertex_count"] = sum(len(entry["mesh"].verts) for entry in entries)
    else:
        if parts is not None and mesh is None:
            from ..mesh import concat

            mesh = concat([entry["mesh"] for entry in entries])
        vertices, triangles = mesh.verts, mesh.faces
    vertices = np.asarray(vertices, dtype=np.float64) * 1000.0
    triangles = np.asarray(triangles)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
            or triangles.ndim != 2 or triangles.shape[1] != 3
            or triangles.dtype.kind not in "iu" or triangles.min() < 0
            or triangles.max() >= len(vertices)):
        raise AttaError("invalid_mesh", "viewer requires finite vertices and valid triangles", path="mesh")

    low, high = vertices.min(axis=0), vertices.max(axis=0)
    center = (low + high) * 0.5
    size = high - low
    # Subtract the origin in double precision to preserve details on offset parts.
    positions = np.asarray(vertices - center, dtype="<f4")
    if not np.isfinite(positions).all():
        raise AttaError("invalid_mesh", "mesh exceeds viewer coordinate range", path="mesh")
    faces = np.asarray(triangles, dtype="<u4")
    receipt = verify or {}
    checks = receipt.get("checks") or []
    evaluated = [c for c in checks if not c.get("skipped")]
    return {
        **attributes,
        "triangle_count": len(faces),
        "model": {k: meta.get(k) for k in (
            "model_id", "name", "kind", "quality", "material", "mesh_hash", "spec_hash", "version",
        )},
        "units": "mm",
        "bbox_mm": {"min": low.tolist(), "max": high.tolist(), "center": center.tolist(),
                    "size": size.tolist(), "diag_mm": float(np.linalg.norm(size))},
        "verify": {
            "verdict": receipt.get("verdict", "unverified"),
            "level": receipt.get("level"),
            "score": receipt.get("score"),
            "checks": len(evaluated),
            "skipped": len(checks) - len(evaluated),
            "passed": sum(bool(c.get("ok")) for c in evaluated),
            "issues": [str(i.get("message") or i.get("code")) if isinstance(i, dict) else str(i)
                       for i in receipt.get("issues") or []],
        },
        "positions": base64.b64encode(positions.tobytes()).decode("ascii"),
        "indices": base64.b64encode(faces.tobytes()).decode("ascii"),
    }


def _embed(data):
    """Embed inert JSON. Never interpolate model names into markup or code."""
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return _HTML.replace("__MODEL_DATA__", payload)


def viewer_html(mesh, *, metadata=None, verify=None, parts=None, material=None, material_map=None,
                bake_ao=False) -> str:
    """Return a self-contained viewer for a mesh or assembly."""
    return _embed(_model_data(mesh, metadata, verify, parts=parts, material=material,
                              material_map=material_map, bake_ao=bake_ao))


def export_viewer(mesh, out_path, *, metadata=None, verify=None, parts=None, material=None,
                  material_map=None, bake_ao=False) -> dict:
    from atta.state import safe_child

    started = time.perf_counter()
    path = Path(out_path).expanduser()
    path = safe_child(path.parent.resolve(), path.name)
    data = _model_data(mesh, metadata, verify, parts=parts, material=material,
                       material_map=material_map, bake_ao=bake_ao)
    path.parent.mkdir(parents=True, exist_ok=True)
    size = path.write_bytes(_embed(data).encode("utf-8"))
    return {
        "format": "viewer_html", "path": str(path), "bytes": size,
        "backend": "webgl2+canvas2d", "units": "mm", "n_tris": data["triangle_count"],
        "ms": round((time.perf_counter() - started) * 1000, 2),
    }


_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Atta · Model inspector</title>
<style>
:root{--paper:#fff;--line:#dce2e6;--ink:#182d3e;--dim:#576c7d;--accent:#145d72;--tint:#e7f3f5;
  --x:#be4933;--y:#257e57;--z:#326cc3;--mono:ui-monospace,Consolas,monospace}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--paper);font:14px/1.45 system-ui,"Segoe UI",sans-serif}
button,select{color:inherit;font:inherit;font-weight:550;cursor:pointer;border:0;background:transparent;
  border-radius:6px;min-height:34px;padding:0 12px}
button:hover,select:hover{background:#edf2f5}
button[aria-pressed=true]{color:#fff;background:var(--ink)}
button:disabled{opacity:.45;cursor:default;background:transparent}
:focus-visible{outline:3px solid #168aac;outline-offset:2px}
button,select,input{accent-color:var(--accent);touch-action:manipulation}
header,.brand,.row,.group,nav,footer{display:flex;align-items:center;gap:10px}
header{height:64px;padding:0 24px;border-bottom:1px solid var(--line);justify-content:space-between}
.brand{font-size:17px;font-weight:800;letter-spacing:.11em}
.brand span{font-size:14px;color:var(--dim);font-weight:500;letter-spacing:0;
  border-left:1px solid var(--line);padding-left:16px;margin-left:5px}
.brand svg{width:30px;fill:var(--accent)}
#renderer,footer,.muted{font-size:12px;color:var(--dim)}
#renderer{font-family:var(--mono)}
main{display:grid;grid-template-columns:minmax(0,1fr) 288px;height:calc(100vh - 64px);height:calc(100dvh - 64px)}
#stage{position:relative;overflow:hidden;isolation:isolate;
  background:radial-gradient(circle,#b6c3cc77 .7px,transparent .9px) 50% 50%/20px 20px,
  radial-gradient(ellipse at 50% 32%,#fcfdfd,#e7edf1);min-height:340px}
#mesh{display:block;width:100%;height:100%;touch-action:none;cursor:grab;outline-offset:-4px}
#mesh:active{cursor:grabbing}
nav{position:absolute;top:20px;left:0;right:0;justify-content:center;pointer-events:none}
.group{border:1px solid var(--line);padding:4px;gap:3px;background:var(--paper);border-radius:10px;
  font-size:13px;pointer-events:auto}
#stage .group{box-shadow:0 2px 5px #162d3e0c,0 5px 16px #162d3e06}
#zoom{position:absolute;left:20px;bottom:20px}
#zoom button{font-size:18px;min-width:32px;padding:0 8px}
#zoom #fit{font-size:13px}
#scale{position:absolute;left:24px;bottom:82px;text-align:center;font:12px var(--mono);
  border:solid var(--dim);border-width:0 1px 2px;height:7px;pointer-events:none}
#scale span{position:relative;top:-19px;white-space:nowrap}
#axes{position:absolute;right:12px;bottom:12px;width:104px;height:104px;pointer-events:none}
footer{position:absolute;bottom:0;left:160px;right:120px;height:82px;justify-content:center;pointer-events:none}
aside{border-left:1px solid var(--line);overflow:auto}
section{padding:21px 22px;border-bottom:1px solid var(--line)}
h1{margin:0 0 5px;overflow-wrap:anywhere;font-size:21px;line-height:1.25;font-weight:650;letter-spacing:-.03em}
h2{margin:0 0 15px;font-size:11px;letter-spacing:.12em;text-transform:uppercase;color:var(--dim)}
#modelId,dd,output{font-family:var(--mono);font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
dl{margin:0;display:grid;grid-template-columns:auto minmax(0,1fr);gap:11px 14px;align-items:center}
dt{color:var(--dim);font-size:13px}
dd{margin:0;text-align:right;font-size:13px}
#dims dd{font-size:15px}
#dims dt{font:bold 13px var(--mono);padding:4px 7px;border-radius:5px;background:#f2f5f7}
#dims dt:nth-of-type(1){color:var(--x)}
#dims dt:nth-of-type(2){color:var(--y)}
#dims dt:nth-of-type(3){color:var(--z)}
#clip button{flex:1}
.row{justify-content:space-between}
.row h2{margin:0}
#clip{margin-top:14px}
#cut{width:100%;margin:14px 0 4px}
#cut:enabled{cursor:ew-resize}
output{font-size:13px;color:var(--accent)}
#limits{font:12px var(--mono);color:var(--dim);min-height:15px}
#verdict{padding:3px 10px;border-radius:12px;background:#fbecd6;color:#8c4c14;
  font-weight:700;font-size:12px;text-transform:capitalize}
#verdict[data-value=pass]{background:#e0f4eb;color:#126342}
#verdict[data-value=fail]{background:#fee4df;color:#9c3226}
#receipt{margin-top:12px}
#issues{padding-left:16px;color:#934321;font-size:13px;overflow-wrap:anywhere}
#issues:empty{display:none}
@media(max-width:1050px){footer{display:none}nav{gap:5px}#modes button{padding:0 8px}}
@media(min-width:816px) and (max-height:850px){
  section{padding:14px 20px}h2{margin-bottom:10px}dl{gap:8px 12px}#receipt{margin-top:9px}
}
@media(min-width:816px) and (max-height:735px){
  section{padding:11px 18px}dl{gap:6px 10px}#clip{margin-top:10px}#cut{margin:10px 0 0}
}
@media(max-width:815px){
  header{height:54px;padding:0 14px}.brand span{display:none}
  main{display:block;height:auto}#stage{height:58vh;height:58dvh}
  aside{border:0;border-top:1px solid var(--line);display:grid;grid-template-columns:1fr 1fr}
  section{padding:16px;min-width:0}section:last-child{grid-column:1/-1}
  #zoom{bottom:12px;left:12px}#scale{bottom:70px;left:15px}#axes{right:3px;bottom:3px}
  nav{top:12px}#clip button{padding:0 6px}
}
@media(max-width:565px){
  nav{flex-wrap:wrap}#modes{font-size:clamp(10px,3vw,12px)}#modes button{padding:0 min(1.3vw,7px)}
  #camera{position:absolute;top:52px;left:12px}#camera select{min-height:27px;font-size:12px;padding:0 5px}
  aside{display:flex;flex-direction:column}h1{font-size:18px}#renderer{font-size:11px}
  section:nth-child(3){order:-1}
}
</style>
</head>
<body>
<header>
  <div class="brand"><svg viewBox="0 0 32 32" aria-hidden="true"><path d="M16 1 30 8.6 16 16 2 8.6Z"/>
    <path d="M2 11 15 18v13L2 24Z" opacity=".7"/><path d="M30 11 17 18v13l13-7Z" opacity=".9"/></svg>
    ATTA <span>Model inspector</span></div>
  <div id="renderer">Offline</div>
</header>
<main>
<div id="stage">
  <canvas id="mesh" tabindex="0" aria-label="3D model. Arrow keys orbit, Shift and arrows pan, plus and minus zoom, Home resets."></canvas>
  <nav aria-label="Viewport controls">
    <div id="modes" class="group" role="group" aria-label="Display mode">
      <button aria-pressed="true">Shaded</button><button aria-pressed="false">Wireframe</button>
      <button aria-pressed="false">Normal</button><button aria-pressed="false">MatCap</button>
      <button aria-pressed="false">Material</button>
    </div>
    <div id="camera" class="group"><select id="view" aria-label="Camera view">
      <option>Isometric</option><option>Front</option><option>Right</option><option>Top</option>
      <option disabled>Custom</option>
    </select></div>
  </nav>
  <div id="scale"><span></span></div>
  <div id="zoom" class="group" role="group" aria-label="Zoom">
    <button id="minus" aria-label="Zoom out">−</button><button id="fit" title="Reset view (Home)">Fit</button>
    <button id="plus" aria-label="Zoom in">+</button>
  </div>
  <canvas id="axes" width="208" height="208" aria-label="XYZ axes"></canvas>
  <footer>Drag to orbit · Shift + drag to pan · Scroll to zoom</footer>
  <noscript>Enable JavaScript in this browser to inspect the embedded model.</noscript>
</div>
<aside aria-label="Model information">
  <section><h1 id="name"></h1><div id="modelId" class="muted"></div></section>
  <section><h2>Bounding dimensions</h2><dl id="dims"></dl></section>
  <section>
    <div class="row"><h2>Clipping plane</h2><output id="offset" for="cut">Off</output></div>
    <div class="group" role="group" aria-label="Clip axis" id="clip">
      <button aria-pressed="true">Off</button><button aria-pressed="false">X</button>
      <button aria-pressed="false">Y</button><button aria-pressed="false">Z</button>
    </div>
    <input id="cut" aria-label="Clipping plane position" type="range" min="0" max="1000" value="500" disabled>
    <div class="row" id="limits"><span></span><span></span></div>
  </section>
  <section><h2>Geometry</h2><dl id="geometry"></dl></section>
  <section><div class="row"><h2>Verification</h2><span id="verdict"></span></div>
    <dl id="receipt"></dl><ul id="issues"></ul>
  </section>
</aside>
</main>
<script id="atta-model" type="application/json">__MODEL_DATA__</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const data = JSON.parse($("atta-model").textContent);
const {model, verify, bbox_mm: box} = data;
function decode(text, Type) {
  const raw = atob(text), bytes = new Uint8Array(raw.length);
  for (let i=0; i<raw.length; ++i) bytes[i] = raw.charCodeAt(i);
  return new Type(bytes.buffer);
}
const positions = decode(data.positions, Float32Array);
const indices = decode(data.indices, Uint32Array);
const colors = data.colors ? decode(data.colors, Uint8Array) : null;
delete data.positions;
delete data.indices;
delete data.colors;
const mm = n => {
  if (Math.abs(n)<1e-9) return "0 mm";
  return Number(Math.abs(n)<.001 ? n.toPrecision(4) : n.toFixed(4)) + " mm";
};
function label(parent, tag, value) {
  const child = document.createElement(tag);
  child.textContent = value;
  $(parent).append(child);
}
function metric(parent, key, value) {
  if (value === null || value === undefined || value === "") return;
  label(parent, "dt", key);
  label(parent, "dd", value);
}
$("name").textContent = model.name || "Model";
document.title = $("name").textContent + " · Atta";
$("modelId").textContent = model.model_id || "";
box.size.forEach((n,i) => metric("dims", "XYZ"[i], mm(n)));
metric("geometry", "Vertices", (data.vertex_count ?? positions.length/3).toLocaleString());
metric("geometry", "Triangles", (indices.length/3).toLocaleString());
metric("geometry", "Material", model.material?.name || model.material);
metric("geometry", "Quality", model.quality);
$("verdict").textContent = verify.verdict;
$("verdict").dataset.value = verify.verdict;
metric("receipt", "Level", verify.level);
metric("receipt", "Checks passed", verify.passed + " / " + verify.checks);
if (verify.skipped) metric("receipt", "Skipped", verify.skipped);
if (verify.score != null) metric("receipt", "Score", Math.round(verify.score*100) + "%");
verify.issues.forEach(issue => label("issues", "li", issue));

// Orthographic coordinates are shared by the GPU and software renderers.
// The basis has rows for screen right, screen up, and the direction to the eye.
let yaw, pitch, zoom, panX, panY, mode=colors ? 4 : 0, axis=-1, cut=0;
$("modes").children[4].disabled=!colors;
Array.from($("modes").children).forEach((b,i)=>b.setAttribute("aria-pressed",String(i===mode)));
const radius = Math.max(box.diag_mm/2, 1e-9);
function basis() {
  const c=Math.cos(yaw), s=Math.sin(yaw), u=Math.cos(pitch), v=Math.sin(pitch);
  return [c,s,0, -s*v,c*v,u, s*u,-c*u,v];
}

function webGL(canvas, gl) {
  const program = gl.createProgram();
  function attach(type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program, shader);
    gl.deleteShader(shader);
  }
  attach(gl.VERTEX_SHADER, `#version 300 es
    layout(location=0) in vec3 position;
    layout(location=1) in vec4 vertexColor;
    uniform mat3 camera;
    uniform vec3 scale;
    uniform vec2 translate;
    uniform vec4 plane;
    out vec3 viewPosition;
    out vec4 albedo;
    out float distanceToCut;
    void main() {
      viewPosition = position * camera;
      albedo = vertexColor;
      distanceToCut = dot(position, plane.xyz) - plane.w;
      gl_Position = vec4(viewPosition * scale + vec3(translate,0.), 1.);
    }`);
  attach(gl.FRAGMENT_SHADER, `#version 300 es
    precision highp float;
    in vec3 viewPosition;
    in vec4 albedo;
    in float distanceToCut;
    uniform int mode;
    out vec4 color;
    void main() {
      vec3 n = normalize(cross(dFdx(viewPosition), dFdy(viewPosition)));
      float width = fwidth(distanceToCut);
      if (distanceToCut > 0.) discard;
      vec3 rgb;
      float alpha = 1.;
      if (mode == 5) {
        rgb = vec3(.075,.19,.28);
      } else if (mode == 4) {
        float key = max(0., dot(n,vec3(-.46,.71,.53)));
        float fill = max(0., dot(n,vec3(.75,.1,.62)));
        float gloss = pow(max(0.,dot(n,vec3(-.26,.41,.87))),30.);
        float rim = pow(max(0.,1.-n.z),3.);
        vec3 lit = albedo.rgb * (.23 + .7*key + .23*fill) + .14*gloss + .12*rim;
        rgb = pow(clamp(lit,0.,1.),vec3(1./2.2));
        alpha = albedo.a;
      } else if (mode == 1) {
        rgb = vec3(.87,.91,.93);
      } else if (mode == 2) {
        rgb = .5 + .5 * (gl_FrontFacing ? n : -n);
      } else if (mode == 3) {
        // A procedural copper material capture in view-normal coordinates.
        vec3 r = reflect(vec3(0.,0.,-1.), n);
        float sheen = smoothstep(-.28,.6,r.y);
        float band = exp(-55. * pow(abs(r.y + .23), 2.));
        float hot = pow(max(0.,dot(r,normalize(vec3(-.6,.5,.65)))),18.);
        rgb = mix(vec3(.37,.17,.11),vec3(.97,.69,.42),sheen);
        rgb += band * vec3(.37,.22,.15) + hot * vec3(.55,.68,.75) + .16 * pow(1.-n.z,2.);
      } else {
        vec3 key = normalize(vec3(-.48,.75,.56));
        float diffuse = max(0.,dot(n,key));
        float gloss = pow(max(0.,dot(n,normalize(key + vec3(0.,0.,1.)))),30.);
        float rim = pow(1.-n.z,3.);
        rgb = vec3(.25,.38,.48) + diffuse*vec3(.48,.43,.37) + .08*n.y
            + gloss*vec3(.31,.33,.32) + rim*vec3(.18,.18,.16);
        if (!gl_FrontFacing) rgb *= .68;
      }
      if (width>0. && -distanceToCut < width*1.25) {
        rgb = vec3(.97,.43,.14);
        alpha = 1.;
      }
      color = vec4(rgb * alpha, alpha);
    }`);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  const uniform = name => gl.getUniformLocation(program,name);
  const camera=uniform("camera"), scale=uniform("scale"), translate=uniform("translate");
  const plane=uniform("plane"), display=uniform("mode");
  function buffer(target, array) {
    const b = gl.createBuffer();
    gl.bindBuffer(target,b);
    gl.bufferData(target,array,gl.STATIC_DRAW);
    return b;
  }
  buffer(gl.ARRAY_BUFFER,positions);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0,3,gl.FLOAT,false,0,0);
  if (colors) {
    buffer(gl.ARRAY_BUFFER,colors);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1,4,gl.UNSIGNED_BYTE,true,0,0);
  }
  const faces = buffer(gl.ELEMENT_ARRAY_BUFFER,indices);
  let edges;
  gl.enable(gl.DEPTH_TEST);
  return (basis, pixels, x, y) => {
    const w=canvas.width, h=canvas.height;
    gl.viewport(0,0,w,h);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniformMatrix3fv(camera,false,basis);
    gl.uniform3f(scale,2*pixels/w,2*pixels/h,-.99/radius);
    gl.uniform2f(translate,2*x/w-1,1-2*y/h);
    gl.uniform4f(plane,+(axis===0),+(axis===1),+(axis===2),axis<0 ? 1 : cut);
    gl.uniform1i(display,mode);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,faces);
    if (mode===1) {
      gl.enable(gl.POLYGON_OFFSET_FILL);
      gl.polygonOffset(1,1);
    }
    gl.drawElements(gl.TRIANGLES,indices.length,gl.UNSIGNED_INT,0);
    if (mode!==1) return;
    gl.disable(gl.POLYGON_OFFSET_FILL);
    if (!edges) {
      const lines = new Uint32Array(2*indices.length);
      for (let i=0,j=0; i<indices.length; i+=3) {
        const a=indices[i], b=indices[i+1], c=indices[i+2];
        lines[j++]=a; lines[j++]=b; lines[j++]=b; lines[j++]=c; lines[j++]=c; lines[j++]=a;
      }
      edges = buffer(gl.ELEMENT_ARRAY_BUFFER,lines);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,edges);
    gl.uniform1i(display,5);
    gl.drawElements(gl.LINES,indices.length*2,gl.UNSIGNED_INT,0);
  };
}

// Software projection with a depth buffer and per-pixel sectioning, including
// triangles straddling the plane. Normals come from the projected depth slopes.
function canvas2D(canvas) {
  const ctx=canvas.getContext("2d"), screen=new Float32Array(positions.length);
  let frame, rgba, depth;
  const byte = n => Math.round(Math.max(0,Math.min(1,n))*255);
  const rgb = (r,g,b) => byte(r) | byte(g)<<8 | byte(b)<<16 | 0xff000000;
  const wire=rgb(.075,.19,.28), paper=rgb(.87,.91,.93), section=rgb(.97,.43,.14);
  function shade(x,y,front) {
    const z=1/Math.hypot(x,y,1);
    x*=z; y*=z;
    if (mode===1) return paper;
    if (mode===2) {
      const sign=front ? .5 : -.5;
      return rgb(.5+sign*x,.5+sign*y,.5+sign*z);
    }
    if (mode===3) {
      const rx=2*x*z, ry=2*y*z, rz=2*z*z-1;
      const t=Math.max(0,Math.min(1,(ry+.28)/.88)), sheen=t*t*(3-2*t);
      const band=Math.exp(-55*(ry+.23)**2);
      const hot=Math.max(0,-.59*rx+.49*ry+.64*rz)**18, rim=.16*(1-z)**2;
      return rgb(.37+.60*sheen+.37*band+.55*hot+rim,
                 .17+.52*sheen+.22*band+.68*hot+rim, .11+.31*sheen+.15*band+.75*hot+rim);
    }
    const d=Math.max(0,-.46*x+.71*y+.53*z), gloss=Math.max(0,-.26*x+.41*y+.87*z)**30;
    const rim=(1-z)**3, light=front ? 1 : .68;
    if (mode===4) {
      const fill=Math.max(0,.75*x+.1*y+.62*z);
      return [(.23+.7*d+.23*fill)/255,.14*gloss+.12*rim];
    }
    return rgb(light*(.25+.48*d+.08*y+.31*gloss+.18*rim),
               light*(.38+.43*d+.08*y+.33*gloss+.18*rim),
               light*(.48+.37*d+.08*y+.32*gloss+.16*rim));
  }
  return (m, pixels, ox, oy) => {
    const w=canvas.width,h=canvas.height;
    if (!frame || frame.width!==w || frame.height!==h) {
      frame=ctx.createImageData(w,h);
      rgba=new Uint32Array(frame.data.buffer);
      depth=new Float32Array(w*h);
    }
    rgba.fill(0); depth.fill(-Infinity);
    for (let i=0; i<positions.length; i+=3) {
      const x=positions[i],y=positions[i+1],z=positions[i+2];
      screen[i]=ox+pixels*(m[0]*x+m[1]*y+m[2]*z);
      screen[i+1]=oy-pixels*(m[3]*x+m[4]*y+m[5]*z);
      screen[i+2]=pixels*(m[6]*x+m[7]*y+m[8]*z);
    }
    for (let i=0; i<indices.length; i+=3) {
      const a=3*indices[i], b=3*indices[i+1], c=3*indices[i+2];
      const da=axis<0 ? -1 : positions[a+axis]-cut;
      const db=axis<0 ? -1 : positions[b+axis]-cut;
      const dc=axis<0 ? -1 : positions[c+axis]-cut;
      if (da>0 && db>0 && dc>0) continue;
      const x=screen[a],y=screen[a+1],z=screen[a+2];
      const ux=screen[b]-x,uy=screen[b+1]-y,uz=screen[b+2]-z;
      const vx=screen[c]-x,vy=screen[c+1]-y,vz=screen[c+2]-z;
      const area=ux*vy-uy*vx;
      if (Math.abs(area)<1e-8) continue;
      const left=Math.max(0,Math.floor(x+Math.min(0,ux,vx)));
      const right=Math.min(w,Math.ceil(x+Math.max(0,ux,vx)));
      const top=Math.max(0,Math.floor(y+Math.min(0,uy,vy)));
      const bottom=Math.min(h,Math.ceil(y+Math.max(0,uy,vy)));
      if (right<=left || bottom<=top) continue;
      const bx=vy/area, by=-vx/area, cx=-uy/area, cy=ux/area;
      const color=shade(-uz*bx-vz*cx,uz*by+vz*cy,area<0);
      const ca=4*indices[i], cb=4*indices[i+1], cc=4*indices[i+2];
      const ea=.75*Math.hypot(bx+cx,by+cy), eb=.75*Math.hypot(bx,by), ec=.75*Math.hypot(cx,cy);
      const width=1.25*(Math.abs(bx*(db-da)+cx*(dc-da))+Math.abs(by*(db-da)+cy*(dc-da)));
      for (let py=top; py<bottom; py++) {
        let wb=bx*(left+.5-x)+by*(py+.5-y), wc=cx*(left+.5-x)+cy*(py+.5-y);
        for (let px=left,k=py*w+left; px<right; px++,k++,wb+=bx,wc+=cx) {
          const wa=1-wb-wc;
          if (wa<0 || wb<0 || wc<0) continue;
          const d=da*wa+db*wb+dc*wc;
          if (d>0) continue;
          const zz=z+uz*wb+vz*wc;
          if (zz<=depth[k]) continue;
          depth[k]=zz;
          const edge=mode===1 && (wa<ea || wb<eb || wc<ec);
          if (-d<width) rgba[k]=section;
          else if (mode===4) {
            let pixel=0;
            for (let j=0;j<4;j++) {
              const value=wa*colors[ca+j]+wb*colors[cb+j]+wc*colors[cc+j];
              const channel=j===3 ? Math.round(value) : byte((value*color[0]+color[1])**(1/2.2));
              pixel |= channel << (8*j);
            }
            rgba[k]=pixel;
          } else rgba[k]=edge ? wire : color;
        }
      }
    }
    ctx.putImageData(frame,0,0);
  };
}

let canvas=$("mesh"), render, pending=false;
function useSoftware() {
  // Once a WebGL context exists, a fresh canvas is needed for a 2D context.
  const replacement=canvas.cloneNode(false);
  canvas.replaceWith(replacement);
  canvas=replacement;
  bindCamera(canvas);
  render=canvas2D(canvas);
  $("renderer").textContent="Offline · Canvas 2D";
  invalidate();
}
function orient(m) {
  const ctx=$("axes").getContext("2d");
  ctx.setTransform(2,0,0,2,0,0);
  ctx.clearRect(0,0,104,104);
  ctx.lineWidth=2;
  ctx.font="bold 11px system-ui";
  ctx.textAlign="center"; ctx.textBaseline="middle";
  for (const i of [0,1,2].sort((a,b)=>m[6+a]-m[6+b])) {
    const x=m[i],y=-m[3+i];
    ctx.strokeStyle=ctx.fillStyle=["#be4933","#257e57","#326cc3"][i];
    ctx.beginPath(); ctx.moveTo(52,52); ctx.lineTo(52+30*x,52+30*y); ctx.stroke();
    ctx.beginPath(); ctx.arc(52+30*x,52+30*y,3,0,2*Math.PI); ctx.fill();
    ctx.fillText("XYZ"[i],52+42*x,52+42*y);
  }
}
function invalidate() {
  if (!pending) {
    pending=true;
    requestAnimationFrame(draw);
  }
}
function draw() {
  pending=false;
  const w=canvas.clientWidth,h=canvas.clientHeight;
  if (!w || !h) return;
  const dpr=Math.min(devicePixelRatio || 1,2);
  const fw=Math.round(w*dpr),fh=Math.round(h*dpr);
  if (fw!==canvas.width || fh!==canvas.height) {
    canvas.width=fw; canvas.height=fh;
  }
  const m=basis();
  const px=zoom*.39*Math.min(w,h)/radius;
  render(m,px*dpr,(w/2+panX)*dpr,(h/2+panY)*dpr);
  orient(m);
  const unit=10**Math.floor(Math.log10(110/px));
  const step=unit*[5,2,1].find(n=>n*unit*px<=110);
  $("scale").style.width=(step*px)+"px";
  $("scale").firstElementChild.textContent=mm(step);
}
function preset(index) {
  [yaw,pitch]=[[Math.PI/4,Math.atan(Math.SQRT1_2)],[0,0],[Math.PI/2,0],[0,Math.PI/2]][index];
  $("view").selectedIndex=index;
  zoom=1; panX=panY=0;
  invalidate();
}
function orbit(dx,dy) {
  yaw-=dx*.008;
  pitch=Math.max(-Math.PI/2,Math.min(Math.PI/2,pitch+dy*.008));
  $("view").selectedIndex=4;
  invalidate();
}
function magnify(factor,x=0,y=0) {
  const old=zoom;
  zoom=Math.max(.08,Math.min(60,zoom*factor));
  panX=x+(panX-x)*zoom/old;
  panY=y+(panY-y)*zoom/old;
  invalidate();
}
function bindCamera(element) {
  let drag=null;
  element.oncontextmenu=e=>e.preventDefault();
  element.onpointerdown=e=>{
    if (drag) return;
    drag={x:e.clientX,y:e.clientY,pan:e.button!==0 || e.shiftKey,id:e.pointerId};
    element.setPointerCapture(e.pointerId);
  };
  element.onlostpointercapture=e=>{if (drag?.id===e.pointerId) drag=null;};
  element.onpointermove=e=>{
    if (drag?.id!==e.pointerId) return;
    const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
    drag.x=e.clientX; drag.y=e.clientY;
    if (drag.pan) {panX+=dx; panY+=dy; invalidate();}
    else orbit(dx,dy);
  };
  element.addEventListener("wheel",e=>{
    e.preventDefault();
    const rect=element.getBoundingClientRect();
    const delta=e.deltaY*(e.deltaMode===1 ? 16 : e.deltaMode===2 ? rect.height : 1);
    magnify(Math.exp(-delta*.0015),e.clientX-rect.left-rect.width/2,e.clientY-rect.top-rect.height/2);
  },{passive:false});
  element.onkeydown=e=>{
    const dir={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
    if (dir) {
      if (e.shiftKey) {panX+=20*dir[0]; panY+=20*dir[1]; invalidate();}
      else orbit(18*dir[0],18*dir[1]);
    } else if (e.key==="Home") preset(0);
    else if (e.key==="+" || e.key==="=") magnify(1.25);
    else if (e.key==="-") magnify(.8);
    else return;
    e.preventDefault();
  };
}
function buttons(id, choose) {
  const options=Array.from($(id).children);
  options.forEach((btn,i)=>btn.onclick=()=>{
    options.forEach(b=>b.setAttribute("aria-pressed",String(b===btn)));
    choose(i);
    invalidate();
  });
}
function updatePlane() {
  const enabled=axis>=0;
  $("cut").disabled=!enabled;
  const fraction=$("cut").valueAsNumber/1000;
  // Match the Float32 mesh at both ends of the slider.
  cut=enabled ? Math.fround(box.size[axis]*(fraction-.5)) : 0;
  const position=enabled ? mm(box.min[axis]+box.size[axis]*fraction) : "Off";
  $("offset").textContent=position;
  $("cut").setAttribute("aria-valuetext",position);
  $("limits").firstElementChild.textContent=enabled ? mm(box.min[axis]) : "";
  $("limits").lastElementChild.textContent=enabled ? mm(box.max[axis]) : "";
  invalidate();
}
buttons("modes",i=>mode=i);
buttons("clip",i=>{axis=i-1; updatePlane();});
$("cut").oninput=updatePlane;
$("view").onchange=e=>preset(e.target.selectedIndex);
$("fit").onclick=()=>preset(0);
$("plus").onclick=()=>magnify(1.25);
$("minus").onclick=()=>magnify(.8);
try {
  const gl=canvas.getContext("webgl2",{antialias:true, alpha:true});
  if (gl) {
    render=webGL(canvas,gl);
    bindCamera(canvas);
    canvas.addEventListener("webglcontextlost",useSoftware,{once:true});
    $("renderer").textContent="Offline · WebGL2";
  } else useSoftware();
} catch (error) {
  console.warn("Using software projection",error);
  useSoftware();
}
if (typeof ResizeObserver==="function") new ResizeObserver(invalidate).observe($("stage"));
else window.addEventListener("resize",invalidate);
preset(0);
</script>
</body>
</html>
"""
