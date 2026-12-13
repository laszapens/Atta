"""WP10 incremental mesh evaluation and exact OCCT topology regressions."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from time import perf_counter

import numpy as np
import pytest

from atta import brep, features, state
from atta.core.kernel import model
from atta.errors import AttaError
from atta.spec import preflight_spec, validate_spec


@pytest.fixture(autouse=True)
def clean_cache():
    features.clear_dag_cache()
    yield
    features.clear_dag_cache()


def test_incremental_gear_sweep():
    rows = [
        dict(id="body", op="extrude", args=dict(loop_xy={"$expr": "gear2d(36, 2)"}, height=6)),
        *[dict(id=name, op="boss", args=dict(center=[x, 0, 5], radius=5, height=10,
               flange_radius=7, flange_height=3, segments=64, hole_radius=2))
          for name, x in [("left", -18), ("right", 18)]],
        dict(id="union", op="union", inputs=["body", "left", "right"]),
        dict(id="slot", op="slot_cut", inputs=["union"],
             args=dict(length=15, width=3, center=[0, 17, 0])),
        dict(id="out", op="hole", inputs=["slot"], args=dict(radius={"$param": "r"})),
    ]
    features.evaluate(rows, {"r": 1})  # warm both kernel and prefix
    assert features.dag_cache_stats()["misses"] == 6

    def sweep(enabled):
        start = perf_counter()
        outputs = [features.evaluate(rows, {"r": r}, use_cache=enabled) for r in range(2, 7)]
        return outputs, perf_counter() - start

    cached, warm = sweep(True)
    stats = features.dag_cache_stats()
    assert (stats["hits"], stats["misses"]) == (25, 11)
    plain, cold = sweep(False)
    assert features.dag_cache_stats() == stats
    assert len({m.hash() for m in cached}) == 5
    for a, b in zip(cached, plain):
        assert a.hash() == b.hash() and a.meta == b.meta
        np.testing.assert_array_equal(a.verts, b.verts)
        np.testing.assert_array_equal(a.faces, b.faces)
    print(f"Five gear edits {cold:.4f}s uncached, {warm:.4f}s cached, {cold/warm:.2f}x")
    assert cold / warm >= 3


BOX = dict(id="box", op="box", args=dict(size=[30, 20, 10]))


def test_isolation_clear_and_prebound_content():
    mesh = features.evaluate([BOX])
    mesh.meta["tags"] = {"cap": [1]}
    rows = [dict(id="out", op="transform", inputs=["source"], args=dict(translate=[2, 0, 0]))]

    def run():
        return features.evaluate(rows, _prebound_meshes={"source": mesh})

    for _ in range(2):
        first = run()
        original = first.hash()
        first.verts[:] += 10
        first.faces[:] = 0
        first.meta["custom"] = 999
        first.meta["tags"]["cap"].append(2)
        again = run()
        assert again.hash() == original and "custom" not in again.meta
        assert again.meta["tags"] == {"cap": [1]}
    mesh.meta["tags"]["cap"] = [3]
    assert run().meta["tags"] == {"cap": [3]}
    mesh.meta["tags"]["cap"] = (3,)
    assert run().meta["tags"] == {"cap": (3,)}
    mesh.verts[0, 0] += 1e-12
    assert run().verts[0, 0] != again.verts[0, 0]
    features.clear_dag_cache()
    assert features.dag_cache_stats() == dict(entries=0, bytes=0, hits=0, misses=0, max_entries=256)


def test_cache_concurrent_lru_and_byte_limit(monkeypatch):
    def box(width):
        return features.evaluate([dict(BOX, args=dict(size=[width, 10, 10]))])
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(box, [1] * 24))
    assert len({m.hash() for m in results}) == 1
    size = results[0].verts.nbytes + results[0].faces.nbytes
    assert features.dag_cache_stats()["bytes"] == size
    for w in range(2, 258):
        box(w)
    assert features.dag_cache_stats()["entries"] == 256
    features.clear_dag_cache()
    monkeypatch.setattr(features._DAG_CACHE, "max_bytes", 2 * size)
    for w in [1, 2, 1, 3, 1, 2]:
        box(w)
    stats = features.dag_cache_stats()
    assert (stats["hits"], stats["bytes"]) == (2, size * 2)


def test_provider_replacement_and_non_json(monkeypatch):
    rows = [BOX, dict(id="cut", op="hole", inputs=["box"], args=dict(radius=2))]
    features.evaluate(rows)

    def fail(**kwargs):
        raise AttaError("bad_arg", "patched provider", fix="restore provider")

    monkeypatch.setitem(features._EXTRA_OPS, "hole", fail)
    with pytest.raises(AttaError, match="patched provider"):
        features.evaluate(rows)
    monkeypatch.setattr(features._P, "box", fail)
    with pytest.raises(AttaError, match="patched provider"):
        features.evaluate(rows)
    monkeypatch.undo()
    assert features.evaluate([dict(BOX, args=dict(size=np.ones(3)))]).topology()["closed"]


def test_seeded_generator_reuse():
    tree = dict(id="tree", op="branch_tree", args=dict(trunk=[0, 0, 0], depth=1,
                dendrites=2, seed={"$param": "seed"}))
    first, hit, edited = [features.evaluate([tree], {"seed": seed}) for seed in (1, 1, 2)]
    assert first.hash() == hit.hash() != edited.hash()
    assert features.dag_cache_stats()["hits"] == 1


def test_macro_and_repeat_respect_bypass():
    item = dict(BOX, args=dict(size=[2, 2, 2], center=[{"$expr": "i*3"}, 0, 0]),
                repeat=dict(count=3, combine="concat"))
    macros = dict(array=dict(features=[item]))
    rows = [dict(id="assembly", op="macro", args=dict(name="array"))]
    a = features.evaluate(rows, macros=macros, use_cache=False)
    assert features.dag_cache_stats()["entries"] == 0
    for _ in range(2):
        result = features.evaluate(rows, macros=macros)
        assert a.hash() == result.hash() and a.meta == result.meta
    stats = features.dag_cache_stats()
    assert stats["hits"] == stats["misses"] == 4


@pytest.fixture
def b():
    return pytest.importorskip("build123d")


def test_l_bracket_dihedral_and_step(b, tmp_path):
    rows = [dict(id="L", op="extrude", args=dict(height=8, loop_xy=[
        [0, 0], [30, 0], [30, 5], [5, 5], [5, 20], [0, 20]]))]
    shape = brep.build_graph(dict(features=rows))["shape"]
    inner, _ = brep.select_edges(shape, dict(concave=True, expect_count=1))
    assert tuple(inner[0].center()) == pytest.approx((5, 5, 4))
    outer, _ = brep.select_edges(shape, dict(convex=True, expect_count=17))
    assert set(outer) == set(shape.edges()) - set(inner)
    rows.append(dict(id="round", op="fillet", inputs=["L"], tags=dict(generated="blend"),
                     args=dict(radius=1, edges=dict(concave=True, expect_count=1))))
    mesh = features.evaluate(rows)
    assert mesh.topology()["closed"] and mesh.meta["backend"] == "brep"
    path = tmp_path / "bracket.step"
    report = brep.export_step(dict(features=rows), str(path))
    assert b.import_step(str(path)).volume == pytest.approx(report["volume_mm3"])
    rounded = brep.build_graph(dict(features=rows))["shape"]
    tags = brep.get_face_tags(rounded)
    assert len(tags["tags"]["blend"]) == 1
    assert len(tags["features"]["round"]) == len(rounded.faces())
    with pytest.raises(AttaError, match="brep_selection_empty"):
        brep.select_edges(rounded, dict(concave=True))


def test_pocket_and_seams(b):
    pocket = b.Box(30, 20, 10) - b.Pos(0, 0, 4) * b.Box(10, 8, 6)
    bottom, _ = brep.select_edges(pocket, dict(concave=True, at=dict(axis="z", value=1), expect_count=4))
    assert sorted(round(e.length) for e in bottom) == [8, 8, 10, 10]
    brep.select_edges(pocket, dict(concave=True, expect_count=8))
    brep.select_edges(pocket, dict(convex=True, expect_count=16))
    brep.select_edges(b.Cylinder(5, 10), dict(convex=True, expect_count=2))


def test_stale_protection_fails_closed(b):
    other = b.Box(10, 10, 10)
    with pytest.raises(AttaError, match="bad_selector"):
        brep.select_edges(b.Box(10, 10, 10), dict(not_on_face="top"),
                          face_tags={"top": [other.faces()[0]]})


def test_boss_protected_faces(b):
    rows = [dict(BOX, tags=dict(top="base")),
            dict(id="boss", op="cylinder", tags=dict(end="cap"),
                 args=dict(radius=4, height=10, center=[0, 0, 8])),
            dict(id="body", op="union", inputs=["box", "boss"])]
    shape = brep.build_graph(dict(features=rows))["shape"]
    rim, _ = brep.select_edges(shape, dict(kind="circle", not_on_face=["base"], expect_count=1))
    assert rim[0].center().Z == pytest.approx(13)
    rows.append(dict(id="round", op="fillet", inputs=["body"], args=dict(radius=1,
                     edges=dict(concave=True, not_on_face="cap", expect_count=1))))
    receipt = features.evaluate(rows).meta["selection_receipts"][0]
    assert receipt["edges"][0]["center_mm"][2] == 5


def test_nested_exclusion_cm_and_chamfer_history(b):
    selector = dict(length_min=1.9, length_max=3.1, expect_count=6,
                    exclude=dict(length_min=2.9, at=dict(axis="z", value=0.5, tolerance=0.001)))
    rows = [dict(BOX, args=dict(size=[3, 2, 1])),
            dict(id="bevel", op="chamfer", inputs=["box"], tags=dict(generated="cut"),
                 args=dict(length=0.05, edges=selector))]
    report = brep.build_graph(dict(features=rows, units="cm"))
    edges = report["selections"][0]["edges"]
    assert sorted(e["length_mm"] for e in edges) == [20]*4 + [30]*2
    assert all(e["center_mm"][2] == -5 for e in edges if e["length_mm"] == 30)
    assert report["face_tags"]["cut"] == 6
    assert selector["exclude"]["length_min"] == 2.9


@pytest.mark.parametrize("selector", [dict(concave=1), dict(convex=None), dict(convex="yes"),
    dict(concave=True, convex=True), dict(length_min=3, length_max=2), dict(length_min=False),
    dict(length_max=float("inf")), dict(length_min=0), dict(not_on_face=[]), dict(not_on_face=" "),
    dict(not_on_face=["unknown"]), dict(not_on_face=[None]), dict(exclude={}), dict(exclude=None),
    dict(exclude="all"), dict(exclude=dict(kind="plane")), dict(exclude=dict(length_min=None)),
    dict(exclude=dict(exclude=dict(unknown=True)))])
def test_bad_selectors_fail_closed(b, selector):
    with pytest.raises(AttaError) as exc:
        features.evaluate([BOX, dict(id="f", op="fillet", inputs=["box"],
                                     args=dict(radius=0.1, edges=selector))], units="cm")
    assert exc.value.code == "bad_selector"


def _selector_spec(selector, *, bracket=False):
    body = dict(BOX, tags={"top": "lid", "bottom": "base"})
    if bracket:
        body = dict(id="L", op="extrude", args=dict(height=8, loop_xy=[
            [0, 0], [30, 0], [30, 5], [5, 5], [5, 20], [0, 20]]))
    finish = dict(id="finish", op="chamfer", inputs=[body["id"]],
                  args=dict(length=0.25, edges=selector))
    return dict(schema="atta.spec/v3", name="selector",
                model=dict(kind="graph", features=[body, finish], params={"width": 20}))


@pytest.mark.parametrize("selector,lengths", [
    (dict(concave=True), [8]),
    (dict(convex=True, parallel="x"), [30] * 4),
    (dict(not_on_face="lid", parallel="y"), [20] * 2),
    (dict(not_on_face=["lid", "base"]), [10] * 4),
    (dict(length_min=25), [30] * 4),
    (dict(length_min=0, length_max=10), [10] * 4),
    (dict(length_min=0), [10, 20, 30] * 4),
    ({"length_min": {"$param": "width"}, "length_max": {"$expr": "width + 1"}}, [20] * 4),
    (dict(length_min=19, exclude=dict(length_min=25)), [20] * 4),
    (dict(exclude=[dict(parallel="z")]), [20, 30] * 4),
    (dict(exclude=[dict(on_face="lid"), dict(on_face="base")]), [10] * 4),
    (dict(exclude=[dict(on_face="lid"), dict(parallel="z")]), [20, 30] * 2),
    (dict(exclude=dict(kind="line", exclude=dict(parallel="x"))), [30] * 4),
])
def test_selector_spec_builds_exact_edges(b, tmp_path, monkeypatch, selector, lengths):
    monkeypatch.setenv("ATTA_HOME", str(tmp_path))
    doc = _selector_spec(dict(selector, expect_count=len(lengths)), bracket="concave" in selector)
    original = deepcopy(doc)
    validation = validate_spec(doc)
    assert validation["ok"], validation["errors"]
    assert validate_spec(validation["spec"])["spec"] == validation["spec"]
    result = model(spec=doc)
    assert doc == original
    assert result["status"] == "ok" and result["facts"]["closed"]
    geometry = state.get(result["model_id"])["geometry"]
    assert geometry["backend"] == "brep"
    receipt, = geometry["selection_receipts"]
    assert receipt["selected_count"] == len(lengths)
    assert sorted(e["length_mm"] for e in receipt["edges"]) == sorted(lengths)


@pytest.mark.parametrize("selector,bad_path", [
    (dict(concave=1), ".concave"), (dict(convex="yes"), ".convex"),
    (dict(convex=True, concave=True), ""),
    (dict(not_on_face=" "), ".not_on_face"), (dict(not_on_face=[]), ".not_on_face"),
    (dict(not_on_face=["lid", False]), ".not_on_face"),
    (dict(length_min=-1), ".length_min"), (dict(length_max=False), ".length_max"),
    (dict(length_min=float("nan")), ".length_min"), (dict(length_max=float("inf")), ".length_max"),
    (dict(length_min=3, length_max=2), ".length_min"),
    (dict(length_min={"$param": ""}), ".length_min"),
    (dict(length_min={"$param": "width", "extra": 2}), ".length_min"),
    (dict(length_max={"$expr": 1}), ".length_max"),
    (dict(length_max={"$expr": "width +"}), ".length_max"),
    (dict(length_min={"$param": "width"}, convex=1), ".convex"),
    (dict(exclude=[]), ".exclude"), (dict(exclude="all"), ".exclude"),
    (dict(exclude=[dict(on_face="lid"), {}]), ".exclude[1]"),
    (dict(exclude=[dict(exclude=[dict(length_min=-1)])]), ".exclude[0].exclude[0].length_min"),
    (dict(exclude=dict(expect_count=1)), ".exclude"),
    (dict(exclude=dict(unknown=True)), ".exclude"),
])
def test_invalid_selector_rejected_before_modeling(selector, bad_path):
    doc = _selector_spec(selector)
    result = validate_spec(doc)
    assert not result["ok"]
    error = result["errors"][0]
    assert error["code"] == "bad_selector" and error["fix"]
    assert error["path"] == "$.model.features[1].args.edges" + bad_path
    with pytest.raises(AttaError) as exc:
        model(spec=doc)
    assert exc.value.code == "spec_invalid"
    assert exc.value.details[0] == error


def test_selector_exclusion_limits_and_nested_references():
    cyclic = {}
    cyclic["exclude"] = cyclic
    deep = dict(convex=True)
    for _ in range(1100):
        deep = dict(exclude=deep)
    for selector in (cyclic, deep, dict(exclude=[dict(kind="line")] * 300)):
        doc = _selector_spec(selector)
        for check in (validate_spec, preflight_spec):
            result = check(doc)
            assert not result["ok"]
            assert result["errors"][0]["code"] == "bad_selector"
        with pytest.raises(AttaError, match="spec_invalid"):
            model(spec=doc)
    doc = _selector_spec(dict(exclude=dict(from_feature="missing")))
    error = validate_spec(doc)["errors"][0]
    assert error["code"] == "unknown_input" and error["path"].endswith("exclude.from_feature")
    doc = _selector_spec(dict(exclude=dict(not_on_face="stale")))
    assert any(w["code"] == "unresolved_selector_tag" and w["path"].endswith("edges.exclude")
               for w in preflight_spec(doc)["warnings"])


def test_patterned_holes(b):
    rows = [dict(BOX, args=dict(size=[100, 20, 10]), tags=dict(top="lid")),
            dict(id="tool", op="cylinder", tags=dict(side="bore"),
                 args=dict(center=[-45, 0, 0], height=20, radius=2)),
            dict(id="tools", op="pattern_linear", inputs=["tool"], args=dict(count=16, spacing=6)),
            dict(id="holes", op="difference", inputs=["box", "tools"])]
    start = perf_counter()
    report = brep.build_graph(dict(features=rows))
    elapsed = perf_counter() - start
    print(f"16 holes {elapsed:.4f}s")
    assert elapsed < 3
    assert report["face_tags"] == {"lid": 1, "bore": 16}
    brep.select_edges(report["shape"], dict(common_edge_of=["lid", "bore"], expect_count=16))
