"""Batched float64 intervals for conservative field sampling."""
import numpy as np

from .sdfkit import smooth_union


def iv_const(c):
    x = np.asarray(c, dtype=np.float64)
    return x, x


def widen(lo, hi, scale=1.):
    pad = 1e-13 * np.maximum(scale, np.maximum(np.abs(lo), np.abs(hi)))
    return lo - pad, hi + pad


def _out(lo, hi):
    # Exact zeros stay zero to avoid introducing artificial underflow in parents.
    with np.errstate(under='ignore'):
        return (np.where(lo == 0, 0., np.nextafter(lo, -np.inf)),
                np.where(hi == 0, 0., np.nextafter(hi, np.inf)))


def iv_add(a, b):
    return _out(a[0] + b[0], a[1] + b[1])


def iv_neg(a):
    return -a[1], -a[0]


def iv_sub(a, b):
    return iv_add(a, iv_neg(b))


def iv_mul(a, b):
    products = [x * y for x in a for y in b]
    return _out(np.minimum.reduce(products), np.maximum.reduce(products))


def iv_abs(a):
    lo, hi = a
    return np.maximum(0., np.maximum(lo, -hi)), np.maximum(-lo, hi)


def iv_sqr(a):
    lo, hi = iv_abs(a)
    return _out(lo * lo, hi * hi)


def iv_min(a, b):
    return np.minimum(a[0], b[0]), np.minimum(a[1], b[1])


def iv_max(a, b):
    return np.maximum(a[0], b[0]), np.maximum(a[1], b[1])


def iv_sqrt(a):
    return widen(np.sqrt(np.maximum(0., a[0])), np.sqrt(a[1]))


def iv_hypot2(a, b):
    return widen(*(np.hypot(x, y) for x, y in zip(iv_abs(a), iv_abs(b))))


def iv_hypot3(a, b, c):
    return iv_hypot2(iv_hypot2(a, b), c)


def _trig(lo, hi, fn, peak):
    # Include extrema in closed intervals, allowing for phase reduction error.
    x, y = fn(lo), fn(hi)
    left, right = widen(lo, hi)
    def spans(angle):
        return np.ceil((left - angle) / (2*np.pi)) <= np.floor((right - angle) / (2*np.pi))
    return widen(np.where(spans(peak + np.pi), -1., np.minimum(x, y)),
                 np.where(spans(peak), 1., np.maximum(x, y)))


def iv_sin(lo, hi=None):
    if hi is None:
        lo, hi = lo
    return _trig(lo, hi, np.sin, np.pi / 2)


def iv_cos(lo, hi=None):
    if hi is None:
        lo, hi = lo
    return _trig(lo, hi, np.cos, 0.)


def iv_smooth_min(a, b, k):
    """Inside the blend the h' terms cancel, leaving partials h and 1-h.

    Outside it the result is min, so both extrema occur at paired endpoints.
    """
    if k <= 0:
        return iv_min(a, b)
    # Check the largest intermediate difference too, even under masking CSG.
    diff = iv_sub(b, a)
    for d in diff:
        np.divide(0.5 * d, k)
    scale = np.maximum(max(1., k), np.maximum(iv_abs(a)[1], iv_abs(b)[1]))
    return widen(smooth_union(a[0], b[0], k), smooth_union(a[1], b[1], k), scale)


def periodic_level(kind, q):
    """Absolute dimensionless trigonometric level set."""
    x, y, z = map(iv_cos, q)
    u, v, w = map(iv_sin, q)
    add, mul = iv_add, iv_mul
    if kind == 'gyroid':
        f = add(add(mul(u, y), mul(v, z)), mul(w, x))
    elif kind == 'diamond':
        f = add(add(add(mul(mul(u, v), w), mul(mul(u, y), z)),
                    mul(mul(x, v), z)), mul(mul(x, y), w))
    else:
        f = add(add(x, y), z)
        if kind == 'neovius':
            f = add(mul(iv_const(3), f), mul(mul(mul(iv_const(4), x), y), z))
    return iv_abs(f)


def rounded_box(axes, rounding=0.):
    """Combine two (cylinder) or three (box) signed slab distances."""
    zero = iv_const(0.)
    outside = (iv_hypot3 if len(axes) == 3 else iv_hypot2)(*(iv_max(a, zero) for a in axes))
    inside = axes[0]
    for axis in axes[1:]:
        inside = iv_max(inside, axis)
    return iv_sub(iv_add(outside, iv_min(inside, zero)), iv_const(rounding))
