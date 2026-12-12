"""Analytical mate equations in the coordinates of port A.

d = A.T (o_b - o_a), Q = A.T B. Each local differential has six
columns [dd, w], with dQ = [w]x Q. The assembly layer maps these small
blocks to world translations and body-frame rotation increments.
"""

from __future__ import annotations

import math

import numpy as np

_E = np.eye(3)
_Z = _E[2]
_FLIP = np.diag([1., -1., -1.])


def skew(v):
    x, y, z = v
    return np.array(((0., -z, y), (z, 0., -x), (-y, x, 0.)))


def exp_so3(v):
    a = math.hypot(*v)
    K = skew(v)
    if a < 1e-7:
        return _E + K + 0.5 * (K @ K)
    return _E + (math.sin(a) / a) * K + (2 * (math.sin(a / 2) / a)**2) * (K @ K)


def log_so3(R):
    """Principal logarithm, including a stable diagonal pivot near pi."""
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = math.hypot(*v)
    c = R.trace() - 1.
    a = math.atan2(s, c)
    if c >= 0 or s > 1e-6:
        return v * (a / s if s else 0.5)
    i = int(np.argmax(R.diagonal()))
    axis = R[i] + R[:, i] - c * _E[i]
    if axis @ v < 0:
        axis = -axis
    return axis * (a / math.hypot(*axis))


def right_jacobian(v):
    """Exp(v + dv) = Exp(v) Exp(Jr(v) dv) to first order."""
    a = math.hypot(*v)
    K = skew(v)
    if a < 1e-4:
        return _E - 0.5 * K + (K @ K) / 6.
    return _E - (2 * (math.sin(a / 2) / a)**2) * K + ((a - math.sin(a)) / a**3) * (K @ K)


def _log_diff(v):
    a = math.hypot(*v)
    K = skew(v)
    k = 1 / 12 if a < 1e-4 else (1 - 0.5 * a / math.tan(0.5 * a)) / a**2
    return _E - 0.5 * K + k * (K @ K)


def _rotation_error(Q):
    v = log_so3(Q)
    # The two principal logs at a half turn differ by a full revolution.
    # Use one local sheet on *both* sides of an exact half-turn seed.
    a = math.hypot(*v)
    if a > math.pi - 1e-4 and v[np.argmax(abs(v))] < 0:
        v *= 1. - math.tau / a
    return v


def _turn(angle, opposite=False):
    c, s = math.cos(angle), math.sin(angle)
    Q = np.array(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)))
    return Q @ _FLIP if opposite else Q


def _swing(u, v):
    """Minimum rotation taking unit u to unit v, with a deterministic half turn."""
    k = skew(u) @ v
    s, c = math.hypot(*k), float(u @ v)
    if s > 1e-12:
        return exp_so3((math.atan2(s, c) / s) * k)
    if c >= 0:
        return _E
    k = skew(u) @ _E[np.argmin(abs(u))]
    return exp_so3(k * (math.pi / math.hypot(*k)))


def _lift(theta, reference):
    return theta + math.tau * round((reference - theta) / math.tau)


def _phase(Q, normal=None):
    """Hinge spin, or rack normal expressed in the pinion's rotating plane."""
    if normal is None:
        x, y = Q[:2, 0]
        dx, dy = -skew(Q[:, 0])[:2]
        if x*x + y*y < 1e-10:
            x, y = Q[1, 1], -Q[0, 1]
            dy, dx = skew(Q[:, 1])[:2]
            dx = -dx
    else:
        x, y = normal @ Q[:, :2]
        # If the rack normal is axial, measure from the rack travel axis.
        if x*x + y*y < 1e-10:
            normal = _E[0]
            x, y = Q[0, :2]
        dx, dy = (-skew(normal) @ Q[:, :2]).T
    return math.atan2(y, x), (x * dy - y * dx) / max(x*x + y*y, 1e-24)


def _polar(v, target=None):
    """Two tangent coordinates at the north pole or a prescribed cone angle.

    atan2(sin, cos) has a bounded angular derivative. At the antipode use
    a local longitude chart about pi, so an exact flip still has a descent
    direction. A nonzero cone at either pole chooses the X meridian.
    """
    x, y, z = v
    s = math.hypot(x, y)
    D = -skew(v)
    if s < 1e-5 and (target is not None or z < 0):
        a = _lift(math.atan2(x, z), math.pi if z < 0 else 0.)
        g = (z * D[0] - x * D[2]) / (x*x + z*z)
        if target is not None:
            return np.array([a - target]), g[None, :]
        return np.array([a, y]), np.array([g, D[1]])
    if s < 1e-9:
        return v[:2], D[:2]
    u = v[:2] / s
    a = math.atan2(s, z)
    g = z * (u @ D[:2]) - s * D[2]
    if target is not None:
        return np.array([a - target]), g[None, :]
    return a * u, (a / s) * ((_E[:2, :2] - np.outer(u, u)) @ D[:2]) + np.outer(u, g)


def _positive(x, width):
    """C1 one-sided limit with zero derivative throughout the feasible set."""
    if x <= 0:
        return 0., 0.
    if x < width:
        t = x / width
        return x * t * (2 - t), t * (4 - 3*t)
    return x, 1.


def _limits(mate, lo, hi, factor):
    return (float(mate.get(lo, -math.inf)) * factor,
            float(mate.get(hi, math.inf)) * factor)


class Joint:
    """Fixed parameters of one port-to-port equation and its FK projection."""

    def __init__(self, typ, m, off, ra, rb, na, nb, normal_basis, initial_rel):
        self.typ, self.m, self.off = typ, m, off
        self.na, self.nb, self.normal_basis = na, nb, normal_basis
        self.rel = initial_rel
        align = str(m.get("align") or "auto").strip().lower()
        self.sign = (-1 if align in ("antiparallel", "opposite", "flip") else
                     1 if align in ("parallel", "same") else 0)
        if typ in ("hinge", "slider", "screw") and not self.sign:
            self.sign = 1
        if typ == "parallel":
            self.sign = 1
        self.align = typ in ("concentric", "axis", "insert", "cylindrical", "parallel",
                             "gear", "hinge", "slider", "screw", "plane") or (
                                 typ in ("slot", "coincident") and self.sign != 0)
        self.angle = None
        if typ in ("hinge", "screw", "rack_pinion", "angle", "perpendicular"):
            if "value_deg" in m or "angle_deg" in m or typ == "angle":
                self.angle = math.radians(float(m.get("value_deg", m.get("angle_deg", 0))))
            if typ == "perpendicular":
                self.angle = math.pi / 2
            if typ == "angle" and self.angle in (0., math.pi):
                self.align = True
                self.sign = 1 if self.angle == 0 else -1
        self.target_R = None
        if typ == "slider" or (self.angle is not None and typ in ("hinge", "screw")):
            self.target_R = _turn(self.angle or 0., self.sign == -1)
        if typ == "lock" and initial_rel is not None:
            self.target_R = initial_rel[1]
        self.lo, self.hi = -math.inf, math.inf
        self.axis = 2
        self.length = 0.
        if typ == "slot":
            self.axis = {"x": 0, "y": 1, "z": 2}.get(str(m.get("slot_axis", "x")).strip().lower(), 0)
            self.lo = 0.
            self.hi = max(0., float(m.get("length_mm", m.get("slot_length_mm", 20.))) / 1000)
        elif typ == "hinge" and self.angle is None:
            self.lo, self.hi = _limits(m, "angle_min_deg", "angle_max_deg", math.pi / 180)
        elif typ in ("slider", "cylindrical"):
            self.lo, self.hi = _limits(m, "travel_min_mm", "travel_max_mm", 0.001)
        elif typ == "ball_joint" and "cone_limit_deg" in m:
            self.hi = math.radians(max(0., float(m["cone_limit_deg"])))
            if self.hi == 0.:
                self.align, self.sign = True, 1
        elif typ == "distance":
            ax = str(m.get("axis") or "").strip().lower()
            self.axis = "xyz".index(ax[-1]) if ax in (
                "x", "y", "z", "ax", "ay", "az", "a_x", "a_y", "a_z") else -1
            self.length = float(m.get("value_mm", m.get("distance_mm", 0.))) / 1000
        elif typ in ("gear", "tangent"):
            self.axis = -1
            self.length = ra + rb
            if typ == "gear" and m.get("ratio") is not None and ra > 0:
                self.length = ra * (1 + abs(float(m["ratio"])))
            if typ == "tangent" and str(m.get("mode")).lower() == "internal":
                self.length = abs(ra - rb)
        elif typ == "screw":
            self.lead = float(m.get("pitch_mm", 2.)) / (1000 * math.tau)
        elif typ == "rack_pinion":
            self.axis = 0
            self.lead = float(m.get("pitch_radius_mm", max(rb * 1000, 10.))) / 1000
            self.center = float(m["center_distance_mm"]) / 1000 if "center_distance_mm" in m else None
        self.slide_fixed = typ == "slider" and ("offset" in m or "offset_mm" in m)

    def _spin(self, d, Q):
        theta, g = _phase(Q, self.na if self.typ == "rack_pinion" else None)
        # Lift on the helix using travel as the turn counter. This survives
        # re-centering and independent residual evaluations after a sweep.
        if self.angle is not None:
            ref = self.angle
        elif self.typ == "hinge":
            ref = min(self.hi, max(self.lo, theta))
        else:
            ref = (d[self.axis] - self.off) / self.lead if self.lead else theta
        return _lift(theta, ref), g

    def _alignment(self, Q):
        if self.typ == "plane":
            return self.normal_basis, Q @ self.nb
        return _E, Q[:, 2]

    def evaluate(self, d, Q, L):
        """Return residual and its local [dd, w] Jacobian (at most 6 columns)."""
        t = self.typ
        values, deriv = [], []

        def linear(row, grad):
            values.extend(np.atleast_1d(row))
            g = np.atleast_2d(grad)
            deriv.append(np.hstack((g, np.zeros_like(g))))

        def angular(row, grad):
            values.extend(L * np.atleast_1d(row))
            g = np.atleast_2d(grad)
            deriv.append(np.hstack((np.zeros_like(g), L * g)))

        def limits(val, grad, add, width):
            if self.lo == self.hi:
                add(val - self.lo, grad)
                return
            for bound, sign in ((self.lo, -1), (self.hi, 1)):
                if math.isfinite(bound):
                    r, k = _positive(sign * (val - bound), width)
                    add(r, (k * sign) * grad)

        if t == "lock":
            if self.rel is None:
                return np.zeros(1), np.zeros((1, 6))
            linear(d - self.rel[0], _E)
        elif t in ("hinge", "axis", "insert", "concentric", "coincident") or self.slide_fixed:
            linear(d - self.off * _Z, _E)
        elif t in ("plane", "point_on_plane"):
            linear(self.na @ d - self.off, self.na)
        elif t in ("distance", "gear", "tangent"):
            if self.axis >= 0:
                linear(d[self.axis] - self.length, _E[self.axis])
            elif self.length == 0:
                linear(d, _E)
            else:
                # Regularize both sides equally, preserving the exact zero
                # set. Collapsed positive-radius seeds are separated by FK.
                n = math.hypot(*d, 1e-10)
                target = math.copysign(math.hypot(self.length, 1e-10), self.length)
                linear(n - target, d / n)
        elif t == "ball_joint":
            linear(d, _E)
            if 0 < self.hi < math.pi:
                a, g = _polar(Q[:, 2], 0.)
                limits(a[0], g[0], angular, 1e-6)
        elif t in ("slider", "cylindrical", "slot", "screw"):
            transverse = _E[[1, 2]] if self.axis == 0 else _E[[0, 2]] if self.axis == 1 else _E[:2]
            linear(transverse @ d, transverse)
            limits(d[self.axis], _E[self.axis], linear, 1e-8)
        elif t == "rack_pinion":
            angular(Q[0, 2], -skew(Q[:, 2])[0])
            if self.center is not None:
                linear(self.na @ d - self.center, self.na)

        if self.target_R is not None:
            r = _rotation_error(Q @ self.target_R.T)
            angular(r, _log_diff(r))
        elif self.align:
            base, v = self._alignment(Q)
            sign = self.sign or (1 if v @ base[:, 2] >= 0 else -1)
            r, g = _polar(sign * (base.T @ v))
            angular(r, g @ base.T)
        elif t in ("angle", "perpendicular"):
            angular(*_polar(Q[:, 2], self.angle))

        if t in ("screw", "rack_pinion"):
            theta, g = self._spin(d, Q)
            if self.angle is not None:
                if t == "rack_pinion":
                    angular(theta - self.angle, g)
                linear(d[self.axis] - self.off - self.lead * self.angle, _E[self.axis])
            else:
                values.append(d[self.axis] - self.off - self.lead * theta)
                deriv.append(np.r_[_E[self.axis], -self.lead * g][None, :])
        elif t == "hinge" and self.angle is None and (math.isfinite(self.lo) or math.isfinite(self.hi)):
            limits(*self._spin(d, Q), angular, 1e-6)
        return np.asarray(values), np.vstack(deriv)

    def project(self, d, Q):
        """Satisfy a single free edge in relative coordinates, in either direction."""
        t = self.typ
        if t == "lock":
            return self.rel
        if self.target_R is not None:
            Q = self.target_R
        elif self.align:
            base, v = self._alignment(Q)
            sign = self.sign or (1 if v @ base[:, 2] >= 0 else -1)
            Q = _swing(v, sign * base[:, 2]) @ Q
        elif t in ("angle", "perpendicular", "ball_joint"):
            v = Q[:, 2]
            s = math.hypot(*v[:2])
            a = self.angle
            if t == "ball_joint":
                a = min(math.atan2(s, v[2]), self.hi)
            u = np.array([v[0], v[1], 0.]) / s if s > 1e-12 else _E[0]
            Q = _swing(v, math.sin(a) * u + math.cos(a) * _Z) @ Q

        if t == "hinge" and self.angle is None:
            theta, _ = self._spin(d, Q)
            Q = _turn(min(self.hi, max(self.lo, theta)), self.sign == -1)
        if t in ("hinge", "axis", "insert", "concentric", "coincident") or self.slide_fixed:
            d = self.off * _Z
        elif t in ("plane", "point_on_plane"):
            d = d + (self.off - self.na @ d) * self.na
        elif t in ("distance", "gear", "tangent"):
            if self.axis >= 0:
                d[self.axis] = self.length
            else:
                n = math.hypot(*d)
                d = (d / n if n > 1e-14 else _E[0]) * self.length
        elif t == "ball_joint":
            d = np.zeros(3)
        elif t in ("slider", "cylindrical", "slot"):
            d = _E[self.axis] * min(self.hi, max(self.lo, d[self.axis]))
        elif t == "screw":
            theta = self.angle if self.angle is not None else self._spin(d, Q)[0]
            d = _Z * (self.off + self.lead * theta)
        elif t == "rack_pinion":
            v = Q[:, 2]
            n = math.hypot(*v[1:])
            axis = np.array([0., v[1], v[2]]) / n if n > 1e-12 else _Z
            Q = _swing(v, axis) @ Q
            theta, _ = self._spin(d, Q)
            if self.angle is not None:
                Q = Q @ _turn(theta - self.angle)
                theta = self.angle
            d[0] = self.off + self.lead * theta
            if self.center is not None:
                normal = self.na.copy()
                normal[0] = 0.
                if normal @ normal > 1e-14:
                    d += normal * ((self.center - self.na @ d) / (normal @ normal))
        return d, Q
