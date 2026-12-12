"""Graph and rank operations shared by the pose and sketch solvers."""

from __future__ import annotations

import numpy as np


def edge_blocks(edges, roots=()):
    """Yield (parent vertex, edge indices) in block-cut forest preorder.

    Iterative Tarjan traversal. Track the parent *edge*, since parallel mates
    on the same pair of parts (or two arcs with common ends) form a cycle.
    A bridge or self-loop gets its own one-edge block.
    """
    adj = {}
    for i, (a, b) in enumerate(edges):
        adj.setdefault(a, []).append((b, i))
        if a != b:
            adj.setdefault(b, []).append((a, i))

    seen, low = {}, {}
    for root in (*roots, *adj):
        if root in seen or root not in adj:
            continue
        blocks, pending = [], []
        seen[root] = low[root] = len(seen)
        stack = [(root, None, iter(adj[root]))]
        while stack:
            v, incoming, neighbours = stack[-1]
            for w, edge in neighbours:
                if edge == incoming:
                    continue
                if w == v:
                    blocks.append((v, [edge]))
                elif w not in seen:
                    pending.append(edge)
                    seen[w] = low[w] = len(seen)
                    stack.append((w, edge, iter(adj[w])))
                    break
                elif seen[w] < seen[v]:
                    pending.append(edge)
                    low[v] = min(low[v], seen[w])
            else:
                stack.pop()
                if stack:
                    p = stack[-1][0]
                    low[p] = min(low[p], low[v])
                    if low[v] >= seen[p]:
                        block = [pending.pop()]
                        while block[-1] != incoming:
                            block.append(pending.pop())
                        blocks.append((p, block[::-1]))
        yield from reversed(blocks)


def rank_svd(jac, *, left=False):
    """Full right nullspace, optional full left nullspace for conflicts."""
    m, n = jac.shape
    u, s, vt = np.linalg.svd(jac.toarray(), full_matrices=m < n or left)
    threshold = max(1e-9, 1e-7 * s[0]) if len(s) else 1e-9
    rank = int(np.count_nonzero(s > threshold))
    return rank, s, vt[rank:], u[:, rank:] if left else None


def conflict_scores(left, residual, spans, tol):
    """Linearized deletion diagnostics, using only the left nullspace.

    The incompatible residual is U0 @ z, z = U0.T @ r. Dropping a group
    allows arbitrary slack on those rows. In null coordinates this removes
    the projection of z onto the span of just those rows of U0. This also
    finds members with small residuals in a heavily weighted conflict.
    """
    z = left.T @ residual
    projected = left @ z
    for i, (lo, hi) in enumerate(spans):
        if np.linalg.norm(projected[lo:hi]) < max(tol * 1e-6, 1e-14):
            continue
        block = left[lo:hi].T
        slack = np.linalg.lstsq(block, z, rcond=1e-9)[0]
        remaining = left @ (z - block @ slack)
        yield i, float(np.max(np.abs(remaining), initial=0.0))


def minimal_conflict(left, residual, spans, tol):
    """Shrink to one irreducible inconsistent subset of the linearized rows.

    A dependency survives deletion only if its coefficients on every
    deleted row vanish. Intersect the dependency space with those kernels
    incrementally, leaving intrinsic constraints in place.
    """
    z = left.T @ residual
    if np.linalg.norm(z) <= tol:
        return set()
    necessary = set()
    for i, lo, hi in spans:
        block = left[lo:hi]
        if np.linalg.norm(block) < 1e-10:
            continue
        _, s, vt = np.linalg.svd(block, full_matrices=False)
        drop = vt[s > 1e-10]
        reduced = z - drop.T @ (drop @ z)
        if np.linalg.norm(reduced) > tol:
            left, z = left - (left @ drop.T) @ drop, reduced
        else:
            necessary.add(i)
    return necessary
