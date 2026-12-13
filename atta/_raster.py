"""Shared NumPy raster operations. Keep the preview dependency-free."""

import math

import numpy as np


def expanded_indices(counts, budget):
    """Yield (item index, offset within item) batches with one prefix sum."""
    cum = np.empty(len(counts) + 1, dtype=np.int64)
    cum[0] = 0
    np.cumsum(counts, dtype=np.int64, out=cum[1:])
    total = int(cum[-1])
    for lo in range(0, total, budget):
        hi = min(lo + budget, total)
        first = cum.searchsorted(lo, side="right") - 1 if lo else 0
        last = cum.searchsorted(hi, side="left") if hi < total else len(counts)
        # Most projected spans fit a single batch. Only split batches have
        # partial end spans and need a private copy of their counts.
        repeats = counts[first:last]
        if lo or hi < total:
            repeats = repeats.copy()
            repeats[0] -= lo - cum[first]
            repeats[-1] -= cum[last] - hi
        items = np.repeat(np.arange(first, last), repeats)
        offsets = cum[items]
        np.subtract(np.arange(lo, hi), offsets, out=offsets)
        yield items, offsets


def depth_winners(buffer, pixels, z):
    """Scatter the largest float32 depth, then the last fragment at that depth.

    The high word is monotone in depth for either sign. The low word uniquely
    identifies a fragment in this batch, including its barycentrics. Clearing
    it after resolution lets later batches win ties in the same stream order.
    """
    bits = np.asarray(z, dtype=np.float32).view(np.uint32)
    # Arithmetic right shift broadcasts a negative sign to all 32 bits.
    # Fill the high words in the fragment index buffer without widening
    # the depth array or allocating a second uint64 packet.
    ordered = (bits.view(np.int32) >> 31).view(np.uint32)
    ordered |= np.uint32(0x80000000)
    ordered ^= bits
    keys = np.arange(1, len(z) + 1, dtype=np.uint64)
    high = int(np.little_endian)
    keys.view(np.uint32)[high::2] = ordered
    np.maximum.at(buffer, pixels, keys)
    winners = np.flatnonzero(buffer[pixels] == keys)
    if buffer.flags.c_contiguous and buffer.dtype == np.uint64:
        buffer.view(np.uint32)[1 - high::2][pixels[winners]] = 0
    else:
        buffer[pixels[winners]] &= np.uint64(0xffffffff00000000)
    return winners


def face_and_corner_normals(verts, faces, crease_angle_deg):
    """Area-weighted normals, split by pairwise incident-face angles."""
    a, b, c = np.take(verts, faces.T, axis=0)
    raw = np.cross(b - a, c - a)
    x, y, z = raw.T
    length = np.sqrt(x*x + y*y + z*z)
    fn = raw / np.maximum(length, 1e-18)[:, None]
    fn[~(length > 1e-18)] = (0., 0., 1.)
    if crease_angle_deg <= 0 or not len(faces):
        return fn, raw, np.repeat(fn[:, None, :], 3, axis=1).astype(np.float32)

    # Keep the accumulation order of the three face columns. Bincount
    # scatters each coordinate in one pass without multidimensional add.at.
    ids = faces.T.ravel()
    vn = np.column_stack([np.bincount(ids, weights=np.tile(coord, 3), minlength=len(verts))
                          for coord in raw.T])
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-18)
    corners = np.take(vn, faces, axis=0)
    if crease_angle_deg < 180:
        angle = math.radians(crease_angle_deg)
        # A cone with half the crease angle bounds all pairwise angles.
        # Only fans outside that cone need the full pairwise comparison.
        outside = np.einsum("ij,ikj->ik", fn, corners) < math.cos(0.5 * angle)
        suspect = np.zeros(len(verts), dtype=bool)
        suspect[faces[outside]] = True
        ids = np.flatnonzero(suspect[faces])
        if len(ids):
            cv = faces.ravel()[ids]
            order = np.argsort(cv, kind="stable")
            ids, cv = ids[order], cv[order]
            counts = np.bincount(cv, minlength=len(verts))
            start = (counts.cumsum() - counts)[cv]
            face = ids // 3
            acc = np.zeros((len(ids), 3))
            # Bound scratch storage even for a high-valence cap vertex.
            for i, offset in expanded_indices(counts[cv], 262144):
                j = face[start[i] + offset]
                smooth = np.einsum("ij,ij->i", fn[face[i]], fn[j]) >= math.cos(angle)
                np.add.at(acc, i[smooth], raw[j[smooth]])
            norm = np.linalg.norm(acc, axis=1, keepdims=True)
            corners.reshape(-1, 3)[ids] = np.where(
                norm > 1e-18, acc / np.maximum(norm, 1e-18), fn[face])
    return fn, raw, corners.astype(np.float32)
