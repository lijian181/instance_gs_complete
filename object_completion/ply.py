"""Binary vertex-only 3DGS PLY in log-scale, opacity logit, wxyz convention."""

import math
from pathlib import Path
import re

import numpy as np
from scipy.special import expit


def names(prefix, n):
    return [f"{prefix}_{i}" for i in range(n)]


XYZ = list("xyz")
DC = names("f_dc", 3)
SCALE = names("scale", 3)
ROT = names("rot", 4)
NORMAL = ["nx", "ny", "nz"]
C0 = 0.28209479177387814


def matrix(rows, fields):
    return np.column_stack([rows[key] for key in fields]).astype(np.float64)


def validate_dtype(dtype):
    fields = set(dtype.names)
    required = {*XYZ, *DC, *SCALE, *ROT, "opacity"}
    if not required.issubset(fields):
        raise ValueError(f"Missing splat fields {sorted(required - fields)}")
    if fields.intersection(NORMAL) and not set(NORMAL).issubset(fields):
        raise ValueError("Expected all three normals")
    rest = fields - required - set(NORMAL)
    k = math.isqrt(1 + len(rest) // 3)
    if len(rest) != 3 * (k * k - 1) or rest != set(names("f_rest", len(rest))):
        raise ValueError("Unexpected fields or incomplete real SH bands")
    return k - 1


def read(path, indices=None):
    path = Path(path)
    with path.open("rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError("Expected PLY")
        fields = []
        count = None
        endian = None
        while f.tell() < 65536:
            tokens = f.readline(4096).decode("ascii").split()
            if not tokens:
                raise ValueError("Truncated or blank PLY header")
            if tokens[0] in ("comment", "obj_info"):
                continue
            if tokens == ["end_header"]:
                break
            if tokens[0] == "format" and len(tokens) == 3 and endian is None:
                endian = {"binary_little_endian": "<", "binary_big_endian": ">"}.get(tokens[1])
                if not endian or tokens[2] != "1.0":
                    raise ValueError("Use binary PLY 1.0")
            elif tokens[:2] == ["element", "vertex"] and count is None:
                count = int(tokens[2])
            elif (tokens[0] == "property" and len(tokens) == 3 and count is not None
                  and tokens[1] in ("float", "float32") and re.fullmatch(r"\w+", tokens[2])):
                fields.append((tokens[2], "<f4"))
            else:
                raise ValueError("Expected one float32 vertex element")
        else:
            raise ValueError("Oversized PLY header")
        dtype = np.dtype(fields)
        validate_dtype(dtype)
        offset = f.tell()
    if not endian or not count or count < 1 or path.stat().st_size != offset + count * dtype.itemsize:
        raise ValueError("Vertex count / payload mismatch")
    src = np.memmap(path, mode="r", offset=offset, dtype=dtype.newbyteorder(endian), shape=(count,))
    if indices is not None:
        p = Path(indices)
        if p.suffix.lower() == ".npy":
            idx = np.load(p, allow_pickle=False)
        else:
            idx = np.loadtxt(p, dtype=np.int64, delimiter="," if p.suffix == ".csv" else None, ndmin=1)
        if idx.dtype == np.bool_ and idx.shape == (count,):
            idx = np.flatnonzero(idx)
        if idx.ndim != 1 or idx.dtype.kind not in "iu" or not len(idx) or idx.max() >= count or idx.min() < 0:
            raise ValueError("Expected a 1D zero-based integer index list or a full boolean mask")
        if len(np.unique(idx)) != len(idx):
            raise ValueError("Duplicate source row IDs")
        src = src[idx]
    rows = np.array(src, dtype=dtype, copy=True)
    if not np.isfinite(rows.view("<f4")).all() or np.any(np.linalg.norm(matrix(rows, ROT), axis=1) < 1e-10):
        raise ValueError("Invalid splat values or zero quaternion")
    return rows


def write(path, rows):
    validate_dtype(rows.dtype)
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(rows)}"]
    header += ["property float " + k for k in rows.dtype.names]
    with Path(path).open("xb") as f:
        f.write(("\n".join(header + ["end_header", ""])).encode("ascii"))
        rows.astype(rows.dtype.newbyteorder("<"), copy=False).tofile(f)


def xyz(rows):
    return matrix(rows, XYZ)


def rgb(rows):
    return np.clip(0.5 + C0 * matrix(rows, DC), 0, 1)


def alpha(rows):
    return expit(rows["opacity"].astype(np.float64))


def reflect(rows, axis, center):
    """Reflect positions, normals, covariance and real SH about one coordinate plane."""
    degree = validate_dtype(rows.dtype)
    out = rows.copy()
    key = XYZ[axis]
    out[key] = 2 * center - rows[key].astype(float)
    if NORMAL[axis] in rows.dtype.names:
        out[NORMAL[axis]] *= -1
    # S R S is proper for a reflection S. The covariance becomes S Sigma S^T.
    for i in range(3):
        if i != axis:
            out[ROT[i + 1]] *= -1
    # PLY stores higher bands channel-major. Negative m denotes the sine component.
    per_channel = (degree + 1) ** 2 - 1
    for ell in range(1, degree + 1):
        for m in range(-ell, ell + 1):
            odd = (abs(m) + int(m < 0), int(m < 0), ell + abs(m))[axis] % 2
            if odd:
                for c in range(3):
                    out[f"f_rest_{c * per_channel + ell * (ell + 1) + m - 1}"] *= -1
    return out
