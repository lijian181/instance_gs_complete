"""B1: protect partially transparent retained surfaces in a reverse projection."""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.special import logit
from scipy.spatial.transform import Rotation

from .evaluate import render
from .ply import alpha, matrix, ROT, SCALE, xyz


def soft_guard(observed, patch, region, strength=0.75):
    """Attenuate only new opacity. Never use the withheld target or evaluation bounds.

    For an opposite-side observation with foreground alpha A, the additional
    premultiplied color behind it is scaled by (1-A). Weighting this potential
    change by support A gives a normalized proxy 4*A*(1-A). Avoid protecting
    empty space as if it were visible, or penalizing donors fully occluded.
    """
    if not 0 <= strength <= 1:
        raise ValueError("Guard strength must be in [0, 1]")
    result = patch.copy()
    unchanged = np.ones(len(patch))
    if not len(patch) or strength == 0:
        return result, unchanged
    points = xyz(observed)
    axis = region.axis
    rear = (points[:, axis] - region.gate) * region.sign <= 0
    if not rear.any():
        return result, unchanged
    bounds = np.quantile(points, [0.01, 0.99], axis=0)
    lo, hi = bounds
    a, b = region.tangents
    width = max(hi[a] - lo[a], hi[b] - lo[b])
    if width <= 0:
        return result, unchanged
    size = 160
    scale = size * 0.91 / width
    known = render(observed[rear], bounds, region, size, opposite=True)[..., 3]
    risk = 4 * known * (1 - known)

    # Cubature on each donor ellipsoid captures spill past the center.
    # Six equally weighted samples at +/-sqrt(3) sigma recover its covariance.
    rot = Rotation.from_quat(matrix(patch, ROT)[:, [1, 2, 3, 0]]).as_matrix()
    offsets = rot * np.exp(np.clip(matrix(patch, SCALE), -30, 30))[:, None, :] * np.sqrt(3)
    center = xyz(patch) - (lo + hi) / 2
    score = np.zeros(len(patch))
    for sign in (-1, 1):
        pos = center[:, :, None] + sign * offsets
        u = pos[:, a] * (-region.sign * scale) + (size - 1) / 2
        v = pos[:, b] * -scale + (size - 1) / 2
        score += map_coordinates(risk, [v, u], order=1, mode="constant", cval=0.).sum(axis=1) / 6
    factors = 1. - strength * np.clip(score, 0., 1.)
    apply = factors < 1.
    result["opacity"][apply] = logit(np.clip(alpha(patch[apply]) * factors[apply], 1e-12, 1-1e-12))
    return result, factors
