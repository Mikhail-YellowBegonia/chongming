"""Residual-space feasible GLS and block Huber IRLS, conditional on shared poses.

Zero covariance eigenvalues are equality constraints, not absent information.
The returned covariance is the local linear covariance under the final inflated
residual model (usage penalties and IRLS weights), not absolute pose accuracy or
an assertion of calibrated robust-estimator coverage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from chongming.contracts import fusion as f
from chongming.contracts import model as m
from chongming.modules.fusion_motion import midpoint, origins_at
from chongming.uncertainty import covariance_factor

Array = NDArray[np.float64]


@dataclass(frozen=True)
class RayFit:
    position: Array
    covariance: Array
    velocity_projection: Array
    normalized_residuals: tuple[float | None, ...]
    robust_weights: tuple[float, ...]
    iterations: int
    converged: bool
    exact_consistent: bool
    condition: float


def _precompute_ray_covariances(
    rays: tuple[f.AdmittedRay, ...], scales: tuple[float, ...]
) -> tuple[Array, Array, Array]:
    """Validate ray uncertainty once and return (C_angle, T C_origin T^T, scales)."""
    ang_list = []
    org_list = []
    for ray in rays:
        uncertainty = ray.event.uncertainty
        if uncertainty.model != "tangent_gaussian_v1":
            raise ValueError("unsupported ray uncertainty model")
        angular = covariance_factor(
            uncertainty.independent_angular_covariance_rad2, 2, "ray angular covariance"
        )
        origin = covariance_factor(
            uncertainty.independent_origin_covariance_m2, 3, "ray origin covariance"
        )
        basis = np.asarray(
            (uncertainty.tangent_u_enu_unit, uncertainty.tangent_v_enu_unit), dtype=np.float64
        )
        t_origin = basis @ origin
        ang_list.append(angular @ angular.T)
        org_list.append(t_origin @ t_origin.T)
    return (
        np.asarray(ang_list, dtype=np.float64),
        np.asarray(org_list, dtype=np.float64),
        np.asarray(scales, dtype=np.float64),
    )


def residual_covariances(
    rays: tuple[f.AdmittedRay, ...], depths: Array, scales: tuple[float, ...]
) -> Array:
    """C_perp = depth**2 C_angle + T C_origin T.T, in square metres."""
    ang_cov, org_cov, scale_arr = _precompute_ray_covariances(rays, scales)
    return (depths[:, None, None] ** 2 * ang_cov + org_cov) / scale_arr[:, None, None]


_EPS64 = float(np.finfo(np.float64).eps)


def _spectrum(matrix: Array) -> tuple[Array, Array, NDArray[np.bool_]]:
    """Closed-form symmetric 2x2 PSD eigendecomposition (exact to machine epsilon)."""
    a = float(matrix[0, 0])
    b = 0.5 * float(matrix[0, 1] + matrix[1, 0])
    d = float(matrix[1, 1])
    tr = 0.5 * (a + d)
    df = 0.5 * (a - d)
    rad = math.hypot(df, b)
    l_min = tr - rad
    l_max = tr + rad
    tolerance = 64.0 * _EPS64 * max(abs(l_min), abs(l_max))
    if l_min < -tolerance:
        raise np.linalg.LinAlgError("residual covariance is not positive semidefinite")
    if b == 0.0:
        if a <= d:
            v00, v10, v01, v11 = 1.0, 0.0, 0.0, 1.0
        else:
            v00, v10, v01, v11 = 0.0, 1.0, 1.0, 0.0
    else:
        if abs(l_max - d) >= abs(b):
            vx, vy = l_max - d, b
        else:
            vx, vy = b, l_max - a
        inv_norm = 1.0 / math.hypot(vx, vy)
        v01, v11 = vx * inv_norm, vy * inv_norm
        v00, v10 = -v11, v01
    values = np.array((l_min, l_max), dtype=np.float64)
    vectors = np.array(((v00, v01), (v10, v11)), dtype=np.float64)
    positive = np.array((l_min > tolerance, l_max > tolerance), dtype=np.bool_)
    return values, vectors, positive


def _linear_estimator(design: Array, covariances: Array) -> tuple[Array, Array, float]:
    """Map all 2N residual coordinates to position, subject to exact constraints."""
    dimension = design.shape[0]
    soft_rows: list[Array] = []
    hard_rows: list[Array] = []
    roots = np.zeros((dimension, dimension), dtype=np.float64)
    for index, covariance in enumerate(covariances):
        values, vectors, positive = _spectrum(covariance)
        col0 = 2 * index
        col1 = col0 + 2
        if positive[0] and positive[1]:
            inv_sqrt = 1.0 / np.sqrt(values)
            block = (vectors * inv_sqrt).T
            row = np.zeros((2, dimension), dtype=np.float64)
            row[:, col0:col1] = block
            soft_rows.append(row)
            roots[col0:col1, col0:col1] = vectors * np.sqrt(values)
        else:
            for k in (0, 1):
                row = np.zeros((1, dimension), dtype=np.float64)
                if positive[k]:
                    row[0, col0:col1] = vectors[:, k] / math.sqrt(float(values[k]))
                    soft_rows.append(row)
                else:
                    row[0, col0:col1] = vectors[:, k]
                    hard_rows.append(row)
            roots[col0:col1, col0:col1] = vectors * np.sqrt(np.where(positive, values, 0.0))
    whitening = np.vstack(soft_rows) if soft_rows else np.zeros((0, dimension), dtype=np.float64)
    equality = np.vstack(hard_rows) if hard_rows else np.zeros((0, dimension), dtype=np.float64)
    if len(equality):
        exact_design = equality @ design
        left, singular, right = np.linalg.svd(exact_design, full_matrices=True)
        tolerance = max(exact_design.shape) * _EPS64 * singular[0]
        rank = int(np.count_nonzero(singular > tolerance))
        inverse = (right[:rank].T / singular[:rank]) @ left[:, :rank].T
        particular = inverse @ equality
        null = right[rank:].T
        reduced = whitening @ design @ null
    else:
        particular = None
        null = np.eye(3, dtype=np.float64)
        reduced = whitening @ design
    condition = 1.0
    if null.shape[1]:
        u, singular, vt = np.linalg.svd(reduced, full_matrices=False)
        tol = max(reduced.shape) * _EPS64 * (singular[0] if len(singular) else 0.0)
        reduced_rank = int(np.count_nonzero(singular > tol))
        if reduced_rank != null.shape[1]:
            raise np.linalg.LinAlgError("insufficient independent residual information")
        condition = float((singular[0] / singular[-1]) ** 2)
        pinv = (vt.T / singular) @ u.T
        if particular is None:
            estimator = pinv @ whitening
        else:
            estimator = particular + null @ pinv @ whitening @ (
                np.eye(dimension) - design @ particular
            )
    else:
        assert particular is not None
        estimator = particular
    propagated = estimator @ roots
    return estimator, propagated @ propagated.T, condition


def _residual_norms(
    residuals: Array, covariances: Array, roundoff: float
) -> tuple[tuple[float | None, ...], bool]:
    norms: list[float | None] = []
    consistent = True
    for residual, covariance in zip(residuals, covariances, strict=True):
        values, vectors, positive = _spectrum(covariance)
        components = vectors.T @ residual
        if np.any(np.abs(components[~positive]) > roundoff):
            norms.append(None)
            consistent = False
        else:
            norms.append(float(np.linalg.norm(components[positive] / np.sqrt(values[positive]))))
    return tuple(norms), consistent


def fit_rays(
    rays: tuple[f.AdmittedRay, ...],
    policy: f.GeometryPolicy,
    scales: tuple[float, ...],
    initial: Array,
    *,
    reference_ns: int,
    velocity: m.Vec3 | None,
) -> RayFit:
    """Iterate depth-dependent noise and Huber weights without a hidden noise floor."""
    if policy.robust_loss_definition not in ("least_squares", "huber"):
        raise NotImplementedError("unsupported geometry loss")
    origins = (
        np.asarray([ray.event.ray_origin_enu_m for ray in rays], dtype=np.float64)
        if velocity is None
        else origins_at(rays, reference_ns, velocity)
    )
    directions = np.asarray([ray.event.ray_direction_enu_unit for ray in rays], dtype=np.float64)
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    bases = np.asarray(
        [
            (ray.event.uncertainty.tangent_u_enu_unit, ray.event.uncertainty.tangent_v_enu_unit)
            for ray in rays
        ],
        dtype=np.float64,
    )
    ang_cov, org_cov, scale_arr = _precompute_ray_covariances(rays, scales)
    inv_scale = (1.0 / scale_arr)[:, None, None]
    design = bases.reshape(-1, 3)
    anchor = origins.mean(axis=0)
    offsets = np.einsum("nij,nj->ni", bases, origins - anchor).reshape(-1)
    position = initial.copy()
    roundoff = (
        256
        * _EPS64
        * max(1.0, float(np.max(np.abs(origins))), float(np.max(np.abs(initial))))
    )
    is_huber = policy.robust_loss_definition == "huber"
    weights = np.ones(len(rays), dtype=np.float64)
    converged = False
    for iteration in range(1, policy.maximum_solver_iterations + 1):
        depths = np.einsum("ni,ni->n", directions, position - origins)
        covariance = (depths[:, None, None] ** 2 * ang_cov + org_cov) * inv_scale
        if is_huber:
            residuals = np.einsum("nij,nj->ni", bases, position - origins)
            normalized, _ = _residual_norms(residuals, covariance, roundoff)
            weights = np.asarray(
                [
                    min(1.0, policy.robust_loss_scale_sigma / value)
                    if value is not None and value > 0
                    else 1.0
                    for value in normalized
                ],
                dtype=np.float64,
            )
            weighted_cov = covariance / weights[:, None, None]
        else:
            weighted_cov = covariance
        estimator, conditional, condition = _linear_estimator(design, weighted_cov)
        updated = anchor + estimator @ offsets
        if not np.isfinite(updated).all() or not np.isfinite(conditional).all():
            raise np.linalg.LinAlgError("nonfinite weighted ray solution")
        change = float(np.linalg.norm(updated - position))
        position = updated
        if change <= max(policy.convergence_tolerance_m, roundoff):
            converged = True
            break
    depths = np.einsum("ni,ni->n", directions, position - origins)
    covariance = (depths[:, None, None] ** 2 * ang_cov + org_cov) * inv_scale
    residuals = np.einsum("nij,nj->ni", bases, position - origins)
    normalized, consistent = _residual_norms(residuals, covariance, roundoff)
    dt = np.asarray([(midpoint(ray) - reference_ns) / 1e9 for ray in rays])
    projection = estimator @ (dt[:, None, None] * bases).reshape(-1, 3)
    return RayFit(
        position=position,
        covariance=conditional,
        velocity_projection=projection,
        normalized_residuals=normalized,
        robust_weights=tuple(float(value) for value in weights),
        iterations=iteration,
        converged=converged,
        exact_consistent=consistent,
        condition=condition,
    )
