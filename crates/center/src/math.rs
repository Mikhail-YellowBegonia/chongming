//! Deterministic 64-bit linear algebra, eigensolvers, SVD, skew-ray geometry, and Hungarian matching.

use crate::error::CenterError;
use crate::types::{EventId, Mat2, Mat3, Mat6, Vec3};

pub const EYE3: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
pub const ZERO3: Mat3 = [[0.0; 3]; 3];

pub const EYE6: Mat6 = [
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
];
pub const ZERO6: Mat6 = [[0.0; 6]; 6];

#[inline]
pub fn dot3(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross3(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn norm_sq3(a: Vec3) -> f64 {
    dot3(a, a)
}

#[inline]
pub fn norm3(a: Vec3) -> f64 {
    norm_sq3(a).sqrt()
}

#[inline]
pub fn sub3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn add3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn scale3(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn normalize3_clamped(v: Vec3) -> Vec3 {
    let n = norm3(v).max(1e-12);
    scale3(v, 1.0 / n)
}

#[inline]
pub fn outer3(a: Vec3, b: Vec3) -> Mat3 {
    [
        [a[0] * b[0], a[0] * b[1], a[0] * b[2]],
        [a[1] * b[0], a[1] * b[1], a[1] * b[2]],
        [a[2] * b[0], a[2] * b[1], a[2] * b[2]],
    ]
}

pub fn mat3_vec(m: &Mat3, v: Vec3) -> Vec3 {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

pub fn mat3_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

pub fn mat3_transpose(m: &Mat3) -> Mat3 {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

pub fn mat3_add(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][j] + b[i][j];
        }
    }
    out
}

pub fn mat3_scale(m: &Mat3, s: f64) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = m[i][j] * s;
        }
    }
    out
}

pub fn symmetrize_3x3(m: &Mat3) -> Mat3 {
    [
        [
            m[0][0],
            0.5 * (m[0][1] + m[1][0]),
            0.5 * (m[0][2] + m[2][0]),
        ],
        [
            0.5 * (m[1][0] + m[0][1]),
            m[1][1],
            0.5 * (m[1][2] + m[2][1]),
        ],
        [
            0.5 * (m[2][0] + m[0][2]),
            0.5 * (m[2][1] + m[1][2]),
            m[2][2],
        ],
    ]
}

pub fn mat3_det(m: &Mat3) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Solve `A x = b` for a 3x3 matrix via partial-pivoting Gaussian elimination.
pub fn solve_3x3(mut a: Mat3, mut b: Vec3) -> Result<Vec3, CenterError> {
    for col in 0..3 {
        let mut pivot_row = col;
        let mut max_val = a[col][col].abs();
        for (row, a_row) in a.iter().enumerate().skip(col + 1) {
            if a_row[col].abs() > max_val {
                max_val = a_row[col].abs();
                pivot_row = row;
            }
        }
        if !max_val.is_finite() || max_val <= 1e-18 {
            return Err(CenterError::LinAlg("singular 3x3 system".to_string()));
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let diag = a[col][col];
        for row in (col + 1)..3 {
            let factor = a[row][col] / diag;
            a[row][col] = 0.0;
            let (top, bottom) = a.split_at_mut(row);
            for (dst, &src) in bottom[0][(col + 1)..]
                .iter_mut()
                .zip(top[col][(col + 1)..].iter())
            {
                *dst -= factor * src;
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0; 3];
    for i in (0..3).rev() {
        let mut sum = b[i];
        for j in (i + 1)..3 {
            sum -= a[i][j] * x[j];
        }
        x[i] = sum / a[i][i];
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(CenterError::LinAlg("nonfinite 3x3 solution".to_string()));
    }
    Ok(x)
}

/// Invert a nonsingular 3x3 matrix.
pub fn invert_3x3(m: &Mat3) -> Result<Mat3, CenterError> {
    let c0 = solve_3x3(*m, [1.0, 0.0, 0.0])?;
    let c1 = solve_3x3(*m, [0.0, 1.0, 0.0])?;
    let c2 = solve_3x3(*m, [0.0, 0.0, 1.0])?;
    Ok([
        [c0[0], c1[0], c2[0]],
        [c0[1], c1[1], c2[1]],
        [c0[2], c1[2], c2[2]],
    ])
}

/// Cholesky decomposition `L` (`L L^T = A`) for a strictly positive-definite 3x3 matrix.
pub fn cholesky_3x3(a: &Mat3) -> Result<Mat3, CenterError> {
    let mut l = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..=i {
            let sum = a[i][j]
                - l[i][..j]
                    .iter()
                    .zip(l[j][..j].iter())
                    .map(|(&lik, &ljk)| lik * ljk)
                    .sum::<f64>();
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(CenterError::LinAlg(
                        "3x3 matrix is not positive definite".to_string(),
                    ));
                }
                l[i][j] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    Ok(l)
}

pub fn mat6_vec(m: &Mat6, v: &[f64; 6]) -> [f64; 6] {
    let mut out = [0.0; 6];
    for i in 0..6 {
        let mut s = 0.0;
        for j in 0..6 {
            s += m[i][j] * v[j];
        }
        out[i] = s;
    }
    out
}

pub fn mat6_mul(a: &Mat6, b: &Mat6) -> Mat6 {
    let mut out = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            let mut s = 0.0;
            for k in 0..6 {
                s += a[i][k] * b[k][j];
            }
            out[i][j] = s;
        }
    }
    out
}

pub fn mat6_transpose(m: &Mat6) -> Mat6 {
    let mut out = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            out[i][j] = m[j][i];
        }
    }
    out
}

pub fn mat6_add(a: &Mat6, b: &Mat6) -> Mat6 {
    let mut out = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            out[i][j] = a[i][j] + b[i][j];
        }
    }
    out
}

pub fn symmetrize_6x6(m: &Mat6) -> Mat6 {
    let mut out = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            out[i][j] = 0.5 * (m[i][j] + m[j][i]);
        }
    }
    out
}

/// Cholesky decomposition `L` (`L L^T = A`) for a strictly positive-definite 6x6 matrix.
pub fn cholesky_6x6(a: &Mat6) -> Result<Mat6, CenterError> {
    let mut l = [[0.0_f64; 6]; 6];
    for i in 0..6 {
        for j in 0..=i {
            let sum = a[i][j]
                - l[i][..j]
                    .iter()
                    .zip(l[j][..j].iter())
                    .map(|(&lik, &ljk)| lik * ljk)
                    .sum::<f64>();
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(CenterError::LinAlg(
                        "6x6 matrix is not positive definite".to_string(),
                    ));
                }
                l[i][j] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    Ok(l)
}

/// Closed-form symmetric 2x2 PSD eigendecomposition matching `_spectrum` in `fusion_estimation.py`.
///
/// Returns `(eigenvalues_asc, eigenvectors_cols, positive_mask)`.
pub fn spectrum_2x2(matrix: &Mat2) -> Result<([f64; 2], Mat2, [bool; 2]), CenterError> {
    let a = matrix[0][0];
    let b = 0.5 * (matrix[0][1] + matrix[1][0]);
    let d = matrix[1][1];
    if !a.is_finite() || !b.is_finite() || !d.is_finite() {
        return Err(CenterError::LinAlg(
            "nonfinite 2x2 residual covariance".to_string(),
        ));
    }
    let tr = 0.5 * (a + d);
    let df = 0.5 * (a - d);
    let rad = df.hypot(b);
    let l_min = tr - rad;
    let l_max = tr + rad;
    let tolerance = 64.0 * f64::EPSILON * l_min.abs().max(l_max.abs());
    if l_min < -tolerance {
        return Err(CenterError::LinAlg(
            "residual covariance is not positive semidefinite".to_string(),
        ));
    }
    let (v00, v10, v01, v11) = if b == 0.0 {
        if a <= d {
            (1.0, 0.0, 0.0, 1.0)
        } else {
            (0.0, 1.0, 1.0, 0.0)
        }
    } else {
        let (vx, vy) = if (l_max - d).abs() >= b.abs() {
            (l_max - d, b)
        } else {
            (b, l_max - a)
        };
        let inv_norm = 1.0 / vx.hypot(vy);
        let c01 = vx * inv_norm;
        let c11 = vy * inv_norm;
        (-c11, c01, c01, c11)
    };
    Ok((
        [l_min, l_max],
        [[v00, v01], [v10, v11]],
        [l_min > tolerance, l_max > tolerance],
    ))
}

/// Symmetric Jacobi eigensolver for small square matrices (`n <= 6`), sorted ascending.
///
/// Returns `(eigenvalues_asc, eigenvectors)` where column `k` of `eigenvectors` is the `k`-th
/// unit eigenvector (`eigenvectors[row][k]`).
fn jacobi_eigh_sym(n: usize, sym: &[Vec<f64>]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut a = sym.to_vec();
    let mut v = vec![vec![0.0_f64; n]; n];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    let max_abs = a.iter().flatten().fold(0.0_f64, |acc, &x| acc.max(x.abs()));
    if max_abs > 0.0 {
        let eps = f64::EPSILON * max_abs * 1e-2;
        for _sweep in 0..64 {
            let mut max_off = 0.0_f64;
            for (p, row_p) in a.iter().enumerate().take(n) {
                for &val in row_p.iter().take(n).skip(p + 1) {
                    max_off = max_off.max(val.abs());
                }
            }
            if max_off <= eps {
                break;
            }
            for p in 0..n {
                for q in (p + 1)..n {
                    let apq = a[p][q];
                    if apq.abs() <= eps {
                        continue;
                    }
                    let app = a[p][p];
                    let aqq = a[q][q];
                    let tau = (aqq - app) / (2.0 * apq);
                    let t = if tau >= 0.0 {
                        1.0 / (tau + (1.0 + tau * tau).sqrt())
                    } else {
                        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                    };
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let s = t * c;

                    a[p][p] = app - t * apq;
                    a[q][q] = aqq + t * apq;
                    a[p][q] = 0.0;
                    a[q][p] = 0.0;
                    for (r, row_r) in a.iter_mut().enumerate().take(n) {
                        if r != p && r != q {
                            let arp = row_r[p];
                            let arq = row_r[q];
                            row_r[p] = c * arp - s * arq;
                            row_r[q] = s * arp + c * arq;
                        }
                    }
                    let (left, right) = a.split_at_mut(q);
                    let p_row = &mut left[p];
                    let q_row = &mut right[0];
                    for (r, (pr, qr)) in p_row.iter_mut().zip(q_row.iter_mut()).enumerate().take(n)
                    {
                        if r != p && r != q {
                            let old_p = *pr;
                            let old_q = *qr;
                            *pr = c * old_p - s * old_q;
                            *qr = s * old_p + c * old_q;
                        }
                    }
                    for row in v.iter_mut() {
                        let vrp = row[p];
                        let vrq = row[q];
                        row[p] = c * vrp - s * vrq;
                        row[q] = s * vrp + c * vrq;
                    }
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[i][i].total_cmp(&a[j][j]));

    let values: Vec<f64> = order.iter().map(|&idx| a[idx][idx]).collect();
    let mut vectors = vec![vec![0.0_f64; n]; n];
    for (new_col, &old_col) in order.iter().enumerate() {
        for r in 0..n {
            vectors[r][new_col] = v[r][old_col];
        }
    }
    (values, vectors)
}

/// Symmetric 3x3 eigendecomposition, returning `(eigenvalues_asc, eigenvectors_cols)`.
pub fn eigh_sym_3x3(m: &Mat3) -> (Vec3, Mat3) {
    let s = symmetrize_3x3(m);
    let rows: Vec<Vec<f64>> = s.iter().map(|r| r.to_vec()).collect();
    let (vals, vecs) = jacobi_eigh_sym(3, &rows);
    let mut out_vecs = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out_vecs[i][j] = vecs[i][j];
        }
    }
    ([vals[0], vals[1], vals[2]], out_vecs)
}

/// Symmetric 6x6 eigendecomposition, returning `(eigenvalues_asc, eigenvectors_cols)`.
pub fn eigh_sym_6x6(m: &Mat6) -> ([f64; 6], Mat6) {
    let s = symmetrize_6x6(m);
    let rows: Vec<Vec<f64>> = s.iter().map(|r| r.to_vec()).collect();
    let (vals, vecs) = jacobi_eigh_sym(6, &rows);
    let mut out_vals = [0.0; 6];
    let mut out_vecs = [[0.0; 6]; 6];
    for i in 0..6 {
        out_vals[i] = vals[i];
        for j in 0..6 {
            out_vecs[i][j] = vecs[i][j];
        }
    }
    (out_vals, out_vecs)
}

fn covariance_factor_generic(
    n: usize,
    matrix: &[Vec<f64>],
    label: &str,
) -> Result<Vec<Vec<f64>>, CenterError> {
    if matrix.len() != n || matrix.iter().any(|r| r.len() != n) {
        return Err(CenterError::InvalidInput(format!(
            "{label} must be a finite {n}x{n} covariance"
        )));
    }
    if matrix.iter().flatten().any(|x| !x.is_finite()) {
        return Err(CenterError::InvalidInput(format!(
            "{label} must be a finite {n}x{n} covariance"
        )));
    }
    let scale = matrix
        .iter()
        .flatten()
        .fold(0.0_f64, |acc, &x| acc.max(x.abs()));
    let mut normalized = vec![vec![0.0_f64; n]; n];
    if scale != 0.0 {
        for i in 0..n {
            for j in 0..n {
                normalized[i][j] = matrix[i][j] / scale;
            }
        }
    }
    let tolerance = 32.0 * (n as f64) * f64::EPSILON;
    for (i, norm_i) in normalized.iter().enumerate().take(n) {
        for (j, &nij) in norm_i.iter().enumerate().take(n).skip(i + 1) {
            if (nij - normalized[j][i]).abs() > tolerance {
                return Err(CenterError::InvalidInput(format!(
                    "{label} must be symmetric"
                )));
            }
        }
    }
    let mut sym = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        for j in 0..n {
            sym[i][j] = 0.5 * (normalized[i][j] + normalized[j][i]);
        }
    }
    let (eigenvalues, eigenvectors) = jacobi_eigh_sym(n, &sym);
    let min_eig = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
    if min_eig < -tolerance {
        return Err(CenterError::InvalidInput(format!(
            "{label} must be positive semidefinite (negative variance found)"
        )));
    }
    let sqrt_scale = scale.sqrt();
    let mut factor = vec![vec![0.0_f64; n]; n];
    for j in 0..n {
        let s = eigenvalues[j].max(0.0).sqrt() * sqrt_scale;
        for i in 0..n {
            factor[i][j] = eigenvectors[i][j] * s;
        }
    }
    Ok(factor)
}

/// Return PSD square root `F` (`F * F^T == covariance`) for a 2x2 matrix.
pub fn covariance_factor_2x2(covariance: &Mat2, label: &str) -> Result<Mat2, CenterError> {
    let rows: Vec<Vec<f64>> = covariance.iter().map(|r| r.to_vec()).collect();
    let f = covariance_factor_generic(2, &rows, label)?;
    Ok([[f[0][0], f[0][1]], [f[1][0], f[1][1]]])
}

/// Return PSD square root `F` (`F * F^T == covariance`) for a 3x3 matrix.
pub fn covariance_factor_3x3(covariance: &Mat3, label: &str) -> Result<Mat3, CenterError> {
    let rows: Vec<Vec<f64>> = covariance.iter().map(|r| r.to_vec()).collect();
    let f = covariance_factor_generic(3, &rows, label)?;
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = f[i][j];
        }
    }
    Ok(out)
}

/// Return PSD square root `F` (`F * F^T == covariance`) for a 6x6 matrix.
pub fn covariance_factor_6x6(covariance: &Mat6, label: &str) -> Result<Mat6, CenterError> {
    let rows: Vec<Vec<f64>> = covariance.iter().map(|r| r.to_vec()).collect();
    let f = covariance_factor_generic(6, &rows, label)?;
    let mut out = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            out[i][j] = f[i][j];
        }
    }
    Ok(out)
}

/// Result of thin/full-V one-sided Jacobi SVD on an `m x k` matrix `A = U * diag(S) * V^T`.
pub struct ThinSvd {
    /// Columns of `U` (`u[col][row]`), length `k`, each of length `m`.
    /// Columns with `singular[col] == 0.0` are zero vectors.
    pub u_cols: Vec<Vec<f64>>,
    /// Singular values in descending order, length `k`.
    pub singular: Vec<f64>,
    /// Full `k x k` orthogonal right singular matrix `V` (`v[row][col]`, so `V^T[col][row] = v[row][col]`).
    pub v: Vec<Vec<f64>>,
}

/// Compute `A = U * diag(S) * V^T` via one-sided Jacobi SVD for small `k` (e.g. `k <= 3`).
pub fn svd_one_sided_jacobi(rows: &[Vec<f64>], k: usize) -> ThinSvd {
    let m = rows.len();
    if k == 0 {
        return ThinSvd {
            u_cols: vec![],
            singular: vec![],
            v: vec![],
        };
    }
    let mut v = vec![vec![0.0_f64; k]; k];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    if m == 0 {
        return ThinSvd {
            u_cols: vec![vec![]; k],
            singular: vec![0.0; k],
            v,
        };
    }

    // Store columns of B = A * V as b[col][row]
    let mut b: Vec<Vec<f64>> = (0..k)
        .map(|col| (0..m).map(|row| rows[row][col]).collect())
        .collect();

    if k > 1 {
        for _sweep in 0..40 {
            let mut converged = true;
            for p in 0..k {
                for q in (p + 1)..k {
                    let (left, right) = b.split_at_mut(q);
                    let bp_col = &mut left[p];
                    let bq_col = &mut right[0];
                    let mut g_pp = 0.0_f64;
                    let mut g_qq = 0.0_f64;
                    let mut g_pq = 0.0_f64;
                    for (&bp, &bq) in bp_col.iter().zip(bq_col.iter()) {
                        g_pp += bp * bp;
                        g_qq += bq * bq;
                        g_pq += bp * bq;
                    }
                    let thresh = 1e-16 * (g_pp * g_qq).sqrt();
                    if g_pq.abs() <= thresh || g_pq == 0.0 {
                        continue;
                    }
                    converged = false;
                    let tau = (g_qq - g_pp) / (2.0 * g_pq);
                    let t = if tau >= 0.0 {
                        1.0 / (tau + (1.0 + tau * tau).sqrt())
                    } else {
                        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                    };
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let s = t * c;

                    for (bp, bq) in bp_col.iter_mut().zip(bq_col.iter_mut()) {
                        let old_p = *bp;
                        let old_q = *bq;
                        *bp = c * old_p - s * old_q;
                        *bq = s * old_p + c * old_q;
                    }
                    for row in v.iter_mut() {
                        let vp = row[p];
                        let vq = row[q];
                        row[p] = c * vp - s * vq;
                        row[q] = s * vp + c * vq;
                    }
                }
            }
            if converged {
                break;
            }
        }
    }

    let sigmas: Vec<f64> = b
        .iter()
        .map(|col| col.iter().map(|&x| x * x).sum::<f64>().sqrt())
        .collect();

    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b_idx| sigmas[b_idx].total_cmp(&sigmas[a]));

    let mut u_cols = Vec::with_capacity(k);
    let mut singular = Vec::with_capacity(k);
    let mut sorted_v = vec![vec![0.0_f64; k]; k];
    for (new_col, &old_col) in order.iter().enumerate() {
        let s = sigmas[old_col];
        singular.push(s);
        if s > 0.0 {
            let inv_s = 1.0 / s;
            u_cols.push(b[old_col].iter().map(|&x| x * inv_s).collect());
        } else {
            u_cols.push(vec![0.0; m]);
        }
        for r in 0..k {
            sorted_v[r][new_col] = v[r][old_col];
        }
    }
    ThinSvd {
        u_cols,
        singular,
        v: sorted_v,
    }
}

/// Closest approach parameters `(s1, s2, distance, midpoint)` for two unit rays `(o1, d1)` and `(o2, d2)`.
///
/// Returns `None` if `1 - (d1 . d2)^2 < min_sin_angle^2` or either ray depth is `<= min_depth_m`.
pub fn skew_ray_closest_points(
    o1: Vec3,
    d1: Vec3,
    o2: Vec3,
    d2: Vec3,
    min_sin_angle: f64,
    min_depth_m: f64,
) -> Option<(f64, f64, f64, Vec3)> {
    let b = dot3(d1, d2);
    let denom = 1.0 - b * b;
    if denom < min_sin_angle * min_sin_angle {
        return None;
    }
    let w0 = sub3(o1, o2);
    let d = dot3(d1, w0);
    let e = dot3(d2, w0);
    let s1 = (b * e - d) / denom;
    let s2 = (e - b * d) / denom;
    if !(s1 > min_depth_m && s2 > min_depth_m) {
        return None;
    }
    let p1 = add3(o1, scale3(d1, s1));
    let p2 = add3(o2, scale3(d2, s2));
    let diff = sub3(p1, p2);
    let dist = norm3(diff);
    let midpoint = scale3(add3(p1, p2), 0.5);
    Some((s1, s2, dist, midpoint))
}

/// Minimum-weight bipartite assignment (Jonker-Volgenant/Munkres) matching `_linear_sum_assignment`.
pub fn linear_sum_assignment(cost_matrix: &[Vec<f64>]) -> (Vec<usize>, Vec<usize>) {
    let orig_rows = cost_matrix.len();
    if orig_rows == 0 {
        return (vec![], vec![]);
    }
    let orig_cols = cost_matrix[0].len();
    if orig_cols == 0 {
        return (vec![], vec![]);
    }

    let transposed = orig_rows > orig_cols;
    let (n_rows, n_cols) = if transposed {
        (orig_cols, orig_rows)
    } else {
        (orig_rows, orig_cols)
    };

    let mut u = vec![0.0_f64; n_rows + 1];
    let mut v = vec![0.0_f64; n_cols + 1];
    let mut p = vec![0_usize; n_cols + 1];
    let mut way = vec![0_usize; n_cols + 1];

    let get_cost = |r: usize, c: usize| -> f64 {
        if transposed {
            cost_matrix[c][r]
        } else {
            cost_matrix[r][c]
        }
    };

    for i in 1..=n_rows {
        p[0] = i;
        let mut j0 = 0_usize;
        let mut minv = vec![f64::INFINITY; n_cols + 1];
        let mut used = vec![false; n_cols + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0_usize;
            let u_i0 = u[i0];
            for j in 1..=n_cols {
                if !used[j] {
                    let cur = get_cost(i0 - 1, j - 1) - u_i0 - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=n_cols {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(n_rows);
    for (j, &row_p) in p.iter().enumerate().skip(1) {
        if row_p > 0 {
            pairs.push((row_p - 1, j - 1));
        }
    }
    pairs.sort_by_key(|&(r, _c)| r);
    let row_ind: Vec<usize> = pairs.iter().map(|&(r, _)| r).collect();
    let col_ind: Vec<usize> = pairs.iter().map(|&(_, c)| c).collect();
    if transposed {
        (col_ind, row_ind)
    } else {
        (row_ind, col_ind)
    }
}

/// Format a Python string `repr(...)` for ASCII/UTF-8 identifiers to match `hashlib.sha256(repr(ids).encode())`.
fn py_repr_str(s: &str, out: &mut String) {
    let has_single = s.contains('\'');
    let has_double = s.contains('"');
    let quote = if has_single && !has_double { '"' } else { '\'' };
    out.push(quote);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
}

/// Format a slice of `EventId`s identically to Python's `repr(tuple[tuple[str, str, int], ...])`.
pub fn py_repr_event_ids(ids: &[EventId]) -> String {
    let mut out = String::from("(");
    for (idx, (station, session, seq)) in ids.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        out.push('(');
        py_repr_str(station, &mut out);
        out.push_str(", ");
        py_repr_str(session, &mut out);
        out.push_str(", ");
        out.push_str(&seq.to_string());
        out.push(')');
    }
    if ids.len() == 1 {
        out.push(',');
    }
    out.push(')');
    out
}

/// Standard FIPS 180-4 SHA-256 lowercase hex digest (zero external crates).
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0_u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = String::with_capacity(64);
    for word in h {
        out.push_str(&format!("{word:08x}"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skew_ray_intersection_and_midpoint_exact() {
        let o1 = [-10.0, 0.0, 0.0];
        let d1 = normalize3_clamped([10.0, 0.0, 5.0]);
        let o2 = [0.0, -10.0, 0.0];
        let d2 = normalize3_clamped([0.0, 10.0, 5.0]);
        let (s1, s2, dist, mid) = skew_ray_closest_points(o1, d1, o2, d2, 0.01, 0.2).unwrap();
        assert!(s1 > 10.0 && s2 > 10.0);
        assert!(dist < 1e-12);
        assert!((mid[0] - 0.0).abs() < 1e-12);
        assert!((mid[1] - 0.0).abs() < 1e-12);
        assert!((mid[2] - 5.0).abs() < 1e-12);
    }

    #[test]
    fn skew_ray_rejects_parallel_and_behind_camera() {
        let o1 = [0.0, 0.0, 0.0];
        let d1 = [1.0, 0.0, 0.0];
        let o2 = [0.0, 1.0, 0.0];
        assert!(skew_ray_closest_points(o1, d1, o2, d1, 0.01, 0.2).is_none());

        // Intersection behind o1 (s1 < 0)
        let d2 = normalize3_clamped([-1.0, -1.0, 0.0]);
        assert!(skew_ray_closest_points(o1, d1, [0.0, 1.0, 0.0], d2, 0.01, 0.2).is_none());
    }

    #[test]
    fn covariance_factor_handles_zero_singular_and_negative() {
        let z = covariance_factor_3x3(&ZERO3, "zero").unwrap();
        assert_eq!(z, ZERO3);

        let rank1 = [[4.0, 4.0, 0.0], [4.0, 4.0, 0.0], [0.0, 0.0, 0.0]];
        let f = covariance_factor_3x3(&rank1, "rank1").unwrap();
        let recon = mat3_mul(&f, &mat3_transpose(&f));
        for i in 0..3 {
            for j in 0..3 {
                assert!((recon[i][j] - rank1[i][j]).abs() < 1e-11);
            }
        }

        let neg = [[-0.1, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(covariance_factor_3x3(&neg, "neg").is_err());
    }

    #[test]
    fn svd_reconstructs_matrix_and_nullspace() {
        let rows = vec![
            vec![1.0, 2.0, 3.0],
            vec![2.0, 4.0, 6.0],
            vec![0.0, 1.0, 1.0],
            vec![1.0, 0.0, 1.0],
        ];
        let svd = svd_one_sided_jacobi(&rows, 3);
        assert_eq!(svd.singular.len(), 3);
        assert!(svd.singular[2] < 1e-12); // rank 2
                                          // Reconstruct rows from U * S * V^T
        for (r, row_r) in rows.iter().enumerate() {
            for (c, &expected) in row_r.iter().enumerate() {
                let mut val = 0.0;
                for k in 0..3 {
                    val += svd.u_cols[k][r] * svd.singular[k] * svd.v[c][k];
                }
                assert!((val - expected).abs() < 1e-12);
            }
        }
        // Check V orthogonality
        for i in 0..3 {
            for j in 0..3 {
                let d: f64 = (0..3).map(|r| svd.v[r][i] * svd.v[r][j]).sum();
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((d - target).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn linear_sum_assignment_finds_optimal_matching() {
        let cost = vec![
            vec![1.0, 2.0, 100.0],
            vec![2.0, 1.0, 100.0],
            vec![100.0, 100.0, 0.5],
        ];
        let (rows, cols) = linear_sum_assignment(&cost);
        assert_eq!(rows, vec![0, 1, 2]);
        assert_eq!(cols, vec![0, 1, 2]);
    }

    #[test]
    fn sha256_and_py_repr_match_python() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let ids = vec![
            ("s1".to_string(), "sess".to_string(), 1),
            ("s2".to_string(), "sess".to_string(), 2),
        ];
        assert_eq!(
            py_repr_event_ids(&ids),
            "(('s1', 'sess', 1), ('s2', 'sess', 2))"
        );
    }
}
