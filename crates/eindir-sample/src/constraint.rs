//! Linear constraints: motion stays in an affine subspace.
//!
//! A point on the subspace satisfies `direction_k · q = anchor_k`. The
//! directions are linearly independent. An orthonormal frame uses one
//! subtraction per direction in the Euclidean metric. Under a general mass
//! those directions couple, and a frame of rank above one solves
//! `n_i · M^{-1} n_j` jointly. The velocity `v` is whitened, so the
//! constraint on it is orthogonality to `L^T direction_k`. Those images are
//! orthonormalised once, when the metric is bound, and a step only subtracts
//! their components.

use crate::error::{Error, axpy, dot, len_eq};
use crate::metric::{Metric, ORTHONORMAL_TOL};

/// Extra terms in the plane sampler's rounding budget for a projected normal.
///
/// A unit vector projected off `k` other unit vectors picks up about
/// `(dim + 8 (k + 1))` units in the last place. A remainder below that is the
/// component the projection itself created, and it is dropped.
const ROUNDING_TERMS: f64 = 8.0;

/// Orthonormal directions held at fixed anchors.
#[derive(Clone, Debug)]
pub struct Constraint {
    dim: usize,
    /// Row-major directions.
    directions: Vec<f64>,
    anchor: Vec<f64>,
    /// Euclidean-orthonormal rows. [`Self::project_position`] is then one
    /// subtraction per row. The mass-metric update still couples those rows.
    fast: bool,
}

/// `L (L^T n)` for one held direction, computed once for a fixed metric.
#[derive(Clone, Debug)]
pub(crate) struct MetricShift {
    normal: Vec<f64>,
    anchor: f64,
    shift: Vec<f64>,
    denom: f64,
}

/// Mass-metric position correction for one bound constraint.
///
/// [`PositionFix::Split`] is exact at rank one. [`PositionFix::Coupled`] is
/// the joint solve used when two or more directions share a mass.
#[derive(Clone, Debug)]
pub(crate) enum PositionFix {
    /// One subtraction per direction. Exact when the rank is at most one.
    Split(Vec<MetricShift>),
    /// Gram solve of `n_i · M^{-1} n_j`.
    Coupled(CoupledFix),
}

/// Shifts `M^{-1} n_i` and the Gram matrix they came from.
#[derive(Clone, Debug)]
pub(crate) struct CoupledFix {
    normals: Vec<f64>,
    anchors: Vec<f64>,
    shifts: Vec<f64>,
    scales: Vec<f64>,
    gram: Vec<f64>,
    work: Vec<f64>,
    rhs: Vec<f64>,
    rank: usize,
    dim: usize,
}

impl PositionFix {
    /// Move `q` onto the affine subspace along `M^{-1}`.
    ///
    /// # Errors
    ///
    /// [`Error::NonOrthonormal`] when the cached Gram matrix cannot be solved,
    /// and [`Error::NonFinite`] when a coefficient is not finite.
    pub(crate) fn apply(&mut self, q: &mut [f64]) -> Result<(), Error> {
        match self {
            Self::Split(rows) => {
                for row in rows {
                    correct_shift(&row.normal, row.anchor, row.denom, &row.shift, q);
                }
                Ok(())
            }
            Self::Coupled(fix) => fix.apply(q, true),
        }
    }
}

impl CoupledFix {
    fn apply(&mut self, q: &mut [f64], anchored: bool) -> Result<(), Error> {
        let rank = self.rank;
        let dim = self.dim;
        for i in 0..rank {
            let normal = &self.normals[i * dim..(i + 1) * dim];
            let anchor = if anchored { self.anchors[i] } else { 0.0 };
            self.rhs[i] = (dot(normal, q) - anchor) / self.scales[i];
        }
        self.work.copy_from_slice(&self.gram);
        solve(&mut self.work, &mut self.rhs, rank)?;
        for (i, alpha) in self.rhs.iter().enumerate() {
            let shift = &self.shifts[i * dim..(i + 1) * dim];
            axpy(q, -alpha, shift);
        }
        Ok(())
    }
}

/// The velocity-space form of a [`Constraint`] under one [`Metric`].
#[derive(Clone, Debug)]
pub struct Tangent {
    dim: usize,
    /// Row-major orthonormal vectors. `v` is projected off these.
    held: Vec<f64>,
}

impl Constraint {
    /// Hold `directions` (row major, one row each) at `anchor`.
    ///
    /// Orthonormal rows and any other finite linearly independent rows are
    /// accepted. A dropped rank is refused.
    ///
    /// # Errors
    ///
    /// [`Error::NonOrthonormal`] when the rows are linearly dependent,
    /// [`Error::Invalid`] when the lengths disagree, and [`Error::NonFinite`]
    /// when a value is not finite.
    pub fn new(dim: usize, directions: &[f64], anchor: &[f64]) -> Result<Self, Error> {
        if dim == 0 {
            return Err(Error::Invalid("a constraint needs a positive dimension"));
        }
        if anchor.len().saturating_mul(dim) != directions.len() {
            return Err(Error::Invalid(
                "constraint directions do not match the anchors",
            ));
        }
        if !crate::error::all_finite(directions) || !crate::error::all_finite(anchor) {
            return Err(Error::NonFinite);
        }
        let rank = anchor.len();
        let fast = rank == 0 || orthonormal(directions, rank, dim);
        if !fast {
            let mut rows = directions.to_vec();
            if orthonormalize(&mut rows, rank, dim) != rank {
                return Err(Error::NonOrthonormal);
            }
        }
        Ok(Self {
            dim,
            directions: directions.to_vec(),
            anchor: anchor.to_vec(),
            fast,
        })
    }

    /// Hold coordinate `index` at `value`.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `index` is past `dim` or `value` is not finite.
    pub fn axis(dim: usize, index: usize, value: f64) -> Result<Self, Error> {
        if index >= dim {
            return Err(Error::Invalid("the held coordinate is past the dimension"));
        }
        if !value.is_finite() {
            return Err(Error::NonFinite);
        }
        let mut direction = vec![0.0; dim];
        direction[index] = 1.0;
        Self::new(dim, &direction, &[value])
    }

    /// Dimension of `q`.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of held directions.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.anchor.len()
    }

    /// Replace `q` by its projection onto the affine subspace.
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`] when `q` has the wrong length.
    pub fn project_position(&self, q: &mut [f64]) -> Result<(), Error> {
        len_eq(self.dim, q.len())?;
        if self.fast {
            for (k, anchor) in self.anchor.iter().enumerate() {
                let direction = &self.directions[k * self.dim..(k + 1) * self.dim];
                let excess = dot(direction, q) - anchor;
                axpy(q, -excess, direction);
            }
            return Ok(());
        }
        let rank = self.rank();
        let mut gram = vec![0.0; rank * rank];
        let mut rhs = vec![0.0; rank];
        for i in 0..rank {
            let left = &self.directions[i * self.dim..(i + 1) * self.dim];
            rhs[i] = dot(left, q) - self.anchor[i];
            for j in 0..=i {
                let right = &self.directions[j * self.dim..(j + 1) * self.dim];
                let value = dot(left, right);
                gram[i * rank + j] = value;
                gram[j * rank + i] = value;
            }
        }
        solve(&mut gram, &mut rhs, rank)?;
        for (i, alpha) in rhs.iter().enumerate() {
            let direction = &self.directions[i * self.dim..(i + 1) * self.dim];
            axpy(q, -alpha, direction);
        }
        Ok(())
    }

    /// Remove the component along each held direction.
    ///
    /// Anchors are not used. A velocity on the subspace stays there.
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`] when `velocity` has the wrong length.
    pub fn project_velocity(&self, velocity: &mut [f64]) -> Result<(), Error> {
        len_eq(self.dim, velocity.len())?;
        if self.fast {
            for k in 0..self.rank() {
                let direction = &self.directions[k * self.dim..(k + 1) * self.dim];
                let excess = dot(direction, velocity);
                axpy(velocity, -excess, direction);
            }
            return Ok(());
        }
        let rank = self.rank();
        let mut gram = vec![0.0; rank * rank];
        let mut rhs = vec![0.0; rank];
        for i in 0..rank {
            let left = &self.directions[i * self.dim..(i + 1) * self.dim];
            rhs[i] = dot(left, velocity);
            for j in 0..=i {
                let right = &self.directions[j * self.dim..(j + 1) * self.dim];
                let value = dot(left, right);
                gram[i * rank + j] = value;
                gram[j * rank + i] = value;
            }
        }
        solve(&mut gram, &mut rhs, rank)?;
        for (i, alpha) in rhs.iter().enumerate() {
            let direction = &self.directions[i * self.dim..(i + 1) * self.dim];
            axpy(velocity, -alpha, direction);
        }
        Ok(())
    }

    /// Project `q` onto `n_k · q = anchor_k` along `M^{-1}`.
    ///
    /// One direction uses `alpha = (n · q - anchor) / |L^T n|^2`, which is
    /// `q_i -= alpha n_i / m_i` when `M` is diagonal. A frame of rank above
    /// one solves `alpha` from `n_i · M^{-1} n_j`. `scratch` and `image` are
    /// length `dim` and must not alias `q`.
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`] on a length mismatch, [`Error::NoTangent`] when a
    /// direction has no component under `M^{-1}`.
    pub fn project_with_metric(
        &self,
        metric: &Metric,
        q: &mut [f64],
        scratch: &mut [f64],
        image: &mut [f64],
    ) -> Result<(), Error> {
        len_eq(self.dim, q.len())?;
        len_eq(self.dim, metric.dim())?;
        len_eq(self.dim, scratch.len())?;
        len_eq(self.dim, image.len())?;
        self.project_metric(metric, q, scratch, image, true)
    }

    /// Project a velocity onto `n · v = 0` in the mass metric.
    ///
    /// The update is `v <- v - L L^T n alpha` with `alpha = (n · v) / |L^T n|^2`.
    /// On a diagonal mass that is `v_i -= alpha n_i / m_i`.
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`] on a length mismatch, [`Error::NoTangent`] when a
    /// direction has no component under `M^{-1}`.
    pub fn project_velocity_with_metric(
        &self,
        metric: &Metric,
        velocity: &mut [f64],
        scratch: &mut [f64],
        image: &mut [f64],
    ) -> Result<(), Error> {
        len_eq(self.dim, velocity.len())?;
        len_eq(self.dim, metric.dim())?;
        len_eq(self.dim, scratch.len())?;
        len_eq(self.dim, image.len())?;
        self.project_metric(metric, velocity, scratch, image, false)
    }

    fn project_metric(
        &self,
        metric: &Metric,
        q: &mut [f64],
        scratch: &mut [f64],
        image: &mut [f64],
        anchored: bool,
    ) -> Result<(), Error> {
        if self.rank() > 1 {
            return self.project_general_metric(metric, q, anchored);
        }
        for (k, anchor) in self.anchor.iter().enumerate() {
            let direction = &self.directions[k * self.dim..(k + 1) * self.dim];
            metric.apply_transpose(direction, scratch)?;
            let denom = dot(scratch, scratch);
            if !(denom.is_finite() && denom > 0.0) {
                return Err(Error::NoTangent);
            }
            let shift = if anchored { *anchor } else { 0.0 };
            metric.apply(scratch, image)?;
            correct_shift(direction, shift, denom, image, q);
        }
        Ok(())
    }

    /// Position correction cached for one metric.
    ///
    /// Rank one stores `L (L^T n)`. A higher rank stores those shifts and the
    /// Gram matrix `n_i · M^{-1} n_j`, so a later step solves that matrix
    /// again and does not allocate.
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`] on a length mismatch, [`Error::NoTangent`] when a
    /// direction has no component under `M^{-1}`.
    pub(crate) fn position_fix(&self, metric: &Metric) -> Result<PositionFix, Error> {
        len_eq(self.dim, metric.dim())?;
        if self.rank() > 1 {
            return Ok(PositionFix::Coupled(self.coupled_fix(metric)?));
        }
        Ok(PositionFix::Split(self.split_shifts(metric)?))
    }

    fn split_shifts(&self, metric: &Metric) -> Result<Vec<MetricShift>, Error> {
        let mut scratch = vec![0.0; self.dim];
        let mut image = vec![0.0; self.dim];
        let mut rows = Vec::with_capacity(self.rank());
        for (k, anchor) in self.anchor.iter().enumerate() {
            let direction = &self.directions[k * self.dim..(k + 1) * self.dim];
            metric.apply_transpose(direction, &mut scratch)?;
            let denom = dot(&scratch, &scratch);
            if !(denom.is_finite() && denom > 0.0) {
                return Err(Error::NoTangent);
            }
            metric.apply(&scratch, &mut image)?;
            rows.push(MetricShift {
                normal: direction.to_vec(),
                anchor: *anchor,
                shift: image.clone(),
                denom,
            });
        }
        Ok(rows)
    }

    fn coupled_fix(&self, metric: &Metric) -> Result<CoupledFix, Error> {
        let rank = self.rank();
        let dim = self.dim;
        let mut scratch = vec![0.0; dim];
        let mut image = vec![0.0; dim];
        let mut whitened = vec![0.0; rank * dim];
        let mut normals = Vec::with_capacity(rank * dim);
        let mut anchors = Vec::with_capacity(rank);
        let mut scales = Vec::with_capacity(rank);
        let mut shifts = Vec::with_capacity(rank * dim);
        for (k, anchor) in self.anchor.iter().enumerate() {
            let direction = &self.directions[k * dim..(k + 1) * dim];
            metric.apply_transpose(direction, &mut scratch)?;
            let denom = dot(&scratch, &scratch);
            let scale = denom.sqrt();
            if !(scale.is_finite() && scale > 0.0) {
                return Err(Error::NoTangent);
            }
            for value in &mut scratch {
                *value /= scale;
            }
            whitened[k * dim..(k + 1) * dim].copy_from_slice(&scratch);
            metric.apply(&scratch, &mut image)?;
            normals.extend_from_slice(direction);
            anchors.push(*anchor);
            scales.push(scale);
            shifts.extend_from_slice(&image);
        }
        let mut gram = vec![0.0; rank * rank];
        for i in 0..rank {
            let left = &whitened[i * dim..(i + 1) * dim];
            for j in 0..=i {
                let right = &whitened[j * dim..(j + 1) * dim];
                let value = dot(left, right);
                gram[i * rank + j] = value;
                gram[j * rank + i] = value;
            }
        }
        Ok(CoupledFix {
            normals,
            anchors,
            shifts,
            scales,
            gram: gram.clone(),
            work: gram,
            rhs: vec![0.0; rank],
            rank,
            dim,
        })
    }

    /// Bind this constraint to `metric`.
    ///
    /// The result is what a step projects the whitened velocity with.
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`] when the metric has a different dimension.
    pub fn bind(&self, metric: &Metric) -> Result<Tangent, Error> {
        len_eq(self.dim, metric.dim())?;
        let rank = self.rank();
        let mut raw = vec![0.0; rank * self.dim];
        let mut image = vec![0.0; self.dim];
        for k in 0..rank {
            let direction = &self.directions[k * self.dim..(k + 1) * self.dim];
            metric.apply_transpose(direction, &mut image)?;
            raw[k * self.dim..(k + 1) * self.dim].copy_from_slice(&image);
        }
        let kept = orthonormalize(&mut raw, rank, self.dim);
        raw.truncate(kept * self.dim);
        Ok(Tangent {
            dim: self.dim,
            held: raw,
        })
    }

    fn project_general_metric(
        &self,
        metric: &Metric,
        q: &mut [f64],
        anchored: bool,
    ) -> Result<(), Error> {
        let mut fix = self.coupled_fix(metric)?;
        fix.apply(q, anchored)
    }
}

impl Tangent {
    /// No constraint.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] when `dim` is zero.
    pub fn free(dim: usize) -> Result<Self, Error> {
        if dim == 0 {
            return Err(Error::Invalid("a tangent space needs a positive dimension"));
        }
        Ok(Self {
            dim,
            held: Vec::new(),
        })
    }

    /// Dimension of the velocity this tangent projects.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of independent velocity constraints.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.held.len().checked_div(self.dim).unwrap_or(0)
    }

    /// Subtract the held components of `v`.
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`] when `v` has the wrong length.
    pub fn project(&self, v: &mut [f64]) -> Result<(), Error> {
        len_eq(self.dim, v.len())?;
        let rank = self.rank();
        for k in 0..rank {
            let direction = &self.held[k * self.dim..(k + 1) * self.dim];
            let component = dot(direction, v);
            axpy(v, -component, direction);
        }
        Ok(())
    }
}

fn correct_shift(normal: &[f64], anchor: f64, denom: f64, shift: &[f64], q: &mut [f64]) {
    let alpha = (dot(normal, q) - anchor) / denom;
    axpy(q, -alpha, shift);
}

fn orthonormal(modes: &[f64], rank: usize, dim: usize) -> bool {
    for i in 0..rank {
        for j in 0..=i {
            let left = &modes[i * dim..(i + 1) * dim];
            let right = &modes[j * dim..(j + 1) * dim];
            let gram = dot(left, right);
            let target = if i == j { 1.0 } else { 0.0 };
            if (gram - target).abs() > ORTHONORMAL_TOL {
                return false;
            }
        }
    }
    true
}

/// In-place modified Gram-Schmidt. Returns the number of rows kept.
fn orthonormalize(rows: &mut [f64], rank: usize, dim: usize) -> usize {
    let mut kept = 0;
    for i in 0..rank {
        if kept != i {
            rows.copy_within(i * dim..(i + 1) * dim, kept * dim);
        }
        for j in 0..kept {
            let (head, tail) = rows.split_at_mut(kept * dim);
            let previous = &head[j * dim..(j + 1) * dim];
            let row = &mut tail[..dim];
            let coef = dot(previous, row);
            axpy(row, -coef, previous);
        }
        let row = &mut rows[kept * dim..(kept + 1) * dim];
        let raw = dot(row, row).sqrt();
        let floor =
            (dim as f64 + ROUNDING_TERMS * (kept as f64 + 1.0)) * f64::EPSILON * raw.max(1.0);
        if raw > floor {
            for slot in row.iter_mut() {
                *slot /= raw;
            }
            kept += 1;
        }
    }
    kept
}

fn solve(matrix: &mut [f64], rhs: &mut [f64], rank: usize) -> Result<(), Error> {
    let mut scale = 0.0_f64;
    for value in matrix.iter() {
        scale = scale.max(value.abs());
    }
    let floor = (rank as f64) * f64::EPSILON * scale.max(1.0);
    for col in 0..rank {
        let mut pivot = col;
        let mut best = matrix[col * rank + col].abs();
        for row in (col + 1)..rank {
            let value = matrix[row * rank + col].abs();
            if value > best {
                best = value;
                pivot = row;
            }
        }
        if !(best.is_finite() && best > floor) {
            return Err(Error::NonOrthonormal);
        }
        if pivot != col {
            for slot in 0..rank {
                matrix.swap(col * rank + slot, pivot * rank + slot);
            }
            rhs.swap(col, pivot);
        }
        let diag = matrix[col * rank + col];
        for row in (col + 1)..rank {
            let factor = matrix[row * rank + col] / diag;
            for slot in col..rank {
                let update = factor * matrix[col * rank + slot];
                matrix[row * rank + slot] -= update;
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    for row in (0..rank).rev() {
        let mut value = rhs[row];
        for slot in (row + 1)..rank {
            value -= matrix[row * rank + slot] * rhs[slot];
        }
        value /= matrix[row * rank + row];
        if !value.is_finite() {
            return Err(Error::NonFinite);
        }
        rhs[row] = value;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_independent_frame_projects_onto_the_intersection() {
        let constraint =
            Constraint::new(3, &[1.0, 0.0, 0.0, 1.0, 1.0, 0.0], &[0.0, 0.0]).expect("independent");
        let mut point = [1.0, 2.0, 3.0];
        constraint.project_position(&mut point).unwrap();
        assert!(point[0].abs() < 1e-12);
        assert!(point[1].abs() < 1e-12);
        assert!((point[2] - 3.0).abs() < 1e-12);
    }

    #[test]
    fn a_repeated_direction_is_refused() {
        let error = Constraint::new(2, &[1.0, 0.0, 2.0, 0.0], &[0.0, 0.0]);
        assert!(matches!(error, Err(Error::NonOrthonormal)));
    }

    #[test]
    fn an_orthonormal_frame_meets_every_plane_under_a_diagonal_metric() {
        // Rotated axes stay Euclidean-orthonormal. Under L = diag(1, 2) the
        // mass-metric images are not orthogonal, so one subtraction per row
        // restores the second plane and leaves the first.
        let s = 0.5_f64.sqrt();
        let directions = [s, s, -s, s];
        let constraint = Constraint::new(2, &directions, &[0.0, 0.0]).expect("frame");
        let metric = Metric::diagonal(&[1.0, 2.0]).expect("metric");
        let mut point = [1.0, 0.0];
        let mut velocity = [1.0, -0.5];
        let mut scratch = [0.0; 2];
        let mut image = [0.0; 2];
        constraint
            .project_with_metric(&metric, &mut point, &mut scratch, &mut image)
            .expect("position");
        let first = dot(&directions[..2], &point);
        let second = dot(&directions[2..], &point);
        assert!(
            first.abs() < 1e-12 && second.abs() < 1e-12,
            "position {point:?} residuals {first} {second}"
        );
        constraint
            .project_velocity_with_metric(&metric, &mut velocity, &mut scratch, &mut image)
            .expect("velocity");
        let first_v = dot(&directions[..2], &velocity);
        let second_v = dot(&directions[2..], &velocity);
        assert!(
            first_v.abs() < 1e-12 && second_v.abs() < 1e-12,
            "velocity {velocity:?} residuals {first_v} {second_v}"
        );
    }

    #[test]
    fn a_skew_frame_meets_both_planes_under_a_diagonal_metric() {
        let constraint =
            Constraint::new(3, &[1.0, 0.0, 0.0, 1.0, 1.0, 0.0], &[0.0, 0.0]).expect("frame");
        let metric = Metric::diagonal(&[1.0, 2.0, 0.5]).expect("metric");
        let mut point = [1.0, 2.0, 3.0];
        let mut scratch = [0.0; 3];
        let mut image = [0.0; 3];
        constraint
            .project_with_metric(&metric, &mut point, &mut scratch, &mut image)
            .expect("position");
        assert!(point[0].abs() < 1e-12, "{point:?}");
        assert!((point[0] + point[1]).abs() < 1e-12, "{point:?}");
        assert!((point[2] - 3.0).abs() < 1e-12, "{point:?}");
    }

    #[test]
    fn extreme_scales_are_accepted_and_meet_both_planes() {
        let constraint = Constraint::new(2, &[1.0, 0.0, 0.0, 1.0], &[0.0, 0.0]).expect("frame");
        let metric = Metric::diagonal(&[1e-8, 1e8]).expect("metric");
        let mut point = [0.4, -0.7];
        let mut scratch = [0.0; 2];
        let mut image = [0.0; 2];
        constraint
            .project_with_metric(&metric, &mut point, &mut scratch, &mut image)
            .expect("position");
        assert!(point[0].abs() < 1e-9 && point[1].abs() < 1e-9, "{point:?}");
        let mut owned = [0.4, -0.7];
        let mut fix = constraint.position_fix(&metric).expect("fix");
        fix.apply(&mut owned).expect("owned");
        assert_eq!(point[0].to_bits(), owned[0].to_bits());
        assert_eq!(point[1].to_bits(), owned[1].to_bits());
    }

    #[test]
    fn random_frames_meet_every_plane_under_random_metrics() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(0xC4C4_0001);
        let bank = [1e-8_f64, 1e-4, 0.5, 1.0, 3.0, 1e4, 1e8];
        let mut landed = 0u32;
        for _ in 0..48 {
            let dim = 3usize;
            let rank = 2usize;
            let mut directions = vec![0.0; rank * dim];
            for value in &mut directions {
                *value = rng.random_range(-1.0..1.0);
            }
            let Ok(constraint) = Constraint::new(dim, &directions, &[0.2, -0.1]) else {
                continue;
            };
            let scales: Vec<f64> = (0..dim)
                .map(|_| bank[rng.random_range(0..bank.len())])
                .collect();
            let Ok(metric) = Metric::diagonal(&scales) else {
                continue;
            };
            let mut point: Vec<f64> = (0..dim).map(|_| rng.random_range(-2.0..2.0)).collect();
            let mut owned = point.clone();
            let mut scratch = vec![0.0; dim];
            let mut image = vec![0.0; dim];
            constraint
                .project_with_metric(&metric, &mut point, &mut scratch, &mut image)
                .expect("free");
            let mut fix = constraint.position_fix(&metric).expect("fix");
            fix.apply(&mut owned).expect("owned");
            for (left, right) in point.iter().zip(&owned) {
                assert_eq!(left.to_bits(), right.to_bits());
            }
            for (row, anchor) in directions.chunks(dim).zip([0.2, -0.1]) {
                let residual = dot(row, &point) - anchor;
                assert!(
                    residual.abs() < 1e-8,
                    "residual {residual} at {point:?} scales {scales:?}"
                );
            }
            landed += 1;
        }
        assert!(landed >= 40, "only {landed} frames were independent");
    }
}
