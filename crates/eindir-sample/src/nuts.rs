//! Multinomial NUTS on the whitened velocity.
//!
//! The trajectory doubles in a random direction. Hoffman and Gelman, JMLR 15
//! (2014), algorithm 6, do not merge a doubling that diverged, left the
//! support, or turned. The candidate stays the one drawn from the tree built
//! before that doubling. The acceptance statistic is the mean over leapfrog
//! leaves. The U-turn test is the generalized one of Betancourt (2017,
//! arXiv:1701.02434): with the velocity whitened, `v_left · rho <= 0` or
//! `v_right · rho <= 0`, where `rho` is the sum of the whitened velocities.
//!
//! Gradients are the ones the integrator cached. A leaf does not evaluate
//! the target a second time.

use rand::Rng;

use crate::constraint::{Constraint, Tangent};
use crate::error::Error;
use crate::hmc::{DEPTH_GROWTH_BOUND, Drawing, Setup};
use crate::integrator::{Geometry, Phase, Scratch, StepResult, leapfrog};
use crate::metric::Metric;
use crate::metropolis::{EnergyCap, acceptance_statistic};
use crate::momentum::{Draw, kinetic};
use crate::target::Target;

/// Leaf slots at [`DEPTH_GROWTH_BOUND`]. A deeper request stops and reports capped.
pub(crate) const MAX_GROWN_LEAVES: usize = 1 << DEPTH_GROWTH_BOUND;

/// Leaf store for one trajectory. The first call allocates it. Later calls reuse it.
#[derive(Clone, Debug)]
pub(crate) struct Arena {
    dim: usize,
    leaf_slots: usize,
    q: Vec<f64>,
    v: Vec<f64>,
    g: Vec<f64>,
    energy: Vec<f64>,
    rho: Vec<f64>,
    bad: Vec<f64>,
}

impl Default for Arena {
    fn default() -> Self {
        Self::new(0)
    }
}

impl Arena {
    pub(crate) fn new(dim: usize) -> Self {
        Self {
            dim,
            leaf_slots: 0,
            q: Vec::new(),
            v: Vec::new(),
            g: Vec::new(),
            energy: Vec::new(),
            rho: Vec::new(),
            bad: vec![0.0; dim],
        }
    }

    /// Make room for `leaves` positions and twice that many summed velocities.
    pub(crate) fn reserve(&mut self, dim: usize, leaves: usize) {
        let rho_slots = leaves.saturating_mul(4).max(2);
        let enough = self.dim == dim
            && self.leaf_slots >= leaves
            && self.q.len() >= leaves.saturating_mul(dim)
            && self.rho.len() >= rho_slots.saturating_mul(dim);
        if enough {
            return;
        }
        self.dim = dim;
        self.leaf_slots = leaves;
        self.q.resize(leaves.saturating_mul(dim), 0.0);
        self.v.resize(leaves.saturating_mul(dim), 0.0);
        self.g.resize(leaves.saturating_mul(dim), 0.0);
        self.energy.resize(leaves, 0.0);
        self.rho.resize(rho_slots.saturating_mul(dim), 0.0);
        self.bad.resize(dim, 0.0);
    }

    /// Grow geometrically until `leaves` positions fit.
    ///
    /// Returns false before a doubling that would pass [`MAX_GROWN_LEAVES`]
    /// or overflow. The caller then reports the trajectory as capped.
    pub(crate) fn grow(&mut self, leaves: usize) -> bool {
        if leaves <= self.leaf_slots {
            return true;
        }
        if leaves > MAX_GROWN_LEAVES {
            return false;
        }
        let mut size = self.leaf_slots.max(1);
        while size < leaves {
            let Some(doubled) = size.checked_mul(2) else {
                return false;
            };
            if doubled > MAX_GROWN_LEAVES {
                return false;
            }
            size = doubled;
        }
        self.reserve(self.dim, size);
        true
    }
}

#[derive(Clone, Copy)]
struct Node {
    left: u32,
    right: u32,
    candidate: u32,
    rho: u32,
    log_w: f64,
    leaves: u32,
    accept_sum: f64,
    diverged: bool,
    boundary: bool,
    exhausted: bool,
    turned: bool,
}

struct Walk {
    next_leaf: u32,
    next_rho: u32,
    evaluations: u32,
}

struct Trip<'a, T, R>
where
    T: Target + ?Sized,
    R: Rng + ?Sized,
{
    target: &'a mut T,
    metric: &'a Metric,
    constraint: Option<&'a Constraint>,
    tangent: &'a Tangent,
    draw: Draw,
    kt: f64,
    eps: f64,
    h0: f64,
    log_w0: f64,
    arena: &'a mut Arena,
    scratch: &'a mut Scratch,
    walk: Walk,
    rng: &'a mut R,
    energy: EnergyCap,
}

pub(crate) struct NutsSpec {
    pub(crate) draw: Draw,
    pub(crate) kt: f64,
    pub(crate) eps: f64,
    pub(crate) max_depth: u32,
    pub(crate) energy: EnergyCap,
    /// Opening Hamiltonian. The caller has already refused a non-finite value.
    pub(crate) h0: f64,
}

pub(crate) struct NutsState<'a> {
    pub(crate) q: &'a mut [f64],
    pub(crate) v: &'a mut [f64],
    pub(crate) g: &'a mut [f64],
    pub(crate) energy: &'a mut f64,
    pub(crate) divergent: &'a mut [f64],
    pub(crate) diverged: &'a mut bool,
}

/// One NUTS transition. `state.v` has already been drawn.
///
/// [`NutsSpec::h0`] is the opening Hamiltonian. A leaf still computes its
/// own kinetic energy.
pub(crate) fn transition<T, R>(
    target: &mut T,
    setup: &Setup<'_>,
    spec: NutsSpec,
    state: &mut NutsState<'_>,
    arena: &mut Arena,
    scratch: &mut Scratch,
    rng: &mut R,
) -> Result<Drawing, Error>
where
    T: Target + ?Sized,
    R: Rng + ?Sized,
{
    if !arena.grow(1) {
        return Err(Error::Invalid("the NUTS leaf store does not fit"));
    }
    store_leaf(arena, 0, state.q, state.v, state.g, *state.energy);
    store_rho_from(arena, 0, state.v);
    let h0 = spec.h0;
    let log_w0 = -h0 / spec.kt;
    let mut trip = Trip {
        target,
        metric: setup.metric,
        constraint: setup.constraint,
        tangent: setup.tangent,
        draw: spec.draw,
        kt: spec.kt,
        eps: spec.eps,
        h0,
        log_w0,
        arena,
        scratch,
        walk: Walk {
            next_leaf: 1,
            next_rho: 1,
            evaluations: 0,
        },
        rng,
        energy: spec.energy,
    };
    let mut candidate = 0u32;
    let mut left = 0u32;
    let mut right = 0u32;
    let mut rho = 0u32;
    let mut log_w = log_w0;
    let mut leaves = 0u32;
    let mut accept_sum = 0.0;
    let mut depth = 0u32;
    let mut saw_divergence = false;
    let mut saw_boundary = false;
    let mut stopped = false;
    let mut saw_exhausted = false;
    let mut growth_capped = false;
    let limit = spec.max_depth.min(DEPTH_GROWTH_BOUND);
    while depth < limit {
        let need = 1usize
            .checked_shl(depth.saturating_add(1))
            .unwrap_or(usize::MAX);
        if !trip.arena.grow(need) {
            growth_capped = true;
            break;
        }
        let sign = if trip.rng.random::<f64>() < 0.5 {
            -1.0
        } else {
            1.0
        };
        let from = if sign < 0.0 { left } else { right };
        let sub = build(&mut trip, depth, from, sign)?;
        leaves += sub.leaves;
        accept_sum += sub.accept_sum;
        depth += 1;
        // A doubling that diverged, left the support, or turned is dropped.
        // The candidate remains the draw from the tree built before it.
        if sub.diverged || sub.boundary || sub.exhausted || sub.turned {
            saw_divergence = sub.diverged;
            saw_boundary = sub.boundary;
            saw_exhausted = sub.exhausted;
            stopped = true;
            break;
        }
        if take_new(sub.log_w, log_w, trip.rng) {
            candidate = sub.candidate;
        }
        log_w = rgsafemath_core::log_add_exp_certified(log_w, sub.log_w);
        if sign < 0.0 {
            left = sub.left;
        } else {
            right = sub.right;
        }
        let merged = trip.walk.next_rho;
        trip.walk.next_rho += 1;
        add_rho(trip.arena, merged, rho, sub.rho);
        rho = merged;
        if uturn(trip.arena, left, right, rho) {
            stopped = true;
            break;
        }
    }
    let capped = growth_capped || (depth == limit && !stopped);
    if saw_exhausted {
        candidate = 0;
    }
    load_leaf(
        trip.arena,
        candidate,
        state.q,
        state.v,
        state.g,
        state.energy,
    );
    let h1 = *state.energy + kinetic(spec.draw, state.v, spec.kt).unwrap_or(h0);
    let reduced = (h1 - h0) / spec.kt;
    let energy_error = if reduced.is_finite() { reduced } else { 0.0 };
    if saw_divergence {
        let n = trip.arena.dim;
        state.divergent[..n].copy_from_slice(&trip.arena.bad[..n]);
        *state.diverged = true;
    }
    let accept_stat = if leaves == 0 {
        0.0
    } else {
        accept_sum / f64::from(leaves)
    };
    Ok(Drawing {
        accepted: candidate != 0 && !saw_exhausted,
        accept_stat,
        energy_error,
        divergence: saw_divergence && !saw_exhausted,
        boundary: saw_boundary && !saw_exhausted,
        exhausted: saw_exhausted,
        evaluations: trip.walk.evaluations,
        depth,
        leaves,
        capped,
        divergent_point: if saw_divergence {
            state.divergent.to_vec()
        } else {
            Vec::new()
        },
    })
}

fn take_new<R: Rng + ?Sized>(log_new: f64, log_old: f64, rng: &mut R) -> bool {
    let ratio = rgsafemath_core::exp_certified(log_new - log_old);
    if !ratio.is_finite() {
        return log_new > log_old;
    }
    rng.random::<f64>() < ratio.min(1.0)
}

fn build<T, R>(trip: &mut Trip<'_, T, R>, depth: u32, from: u32, sign: f64) -> Result<Node, Error>
where
    T: Target + ?Sized,
    R: Rng + ?Sized,
{
    if depth == 0 {
        return leap_one(trip, from, sign);
    }
    let left_half = build(trip, depth - 1, from, sign)?;
    if left_half.turned || left_half.diverged || left_half.boundary {
        return Ok(left_half);
    }
    let start = if sign < 0.0 {
        left_half.left
    } else {
        left_half.right
    };
    let right_half = build(trip, depth - 1, start, sign)?;
    if right_half.diverged || right_half.boundary || right_half.turned {
        return Ok(Node {
            left: left_half.left,
            right: left_half.right,
            candidate: left_half.candidate,
            rho: left_half.rho,
            log_w: left_half.log_w,
            leaves: left_half.leaves + right_half.leaves,
            accept_sum: left_half.accept_sum + right_half.accept_sum,
            diverged: right_half.diverged,
            boundary: right_half.boundary,
            exhausted: right_half.exhausted || left_half.exhausted,
            turned: true,
        });
    }
    let log_w = rgsafemath_core::log_add_exp_certified(left_half.log_w, right_half.log_w);
    let ratio = rgsafemath_core::exp_certified(right_half.log_w - log_w);
    let candidate = if ratio.is_finite() && trip.rng.random::<f64>() < ratio {
        right_half.candidate
    } else {
        left_half.candidate
    };
    let rho = trip.walk.next_rho;
    trip.walk.next_rho += 1;
    add_rho(trip.arena, rho, left_half.rho, right_half.rho);
    let (left, right) = if sign < 0.0 {
        (right_half.left, left_half.right)
    } else {
        (left_half.left, right_half.right)
    };
    let turned = uturn(trip.arena, left, right, rho);
    Ok(Node {
        left,
        right,
        candidate,
        rho,
        log_w,
        leaves: left_half.leaves + right_half.leaves,
        accept_sum: left_half.accept_sum + right_half.accept_sum,
        diverged: false,
        boundary: false,
        exhausted: left_half.exhausted || right_half.exhausted,
        turned,
    })
}

fn leap_one<T, R>(trip: &mut Trip<'_, T, R>, from: u32, sign: f64) -> Result<Node, Error>
where
    T: Target + ?Sized,
    R: Rng + ?Sized,
{
    let n = trip.arena.dim;
    let id = trip.walk.next_leaf;
    let from_at = from as usize * n;
    let to_at = id as usize * n;
    trip.arena.q.copy_within(from_at..from_at + n, to_at);
    trip.arena.v.copy_within(from_at..from_at + n, to_at);
    trip.arena.g.copy_within(from_at..from_at + n, to_at);
    let mut energy = trip.arena.energy[from as usize];
    let eps = sign * trip.eps;
    let draw = trip.draw;
    let kt = trip.kt;
    // `admit` can refuse the point before any evaluation. Charge the
    // gradients the integrator actually spent, not one per attempt.
    let (spent, result) = {
        let Trip {
            arena,
            scratch,
            target,
            metric,
            constraint,
            tangent,
            ..
        } = &mut *trip;
        leapfrog(
            &mut Geometry {
                target,
                metric,
                constraint: *constraint,
                tangent,
            },
            &mut Phase {
                q: &mut arena.q[to_at..to_at + n],
                v: &mut arena.v[to_at..to_at + n],
                gradient: &mut arena.g[to_at..to_at + n],
                energy: &mut energy,
            },
            draw,
            kt,
            scratch,
            eps,
        )?
    };
    trip.walk.evaluations += spent;
    let stopped = Node {
        left: from,
        right: from,
        candidate: from,
        rho: 0,
        log_w: f64::NEG_INFINITY,
        leaves: 1,
        accept_sum: 0.0,
        diverged: false,
        boundary: false,
        exhausted: false,
        turned: true,
    };
    match result {
        StepResult::Boundary => {
            return Ok(Node {
                boundary: true,
                ..stopped
            });
        }
        StepResult::Divergent | StepResult::Exhausted => {
            if result == StepResult::Exhausted {
                return Ok(Node {
                    exhausted: true,
                    ..stopped
                });
            }
            remember_bad(trip.arena, to_at);
            return Ok(Node {
                diverged: true,
                ..stopped
            });
        }
        StepResult::Moved => {}
    }
    let k = match kinetic(trip.draw, &trip.arena.v[to_at..to_at + n], trip.kt) {
        Ok(value) => value,
        Err(_) => {
            remember_bad(trip.arena, to_at);
            return Ok(Node {
                diverged: true,
                ..stopped
            });
        }
    };
    let reduced = (energy + k - trip.h0) / trip.kt;
    if trip.energy.exceeded(reduced) {
        remember_bad(trip.arena, to_at);
        return Ok(Node {
            diverged: true,
            ..stopped
        });
    }
    trip.arena.energy[id as usize] = energy;
    let rho = trip.walk.next_rho;
    let rho_at = rho as usize * n;
    {
        let Arena { v, rho, .. } = &mut *trip.arena;
        rho[rho_at..rho_at + n].copy_from_slice(&v[to_at..to_at + n]);
    }
    trip.walk.next_leaf += 1;
    trip.walk.next_rho += 1;
    let log_w = -(energy + k) / trip.kt;
    Ok(Node {
        left: id,
        right: id,
        candidate: id,
        rho,
        log_w,
        leaves: 1,
        accept_sum: acceptance_statistic(log_w - trip.log_w0),
        diverged: false,
        boundary: false,
        exhausted: false,
        turned: false,
    })
}

fn remember_bad(arena: &mut Arena, at: usize) {
    let n = arena.dim;
    let Arena { q, bad, .. } = arena;
    bad[..n].copy_from_slice(&q[at..at + n]);
}

fn store_leaf(arena: &mut Arena, id: u32, q: &[f64], v: &[f64], g: &[f64], energy: f64) {
    let n = arena.dim;
    let start = id as usize * n;
    let end = start + n;
    arena.q[start..end].copy_from_slice(&q[..n]);
    arena.v[start..end].copy_from_slice(&v[..n]);
    arena.g[start..end].copy_from_slice(&g[..n]);
    arena.energy[id as usize] = energy;
}

fn store_rho_from(arena: &mut Arena, rho: u32, v: &[f64]) {
    let n = arena.dim;
    let start = rho as usize * n;
    arena.rho[start..start + n].copy_from_slice(&v[..n]);
}

fn load_leaf(
    arena: &Arena,
    id: u32,
    q: &mut [f64],
    v: &mut [f64],
    g: &mut [f64],
    energy: &mut f64,
) {
    let n = arena.dim;
    let start = id as usize * n;
    let end = start + n;
    q[..n].copy_from_slice(&arena.q[start..end]);
    v[..n].copy_from_slice(&arena.v[start..end]);
    g[..n].copy_from_slice(&arena.g[start..end]);
    *energy = arena.energy[id as usize];
}

fn add_rho(arena: &mut Arena, dest: u32, left: u32, right: u32) {
    let n = arena.dim;
    let d = dest as usize * n;
    let a = left as usize * n;
    let b = right as usize * n;
    for i in 0..n {
        let sum = arena.rho[a + i] + arena.rho[b + i];
        arena.rho[d + i] = sum;
    }
}

fn uturn(arena: &Arena, left: u32, right: u32, rho: u32) -> bool {
    let n = arena.dim;
    let vl = &arena.v[left as usize * n..left as usize * n + n];
    let vr = &arena.v[right as usize * n..right as usize * n + n];
    let sum = &arena.rho[rho as usize * n..rho as usize * n + n];
    crate::error::dot(vl, sum) <= 0.0 || crate::error::dot(vr, sum) <= 0.0
}

#[cfg(test)]
mod tests {
    use super::{Arena, MAX_GROWN_LEAVES};

    #[test]
    fn grow_refuses_past_the_bound() {
        let mut arena = Arena::new(1);
        assert!(arena.grow(1));
        assert!(!arena.grow(MAX_GROWN_LEAVES + 1));
        assert!(arena.leaf_slots < MAX_GROWN_LEAVES);
    }
}
