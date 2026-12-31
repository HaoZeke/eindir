//! Allocations on a later transition.
//!
//! The first call may build a buffer. The next call of the same kernel
//! should reuse it.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Mutex;

use eindir_sample::langevin::{
    LangevinConfig, LangevinGeometry, MetricRun, StepContext, baoab_diagonal, baoab_on_metric,
};
use eindir_sample::{
    Adapting, Chain, Constraint, Evaluation, Frozen, GhmcConfig, HmcConfig, Kernel, Metric,
    NutsConfig, SamplePlan, Setup, Slot, Tangent, Target,
};
use rand::SeedableRng;
use rand::rngs::StdRng;

static LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    static GUARD: Cell<bool> = const { Cell::new(false) };
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
}

struct CountAlloc;

// SAFETY: the counter lives on the allocating thread, and every allocation
// goes to the system allocator. A thread that is not measuring is ignored,
// so a parallel test cannot change this thread's count.
unsafe impl GlobalAlloc for CountAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = GUARD.try_with(|guard| {
            if guard.get() {
                return;
            }
            guard.set(true);
            if ACTIVE.with(|active| active.get()) {
                COUNT.with(|count| count.set(count.get().saturating_add(1)));
            }
            guard.set(false);
        });
        // SAFETY: `layout` is the layout the caller asked the global allocator to use.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from this allocator with `layout`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountAlloc = CountAlloc;

fn reset_allocs() {
    GUARD.with(|_| {});
    ACTIVE.with(|active| active.set(true));
    COUNT.with(|count| count.set(0));
}

fn allocs() -> usize {
    COUNT.with(|count| count.get())
}

fn exclusive(body: impl FnOnce()) {
    let _guard = LOCK.lock().expect("allocation lock");
    body();
}

struct Scaled {
    variance: Vec<f64>,
}

impl Target for Scaled {
    fn dim(&self) -> usize {
        self.variance.len()
    }

    fn evaluate(
        &mut self,
        q: &[f64],
        gradient: &mut [f64],
    ) -> Result<Evaluation, eindir_sample::Error> {
        let mut potential = 0.0;
        for i in 0..q.len() {
            potential += q[i] * q[i] / (2.0 * self.variance[i]);
            gradient[i] = q[i] / self.variance[i];
        }
        Ok(Evaluation::Energy(potential))
    }
}

fn setup(dim: usize) -> (Metric, Tangent) {
    let metric = Metric::identity(dim).expect("metric");
    let tangent = Tangent::free(dim).expect("tangent");
    (metric, tangent)
}

#[test]
fn a_later_hmc_transition_allocates_nothing() {
    exclusive(hmc_later);
}

fn hmc_later() {
    let mut target = Scaled {
        variance: vec![1.0],
    };
    let mut rng = StdRng::seed_from_u64(0xE4AC_7517);
    let mut chain = Chain::from_target(&mut target, &[0.0], 1.0, &mut rng).expect("start");
    let (metric, tangent) = setup(1);
    let config = HmcConfig::new(0.2, 6).expect("config");
    let step = Setup {
        metric: &metric,
        constraint: None,
        tangent: &tangent,
    };
    chain
        .hmc(&mut target, &step, &config, 0.2, &mut rng)
        .expect("first");
    reset_allocs();
    chain
        .hmc(&mut target, &step, &config, 0.2, &mut rng)
        .expect("second");
    assert_eq!(allocs(), 0, "HMC allocated");
}

#[test]
fn a_later_ghmc_transition_allocates_nothing() {
    exclusive(ghmc_later);
}

fn ghmc_later() {
    let mut target = Scaled {
        variance: vec![1.0],
    };
    let mut rng = StdRng::seed_from_u64(0xE4AC_7517 + 1);
    let mut chain = Chain::from_target(&mut target, &[0.1], 1.0, &mut rng).expect("start");
    let (metric, tangent) = setup(1);
    let config = GhmcConfig::new(0.2, 6, 0.5).expect("config");
    let step = Setup {
        metric: &metric,
        constraint: None,
        tangent: &tangent,
    };
    chain
        .ghmc(&mut target, &step, &config, 0.2, &mut rng)
        .expect("first");
    reset_allocs();
    chain
        .ghmc(&mut target, &step, &config, 0.2, &mut rng)
        .expect("second");
    assert_eq!(allocs(), 0, "GHMC allocated");
}

#[test]
fn a_later_nuts_transition_allocates_nothing() {
    exclusive(nuts_later);
}

fn nuts_later() {
    let mut target = Scaled {
        variance: vec![1.0],
    };
    let mut rng = StdRng::seed_from_u64(0xE4AC_7517 + 2);
    let mut chain = Chain::from_target(&mut target, &[0.2], 1.0, &mut rng).expect("start");
    let (metric, tangent) = setup(1);
    let config = NutsConfig::new(0.2, 6).expect("config");
    let step = Setup {
        metric: &metric,
        constraint: None,
        tangent: &tangent,
    };
    chain
        .nuts(&mut target, &step, &config, 1.0, &mut rng)
        .expect("first");
    reset_allocs();
    chain
        .nuts(&mut target, &step, &config, 1.0, &mut rng)
        .expect("second");
    assert_eq!(allocs(), 0, "NUTS allocated {}", allocs());
}

#[test]
fn a_later_baoab_step_allocates_nothing() {
    exclusive(baoab_later);
}

fn baoab_later() {
    let mut target = Scaled {
        variance: vec![1.0, 4.0],
    };
    let metric = Metric::diagonal(&[1.0, 4.0]).expect("metric");
    let constraint = Constraint::axis(2, 0, 0.0).expect("axis");
    let tangent = constraint.bind(&metric).expect("tangent");
    let config = LangevinConfig::new(0.05, 1.0, 2.0).expect("config");
    let mut position = [0.0, 0.2];
    let mut velocity = [0.0, 0.0];
    let mut gradient = [0.0; 2];
    let mut scratch = [0.0; 2];
    let mut image = [0.0; 2];
    let mut hook = ();
    let mut rng = StdRng::seed_from_u64(0xE4AC_7517 + 3);
    target.evaluate(&position, &mut gradient).expect("prime");
    let mut geometry = LangevinGeometry {
        metric: &metric,
        constraint: Some(&constraint),
        tangent: &tangent,
        scratch: &mut scratch,
        image: &mut image,
    };
    let mut spare = [0.0; 2];
    let mut context = StepContext {
        hook: &mut hook,
        rng: &mut rng,
        target: &mut target,
        gradient: &mut gradient,
        image: &mut spare,
    };
    baoab_on_metric(
        &mut position,
        &mut velocity,
        &mut geometry,
        &config,
        &mut context,
    )
    .expect("first");
    reset_allocs();
    baoab_on_metric(
        &mut position,
        &mut velocity,
        &mut geometry,
        &config,
        &mut context,
    )
    .expect("second");
    assert_eq!(allocs(), 0, "BAOAB allocated");
}

#[test]
fn a_later_owned_metric_step_allocates_nothing() {
    exclusive(owned_metric_later);
}

fn owned_metric_later() {
    let mut target = Scaled {
        variance: vec![1.0, 4.0],
    };
    let metric = Metric::diagonal(&[1.0, 2.0]).expect("metric");
    let constraint = Constraint::axis(2, 0, 0.0).expect("axis");
    let mut run = MetricRun::new(metric, Some(constraint)).expect("run");
    let config = LangevinConfig::new(0.05, 1.0, 2.0).expect("config");
    let mut position = [0.0, 0.2];
    let mut velocity = [0.0, 0.0];
    let mut gradient = [0.0; 2];
    target.evaluate(&position, &mut gradient).expect("prime");
    let mut hook = ();
    let mut rng = StdRng::seed_from_u64(0xE4AC_7517 + 9);
    let mut spare = [0.0; 2];
    let mut context = StepContext {
        hook: &mut hook,
        rng: &mut rng,
        target: &mut target,
        gradient: &mut gradient,
        image: &mut spare,
    };
    run.step(&mut position, &mut velocity, &config, &mut context)
        .expect("first");
    reset_allocs();
    run.step(&mut position, &mut velocity, &config, &mut context)
        .expect("second");
    assert_eq!(allocs(), 0, "owned BAOAB allocated");
}

#[test]
fn a_later_coupled_metric_step_allocates_nothing() {
    exclusive(coupled_metric_later);
}

fn coupled_metric_later() {
    let mut target = Scaled {
        variance: vec![1.0, 4.0, 1.0],
    };
    let metric = Metric::diagonal(&[1.0, 2.0, 1.0]).expect("metric");
    let s = 0.5_f64.sqrt();
    let constraint = Constraint::new(3, &[s, s, 0.0, -s, s, 0.0], &[0.0, 0.0]).expect("frame");
    let mut run = MetricRun::new(metric, Some(constraint)).expect("run");
    let config = LangevinConfig::new(0.05, 1.0, 1.0).expect("config");
    let mut position = [0.2, -0.1, 0.4];
    let mut velocity = [0.1, 0.0, -0.2];
    let mut gradient = [0.2, -0.1, 0.4];
    let mut hook = ();
    let mut rng = StdRng::seed_from_u64(0xE4AC_7517 + 11);
    let mut spare = [0.0; 3];
    let mut context = StepContext {
        hook: &mut hook,
        rng: &mut rng,
        target: &mut target,
        gradient: &mut gradient,
        image: &mut spare,
    };
    run.step(&mut position, &mut velocity, &config, &mut context)
        .expect("first");
    reset_allocs();
    run.step(&mut position, &mut velocity, &config, &mut context)
        .expect("second");
    assert_eq!(allocs(), 0, "coupled BAOAB allocated");
}

#[test]
fn a_later_frozen_step_allocates_nothing() {
    exclusive(frozen_later);
}

fn frozen_later() {
    let target = Scaled {
        variance: vec![1.0, 4.0],
    };
    let mut rng = StdRng::seed_from_u64(0xE4AC_7517 + 4);
    let mut starter = Scaled {
        variance: vec![1.0, 4.0],
    };
    let chain = Chain::from_target(&mut starter, &[0.0, 0.0], 1.0, &mut rng).expect("start");
    let kernel = Kernel::Hmc(HmcConfig::new(0.25, 6).expect("config"));
    let plan = SamplePlan::new(kernel)
        .with_warmup_gradients(12)
        .with_draws(1)
        .with_threads(1);
    let mut slots = [Slot::new(target, chain, rng)];
    let adapting = Adapting::new(&mut slots, &plan).expect("adapt");
    let mut frozen: Frozen = adapting.freeze().expect("freeze");
    frozen.step(&mut slots).expect("first frozen step");
    reset_allocs();
    frozen.step(&mut slots).expect("second frozen step");
    let second = allocs();
    reset_allocs();
    frozen.step(&mut slots).expect("third frozen step");
    assert_eq!(second, 0, "second frozen step allocated {second}");
    assert_eq!(allocs(), 0, "third frozen step allocated");
}

#[test]
fn a_free_diagonal_step_allocates_nothing() {
    exclusive(diagonal_free);
}

fn diagonal_free() {
    let mut target = Scaled {
        variance: vec![1.0, 4.0],
    };
    let config = LangevinConfig::new(0.1, 1.0, 1.0).expect("config");
    let mut position = [0.2, -0.1];
    let mut velocity = [0.0, 0.1];
    let mut gradient = [0.0; 2];
    let mut image = [0.0; 2];
    let mut rng = StdRng::seed_from_u64(9);
    let mut hook = ();
    let mut context = StepContext {
        hook: &mut hook,
        rng: &mut rng,
        target: &mut target,
        gradient: &mut gradient,
        image: &mut image,
    };
    baoab_diagonal(
        &mut position,
        &mut velocity,
        &[1.0, 2.0],
        &config,
        None,
        &mut context,
    )
    .expect("first");
    reset_allocs();
    baoab_diagonal(
        &mut position,
        &mut velocity,
        &[1.0, 2.0],
        &config,
        None,
        &mut context,
    )
    .expect("second");
    assert_eq!(allocs(), 0, "a free diagonal step allocated");
}
