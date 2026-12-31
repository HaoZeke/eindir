//! Stan's three-phase warmup, counted in transitions.
//!
//! A fast interval, doubling slow windows, then a fast interval. The step
//! adapts on every transition. The metric is estimated only inside the slow
//! windows and written when a window closes. The windows double so that each
//! estimate rests on as many draws as every previous window together.
//!
//! Stan's schedule for 1000 warmup transitions is 75, 25 and 50
//! (the reference manual, "Warmup"). Shorter budgets use those fractions:
//! 15 percent initial, 10 percent terminal, and the rest as one window.
//! An evaluation budget is enforced by the driver, which stops this schedule
//! early when the gradient count is spent.

/// Where a chain is in warmup.
#[derive(Clone, Debug)]
pub struct WarmupSchedule {
    hops: usize,
    init_buffer: usize,
    term_buffer: usize,
    base_window: usize,
    counter: usize,
    window_size: usize,
    next_window: usize,
}

impl WarmupSchedule {
    /// A schedule of `hops` warmup transitions, in Stan's proportions.
    ///
    /// Anneal at `2f283667` uses the same 75, 50 and 25 once `hops` is at
    /// least 150. Below that, anneal forces each phase to at least one
    /// transition, so the three phases can sum past `hops`. This schedule
    /// keeps every phase inside `hops`: 15 percent initial, 10 percent
    /// terminal, and the rest as one window. A budget of zero is empty.
    #[must_use]
    pub fn new(hops: usize) -> Self {
        let (init_buffer, term_buffer, base_window) = if hops >= 75 + 50 + 25 {
            (75, 50, 25)
        } else if hops == 0 {
            (0, 0, 0)
        } else {
            let init = ((0.15 * hops as f64) as usize).min(hops);
            let term = ((0.10 * hops as f64) as usize).min(hops - init);
            let window = hops - init - term;
            (init, term, window)
        };
        let window_size = base_window;
        Self {
            hops,
            init_buffer,
            term_buffer,
            base_window,
            counter: 0,
            window_size,
            next_window: init_buffer + window_size.saturating_sub(1),
        }
    }

    /// A schedule that has already finished.
    #[must_use]
    pub fn none() -> Self {
        Self::new(0)
    }

    /// Warmup transitions.
    #[must_use]
    pub fn hops(&self) -> usize {
        self.hops
    }

    /// Fast transitions before the first metric window.
    #[must_use]
    pub fn init_buffer(&self) -> usize {
        self.init_buffer
    }

    /// Fast transitions after the last metric window.
    #[must_use]
    pub fn term_buffer(&self) -> usize {
        self.term_buffer
    }

    /// Width of the first slow window.
    #[must_use]
    pub fn base_window(&self) -> usize {
        self.base_window
    }

    /// Whether the chain is still in warmup.
    #[must_use]
    pub fn warming(&self) -> bool {
        self.counter < self.hops
    }

    /// Whether the current transition falls inside a metric window.
    #[must_use]
    pub fn in_window(&self) -> bool {
        self.hops > 0
            && self.counter >= self.init_buffer
            && self.counter < self.hops.saturating_sub(self.term_buffer)
            && self.counter < self.hops
    }

    /// Advance one transition. The return is true when a metric window just closed.
    pub fn advance(&mut self) -> bool {
        let closed = self.warming() && self.in_window() && self.counter == self.next_window;
        if closed {
            self.compute_next_window();
        }
        self.counter += 1;
        closed
    }

    /// Whether the transition that just finished was the last warmup transition.
    #[must_use]
    pub fn just_finished(&self) -> bool {
        self.counter == self.hops && self.hops > 0
    }

    /// Transitions taken.
    #[must_use]
    pub fn count(&self) -> usize {
        self.counter
    }

    fn compute_next_window(&mut self) {
        let last = self.hops.saturating_sub(self.term_buffer).saturating_sub(1);
        if self.next_window == last {
            return;
        }
        self.window_size = self.window_size.saturating_mul(2).max(1);
        self.next_window = self.counter + self.window_size;
        if self.next_window == last {
            return;
        }
        if self.next_window + 2 * self.window_size >= self.hops.saturating_sub(self.term_buffer) {
            self.next_window = last;
        }
    }
}

/// How a gradient budget is split into metric windows.
///
/// Both shapes are one schedule. The driver spends `warmup` as gradient
/// evaluations and writes the metric when a slow window closes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WindowShape {
    /// Stan's buffers: 75, then 25 doubling, then 50, when the budget allows.
    ///
    /// The reference manual, "Warmup". Hoffman and Gelman, JMLR 15 (2014)
    /// 1593-1623, use the same doubling. A shorter budget uses 15 percent,
    /// one window, and 10 percent.
    Stan,
    /// Two metric windows, then a step-only tail.
    ///
    /// `first` and `second` are positive fractions of the budget and sum to
    /// less than 1. The tail is the remainder.
    Shares {
        /// Fraction of the budget in the first metric window.
        first: f64,
        /// Fraction of the budget in the second metric window.
        second: f64,
    },
}

/// Gradient counts that bound the slow windows.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowMarkers {
    /// Gradients before the first metric window.
    pub init: u64,
    /// Gradients at which metric estimation stops.
    pub slow_end: u64,
    /// Gradient counts at which a metric window closes.
    pub closes: Vec<u64>,
}

impl WindowShape {
    /// Reject shares that are not positive or that fill the whole budget.
    #[must_use]
    pub fn check(self) -> bool {
        match self {
            Self::Stan => true,
            Self::Shares { first, second } => {
                first.is_finite()
                    && second.is_finite()
                    && first > 0.0
                    && second > 0.0
                    && first + second < 1.0
            }
        }
    }

    /// Window boundaries for a gradient budget.
    #[must_use]
    pub fn markers(self, budget: u64) -> WindowMarkers {
        match self {
            Self::Stan => stan_markers(budget),
            Self::Shares { first, second } => {
                let budget = budget.max(1);
                let end_first = ((budget as f64) * first).round() as u64;
                let end_second = ((budget as f64) * (first + second)).round() as u64;
                let end_first = end_first.clamp(1, budget);
                let end_second = end_second.clamp(end_first, budget);
                WindowMarkers {
                    init: 0,
                    slow_end: end_second,
                    closes: vec![end_first, end_second],
                }
            }
        }
    }
}

fn stan_markers(budget: u64) -> WindowMarkers {
    let hops = usize::try_from(budget).unwrap_or(usize::MAX);
    let schedule = WarmupSchedule::new(hops);
    let init = u64::try_from(schedule.init_buffer()).unwrap_or(u64::MAX);
    let term = u64::try_from(schedule.term_buffer()).unwrap_or(0);
    let mut sim = WarmupSchedule::new(hops);
    let mut closes = Vec::new();
    while sim.warming() {
        if sim.advance() {
            closes.push(u64::try_from(sim.count()).unwrap_or(u64::MAX));
        }
    }
    WindowMarkers {
        init,
        slow_end: budget.saturating_sub(term),
        closes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_windows_stay_inside_a_stan_warmup() {
        let mut schedule = WarmupSchedule::new(1000);
        assert_eq!(
            (
                schedule.init_buffer(),
                schedule.base_window(),
                schedule.term_buffer()
            ),
            (75, 25, 50)
        );
        let mut closes = Vec::new();
        while schedule.warming() {
            if schedule.advance() {
                closes.push(schedule.count() - 1);
            }
        }
        assert!(!closes.is_empty());
        for close in closes {
            assert!((75..950).contains(&close), "window closed at {close}");
        }
    }

    #[test]
    fn a_short_warmup_does_not_overrun() {
        let schedule = WarmupSchedule::new(60);
        assert!(schedule.init_buffer() + schedule.base_window() + schedule.term_buffer() <= 60);
    }

    #[test]
    fn an_empty_schedule_is_finished() {
        let schedule = WarmupSchedule::none();
        assert!(!schedule.warming());
        assert_eq!(schedule.hops(), 0);
    }

    #[test]
    fn share_windows_close_at_the_two_fractions() {
        let markers = WindowShape::Shares {
            first: 0.15,
            second: 0.35,
        }
        .markers(30_000);
        assert_eq!(markers.closes, vec![4_500, 15_000]);
        assert_eq!(markers.slow_end, 15_000);
        assert!(
            !WindowShape::Shares {
                first: 0.6,
                second: 0.5
            }
            .check()
        );
    }
}
