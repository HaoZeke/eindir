use eindir_core::{Bounds, Error};
use ndarray::Array1;
use proptest::prelude::*;
use rand::SeedableRng;

#[test]
#[should_panic(expected = "low must not exceed high")]
fn reversed_bounds_are_rejected() {
    Bounds::new(
        Array1::from_vec(vec![1.0_f64]),
        Array1::from_vec(vec![-1.0]),
        0.0,
    );
}

#[test]
#[should_panic(expected = "slack must be non-negative")]
fn negative_slack_is_rejected() {
    Bounds::new(
        Array1::from_vec(vec![-1.0_f64]),
        Array1::from_vec(vec![1.0]),
        -1e-9,
    );
}

#[test]
fn mkpoint_keeps_a_coordinate_without_width_at_its_bound() {
    // The middle interval has one point. The other two are drawn exactly as in
    // a box that never had it.
    let fixed = Bounds::new(
        Array1::from_vec(vec![-1.0_f64, 2.5, 0.0]),
        Array1::from_vec(vec![1.0, 2.5, 4.0]),
        0.0,
    );
    let free = Bounds::new(
        Array1::from_vec(vec![-1.0_f64, 0.0]),
        Array1::from_vec(vec![1.0, 4.0]),
        0.0,
    );
    let mut rng_fixed = rand::rngs::StdRng::seed_from_u64(20);
    let mut rng_free = rand::rngs::StdRng::seed_from_u64(20);
    for _ in 0..100 {
        let p = fixed.mkpoint(&mut rng_fixed);
        let q = free.mkpoint(&mut rng_free);
        assert!(fixed.contains(p.view()));
        assert_eq!(p.to_vec(), [q[0], 2.5, q[1]]);
    }
}

#[test]
fn mkpoint_of_a_box_that_is_one_point_returns_that_point() {
    let corner = Array1::from_vec(vec![-0.0_f32, 3.0, f32::MAX]);
    let b = Bounds::new(corner.clone(), corner.clone(), 0.0);
    let mut rng = rand::rngs::StdRng::seed_from_u64(1);
    let p = b.mkpoint(&mut rng);
    let bits = |a: &Array1<f32>| a.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&p), bits(&corner));
}

#[test]
#[should_panic(expected = "NonFinite")]
fn mkpoint_refuses_an_infinite_interval() {
    let b = Bounds::new(
        Array1::from_vec(vec![0.0_f64]),
        Array1::from_vec(vec![f64::INFINITY]),
        0.0,
    );
    let _ = b.mkpoint(&mut rand::rngs::StdRng::seed_from_u64(1));
}

#[test]
fn try_mkpoint_names_the_coordinate_that_it_cannot_sample() {
    let message = |low: f64, high: f64| {
        let b = Bounds {
            low: Array1::from_vec(vec![0.0, low]),
            high: Array1::from_vec(vec![1.0, high]),
            slack: 0.0,
            dims: 2,
        };
        match b.try_mkpoint(&mut rand::rngs::StdRng::seed_from_u64(1)) {
            Err(Error::OutOfBounds(message)) => message,
            other => panic!("low[1] = {low} and high[1] = {high} gave {other:?}"),
        }
    };
    for (low, high) in [
        (0.0, f64::INFINITY),
        (f64::NEG_INFINITY, 0.0),
        (f64::INFINITY, f64::INFINITY),
        (0.0, f64::NAN),
        (-f64::MAX, f64::MAX),
        (1.0, 0.0),
    ] {
        assert!(message(low, high).starts_with("low[1] and high[1]"));
    }
}

#[test]
fn try_mkpoint_draws_the_points_of_mkpoint() {
    let b = Bounds::new(
        Array1::from_vec(vec![-1.0_f64, 2.5, 0.0]),
        Array1::from_vec(vec![1.0, 2.5, 4.0]),
        0.0,
    );
    let mut rng = rand::rngs::StdRng::seed_from_u64(20);
    let mut rng_try = rng.clone();
    for _ in 0..100 {
        assert_eq!(b.try_mkpoint(&mut rng_try).ok(), Some(b.mkpoint(&mut rng)));
    }
}

#[test]
fn contains_rejects_wrong_dimensions_without_panicking() {
    let b = Bounds::new(
        Array1::from_vec(vec![-1.0_f64, -1.0]),
        Array1::from_vec(vec![1.0, 1.0]),
        0.0,
    );
    assert!(!b.contains(Array1::from_vec(vec![0.0]).view()));
    assert!(!b.contains(Array1::from_vec(vec![0.0, 0.0, 0.0]).view()));
}

proptest! {
    #[test]
    fn mkpoint_always_in_bounds(seed in any::<u64>()) {
        let b = Bounds::new(
            Array1::from_vec(vec![-1.0_f64, -1.0]),
            Array1::from_vec(vec![1.0,       1.0]),
            1e-9,
        );
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        for _ in 0..100 {
            let p = b.mkpoint(&mut rng);
            prop_assert!(b.contains(p.view()));
        }
    }

    #[test]
    fn clip_always_in_bounds(
        x in proptest::collection::vec(-10.0_f64..10.0, 2..=2)
    ) {
        let b = Bounds::new(
            Array1::from_vec(vec![-1.0, -1.0]),
            Array1::from_vec(vec![ 1.0,  1.0]),
            0.0,
        );
        let arr = Array1::from_vec(x);
        prop_assert!(b.contains(b.clip(arr.view()).view()));
    }
}

#[test]
#[should_panic(expected = "point has the wrong dimension")]
fn clip_rejects_wrong_dimensions() {
    let bounds = Bounds::new(
        Array1::from_vec(vec![0.0, 0.0]),
        Array1::from_vec(vec![1.0, 1.0]),
        0.0,
    );
    let _ = bounds.clip(Array1::from_vec(vec![0.5]).view());
}

mod try_new {
    use eindir_core::{Bounds, BoundsError};
    use ndarray::Array1;
    use rand::SeedableRng;

    fn attempt(low: &[f64], high: &[f64], slack: f64) -> Result<Bounds<f64>, BoundsError> {
        Bounds::try_new(
            Array1::from_vec(low.to_vec()),
            Array1::from_vec(high.to_vec()),
            slack,
        )
    }

    #[test]
    fn a_valid_box_is_built() {
        let b = attempt(&[-1.0, 0.0], &[1.0, 0.0], 1e-9).expect("valid");
        assert_eq!(b.dims, 2);
        assert_eq!(b.slack, 1e-9);
    }

    #[test]
    fn sides_of_different_lengths_are_named() {
        assert_eq!(
            attempt(&[0.0, 0.0], &[1.0], 0.0).unwrap_err(),
            BoundsError::ShapeMismatch { low: 2, high: 1 }
        );
    }

    #[test]
    fn the_first_inverted_coordinate_is_named() {
        assert_eq!(
            attempt(&[0.0, 2.0, 5.0], &[1.0, 1.0, 4.0], 0.0).unwrap_err(),
            BoundsError::Inverted { index: 1 }
        );
    }

    #[test]
    fn a_slack_that_is_negative_or_not_a_number_is_refused() {
        for slack in [-1e-9, f64::NAN, f64::NEG_INFINITY] {
            assert_eq!(
                attempt(&[0.0], &[1.0], slack).unwrap_err(),
                BoundsError::NegativeSlack
            );
        }
    }

    #[test]
    fn a_nan_coordinate_is_reported_before_an_inverted_pair() {
        assert_eq!(
            attempt(&[f64::NAN, 2.0], &[1.0, 1.0], 0.0).unwrap_err(),
            BoundsError::NotANumber { index: 0 }
        );
        // The inverted pair is first. The NaN pass still runs before it.
        assert_eq!(
            attempt(&[1.0, f64::NAN], &[0.0, 1.0], 0.0).unwrap_err(),
            BoundsError::NotANumber { index: 1 }
        );
        assert_eq!(
            attempt(&[f64::NAN], &[0.0], f64::NAN).unwrap_err(),
            BoundsError::NegativeSlack
        );
    }

    #[test]
    fn a_coordinate_that_is_not_a_number_is_refused() {
        assert_eq!(
            attempt(&[0.0, f64::NAN], &[1.0, 1.0], 0.0).unwrap_err(),
            BoundsError::NotANumber { index: 1 }
        );
        assert_eq!(
            attempt(&[0.0], &[f64::NAN], 0.0).unwrap_err(),
            BoundsError::NotANumber { index: 0 }
        );
    }

    #[test]
    fn new_panics_with_the_message_try_new_returns() {
        let cases: [(&[f64], &[f64], f64); 4] = [
            (&[0.0, 0.0], &[1.0], 0.0),
            (&[1.0], &[0.0], 0.0),
            (&[0.0], &[1.0], -1.0),
            (&[f64::NAN], &[1.0], 0.0),
        ];
        for (low, high, slack) in cases {
            let message = attempt(low, high, slack).unwrap_err().to_string();
            let caught = std::panic::catch_unwind(|| {
                Bounds::new(
                    Array1::from_vec(low.to_vec()),
                    Array1::from_vec(high.to_vec()),
                    slack,
                )
            })
            .expect_err("new panics");
            let text = caught
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| caught.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                .expect("a message");
            assert_eq!(text, message);
        }
    }

    #[test]
    fn infinite_slack_follows_the_sign_and_not_a_nan_check() {
        let wide = attempt(&[0.0], &[1.0], f64::INFINITY).expect("+inf slack");
        assert_eq!(wide.slack, f64::INFINITY);
        assert!(wide.contains(Array1::from_vec(vec![1e300]).view()));
        assert!(wide.contains(Array1::from_vec(vec![f64::INFINITY]).view()));
        assert!(wide.contains(Array1::from_vec(vec![f64::NEG_INFINITY]).view()));
        assert!(!wide.contains(Array1::from_vec(vec![f64::NAN]).view()));
        // clip ignores slack and still projects onto [low, high].
        assert_eq!(wide.clip(Array1::from_vec(vec![5.0]).view())[0], 1.0);
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let sample = wide.mkpoint(&mut rng);
        assert!((0.0..=1.0).contains(&sample[0]));

        assert_eq!(
            attempt(&[0.0], &[1.0], f64::NEG_INFINITY).unwrap_err(),
            BoundsError::NegativeSlack
        );

        // +∞ - +∞ is NaN, so this face matches no point.
        let face = attempt(&[f64::INFINITY], &[f64::INFINITY], f64::INFINITY).expect("face");
        assert!(!face.contains(Array1::from_vec(vec![f64::INFINITY]).view()));
        assert!(!face.contains(Array1::from_vec(vec![0.0]).view()));
    }

    #[test]
    fn infinite_coordinates_follow_ieee_ordering() {
        let accepted = [
            (f64::NEG_INFINITY, f64::INFINITY),
            (f64::NEG_INFINITY, 0.0),
            (0.0, f64::INFINITY),
            (f64::INFINITY, f64::INFINITY),
            (f64::NEG_INFINITY, f64::NEG_INFINITY),
        ];
        for (lo, hi) in accepted {
            let b = attempt(&[lo], &[hi], 0.0)
                .unwrap_or_else(|err| panic!("{lo}..{hi} is a box, got {err}"));
            assert_eq!(b.low[0], lo);
            assert_eq!(b.high[0], hi);
        }

        let inverted = [
            (f64::INFINITY, 0.0),
            (0.0, f64::NEG_INFINITY),
            (f64::INFINITY, f64::NEG_INFINITY),
        ];
        for (lo, hi) in inverted {
            assert_eq!(
                attempt(&[lo], &[hi], 0.0).unwrap_err(),
                BoundsError::Inverted { index: 0 },
                "{lo}..{hi}"
            );
        }

        let whole = attempt(&[f64::NEG_INFINITY], &[f64::INFINITY], 0.0).expect("line");
        assert!(whole.contains(Array1::from_vec(vec![3.5]).view()));
        assert!(whole.contains(Array1::from_vec(vec![f64::INFINITY]).view()));
        assert!(!whole.contains(Array1::from_vec(vec![f64::NAN]).view()));
        assert_eq!(whole.clip(Array1::from_vec(vec![3.5]).view())[0], 3.5);
        assert_eq!(
            attempt(&[0.0], &[f64::INFINITY], 0.0)
                .expect("unbounded above")
                .clip(Array1::from_vec(vec![-1.0]).view())[0],
            0.0
        );
    }

    #[test]
    fn mkpoint_panics_when_an_endpoint_is_not_finite() {
        let b = attempt(&[0.0], &[f64::INFINITY], 0.0).expect("unbounded above");
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut rng = rand::rngs::StdRng::seed_from_u64(1);
            b.mkpoint(&mut rng)
        }))
        .expect_err("non-finite endpoint");
        let text = caught
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| caught.downcast_ref::<&str>().map(|s| (*s).to_owned()))
            .expect("a message");
        assert!(
            text.contains("low[0] and high[0] give no interval to sample"),
            "{text}"
        );
    }

    #[test]
    fn single_precision_boxes_use_the_same_checks() {
        let low = Array1::from_vec(vec![1.0_f32]);
        let high = Array1::from_vec(vec![0.0_f32]);
        assert_eq!(
            Bounds::try_new(low, high, 0.0).unwrap_err(),
            BoundsError::Inverted { index: 0 }
        );
    }
}
