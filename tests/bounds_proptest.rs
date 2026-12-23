use eindir_core::Bounds;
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
