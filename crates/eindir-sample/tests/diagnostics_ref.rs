//! Rank diagnostics against ArviZ 0.21 on the chains in `fixtures/diagnostics.txt`.
//!
//! The table is produced by `scripts/reference_values.py`.

use eindir_sample::diagnostics::{
    bulk_ess, bulk_rhat, folded_rank_rhat, rank_rhat, split_rhat, tail_ess,
};

struct Case {
    name: String,
    chains: Vec<Vec<f64>>,
    ess_bulk: f64,
    ess_tail: f64,
    rhat: f64,
    rhat_z: f64,
    rhat_folded: f64,
}

fn load() -> Vec<Case> {
    let mut cases = Vec::new();
    let mut current: Option<Case> = None;
    for line in include_str!("fixtures/diagnostics.txt").lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.first() == Some(&"CASE") {
            if let Some(done) = current.take() {
                cases.push(done);
            }
            current = Some(Case {
                name: fields[1].to_string(),
                chains: Vec::new(),
                ess_bulk: fields[4].parse().unwrap(),
                ess_tail: fields[5].parse().unwrap(),
                rhat: fields[6].parse().unwrap(),
                rhat_z: fields[7].parse().unwrap(),
                rhat_folded: fields[8].parse().unwrap(),
            });
        } else if let Some(case) = current.as_mut() {
            case.chains
                .push(fields.iter().map(|token| token.parse().unwrap()).collect());
        }
    }
    if let Some(done) = current {
        cases.push(done);
    }
    cases
}

fn relative(got: f64, reference: f64) -> f64 {
    (got - reference).abs() / reference.abs().max(1.0)
}

#[test]
fn ess_and_rhat_match_arviz() {
    let mut worst_ess = 0.0_f64;
    let mut worst_rhat = 0.0_f64;
    for case in load() {
        let chains: Vec<&[f64]> = case.chains.iter().map(Vec::as_slice).collect();
        let ess = bulk_ess(&chains).unwrap();
        let tail = tail_ess(&chains).unwrap();
        let ess_gap = relative(ess, case.ess_bulk).max(relative(tail, case.ess_tail));
        worst_ess = worst_ess.max(ess_gap);
        assert!(
            ess_gap < 1.0e-6,
            "{} ess {ess} tail {tail} versus {} {} (gap {ess_gap:e})",
            case.name,
            case.ess_bulk,
            case.ess_tail
        );
        if case.chains.len() < 2 {
            assert!(bulk_rhat(&chains).is_err());
            continue;
        }
        let rank = rank_rhat(&chains).unwrap();
        let bulk = bulk_rhat(&chains).unwrap();
        let folded = folded_rank_rhat(&chains).unwrap();
        let rhat_gap = relative(rank, case.rhat)
            .max(relative(bulk, case.rhat_z))
            .max(relative(folded, case.rhat_folded));
        worst_rhat = worst_rhat.max(rhat_gap);
        assert!(
            rhat_gap < 1.0e-8,
            "{} rank {rank} bulk {bulk} folded {folded} versus {} {} {} (gap {rhat_gap:e})",
            case.name,
            case.rhat,
            case.rhat_z,
            case.rhat_folded
        );
        let even = case
            .chains
            .iter()
            .all(|chain| chain.len().is_multiple_of(2));
        if even {
            let owned: Vec<Vec<f64>> = case.chains.clone();
            let split = split_rhat(&owned).unwrap();
            let split_gap = relative(split, case.rhat_z);
            worst_rhat = worst_rhat.max(split_gap);
            assert!(
                split_gap < 1.0e-8,
                "{} split {split} versus z-scale {} (gap {split_gap:e})",
                case.name,
                case.rhat_z
            );
        }
    }
    assert!(worst_ess < 1.0e-6 && worst_rhat < 1.0e-8);
}
