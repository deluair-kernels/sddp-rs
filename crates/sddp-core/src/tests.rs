use super::*;

fn system(n: usize, horizon: usize) -> System {
    let b = Basin {
        capacity: 10.,
        release: 10.,
        planes: vec![[1., 0., 0.]],
        downstream: None,
        delay: 0,
        lower: None,
        charge: 0.,
        efficiency: 1.,
        retention: 1.,
    };
    let outcome = Outcome {
        probability: 1.,
        regime: 0,
        offset: vec![0.; n],
        ar: vec![],
    };
    System {
        basins: vec![b; n],
        stages: vec![
            Stage {
                demand: 5.,
                shortage: 10.,
                thermal: vec![]
            };
            horizon
        ],
        seasons: vec![vec![vec![outcome]]],
        lags: 0,
        initial: vec![0.; n],
        regime: 0,
        alpha: 0.5,
        risk: 0.,
    }
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-8, "{a} != {b}")
}
#[test]
fn head_and_dual_support() {
    let mut m = system(1, 1);
    m.basins[0].planes.push([0.25, 0.25, 0.]);
    m.initial[0] = 4.;
    let p = m.train(1, 1, 1).unwrap();
    let c = &p.cuts[0][0][0];
    close(c.value(&[4.]), 30.);
    close(c.slope[0], -5.);
    for v in 0..=10 {
        let x = [v as f64];
        let value = m.solve(0, &x, &m.row(0, 0)[0], &[]).unwrap().value;
        assert!(c.value(&x) <= value + 1e-8);
    }
}
#[test]
fn spill_arrives_after_two_stages() {
    let mut m = system(2, 3);
    m.basins[0].capacity = 0.;
    m.basins[0].release = 0.;
    m.basins[0].downstream = Some(1);
    m.basins[0].delay = 2;
    m.initial.extend([1., 2.]);
    m.seasons[0][0][0].offset[0] = 3.;
    let p = m.train(3, 2, 11).unwrap();
    let path = m.simulate(&p, 13).unwrap();
    close(path[0].spill[0], 3.);
    assert_eq!(&path[0].next[2..], &[2., 3.]);
    close(path.iter().map(|d| d.cost).sum(), 90.);
    close(*p.bounds.last().unwrap(), 90.);
}
#[test]
fn instant_cascade_and_pumping() {
    let mut m = system(2, 2);
    m.basins[0].downstream = Some(1);
    m.basins[0].lower = Some(1);
    m.basins[0].charge = 4.;
    m.basins[0].efficiency = 0.5;
    m.basins[1].release = 0.;
    m.initial[1] = 2.;
    m.stages[0] = Stage {
        demand: 0.,
        shortage: 10.,
        thermal: vec![[4., 1.]],
    };
    let p = m.train(4, 2, 3).unwrap();
    let d = m.simulate(&p, 3).unwrap();
    close(d[0].charge[0], 4.);
    close(d[0].next[1], 0.);
    close(d[1].generation[0], 2.);
    close(*p.bounds.last().unwrap(), 34.);
    m.basins[1].release = 10.;
    m.initial = vec![2., 0.];
    let d = m.solve(1, &m.initial, &m.row(1, 0)[0], &[]).unwrap();
    close(d.cost, 10.);
}
#[test]
fn seasonal_store_losses() {
    let mut m = system(1, 2);
    m.stages[0] = Stage {
        demand: 0.,
        shortage: 10.,
        thermal: vec![[4., 1.]],
    };
    m.basins[0].charge = 4.;
    m.basins[0].efficiency = 0.5;
    m.basins[0].retention = 0.75;
    m.basins[0].planes[0][0] = 0.5;
    let p = m.train(4, 2, 1).unwrap();
    close(*p.bounds.last().unwrap(), 46.5);
}
#[test]
fn lag_order_spatial_effects_and_regime_switch() {
    let mut m = system(2, 2);
    m.lags = 2;
    m.initial.extend([1., 2., 3., 4.]);
    let mut first = m.row(0, 0)[0].clone();
    first.regime = 1;
    first.ar = vec![0., 0.5, 0., 0.25, 1., 0., 0., 0.];
    let mut second = first.clone();
    second.ar.fill(0.);
    second.offset[1] = 1.;
    m.seasons = vec![
        vec![vec![first.clone()], vec![first]],
        vec![vec![second.clone()], vec![second.clone()]],
    ];
    m.seasons[1][0][0].offset[1] = 0.;
    let p = m.train(3, 2, 0).unwrap();
    let path = m.simulate(&p, 11).unwrap();
    assert_eq!(&path[0].next[2..], &[2., 1., 1., 2.]);
    close(*p.bounds.last().unwrap(), 60.);
    close(p.cuts[0][0].last().unwrap().slope[5], -2.5);
}
#[test]
fn nested_tail_is_conditional() {
    let mut m = system(1, 2);
    m.risk = 1.;
    let mut dry = m.row(0, 0)[0].clone();
    dry.probability = 0.25;
    let mut wet = dry.clone();
    wet.probability = 0.75;
    wet.offset[0] = 5.;
    m.seasons[0][0] = vec![dry, wet];
    // At each stage the upper half contains equal masses of both outcomes.
    let p = m.train(5, 8, 13).unwrap();
    close(*p.bounds.last().unwrap(), 50.);
    let again = m.train(5, 8, 13).unwrap();
    assert_eq!(p.bounds, again.bounds);
}
#[test]
fn rejects_cycles_invalid_mass_and_negative_inflow() {
    let mut m = system(1, 1);
    m.basins[0].downstream = Some(0);
    assert!(m.validate().is_err());
    m.basins[0].downstream = None;
    m.seasons[0][0][0].probability = 0.9;
    assert!(m.validate().is_err());
    m.seasons[0][0][0].probability = 1.;
    m.seasons[0][0][0].offset[0] = -1.;
    assert!(m.train(1, 1, 1).is_err());
}
#[test]
fn packed_tail_and_odd_batch_match_scalar() {
    let cuts: Vec<_> = (0..19)
        .map(|i| Cut {
            intercept: i as f64,
            slope: vec![-1., 2.],
        })
        .collect();
    let states: Vec<_> = (0..258).map(|i| (i % 17) as f64).collect();
    let env = Envelope::new(2, &cuts).unwrap();
    let mut out = vec![0.; 129];
    env.evaluate_parallel(&states, &mut out).unwrap();
    for (x, y) in states.as_chunks::<2>().0.iter().zip(out) {
        close(y, cuts.iter().map(|c| c.value(x)).fold(0., f64::max))
    }
}

#[test]
fn long_horizon_replay_and_unreachable_regime() {
    let mut m = system(2, 104);
    m.basins[0].delay = 1;
    m.basins[0].downstream = Some(1);
    m.initial.push(0.);
    m.seasons[0][0][0].offset[0] = 1.;
    let mut unreachable = m.row(0, 0)[0].clone();
    unreachable.offset[0] = -1.;
    m.seasons[0].push(vec![unreachable]);
    let p = m.train(2, 2, 15).unwrap();
    let path = m.simulate(&p, 34).unwrap();
    let mut x = &m.initial;
    for (t, d) in path.iter().enumerate() {
        let replay = m.dispatch(&p, t, 0, 0, x).unwrap();
        assert_eq!(replay.next, d.next);
        close(replay.cost, d.cost);
        x = &d.next;
    }
    // Every new unit generates twice, except the last delayed release.
    close(path.iter().map(|d| d.cost).sum(), (5. * 104. - 207.) * 10.);
    assert!(m.dispatch(&p, 0, 0, 1, &m.initial).is_err());
}
