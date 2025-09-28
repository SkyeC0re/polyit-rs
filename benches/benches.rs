use arrayvec::ArrayVec;
use criterion::{criterion_main, measurement::WallTime, BenchmarkGroup, Criterion};

use std::{
    hint::black_box,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

use poly_it::Polynomial;

fn bench_polyfit(c: &mut BenchmarkGroup<WallTime>) {
    let mut arr = Vec::with_capacity(1000);
    black_box({
        for i in 0..100000 {
            arr.push((i as f64, i as f64, 1.0));
        }
    });

    c.bench_function("polyfit", |b| {
        b.iter(|| {
            Polynomial::<f64, ArrayVec<f64, 3>>::least_squares_fit_weighted(2, arr.iter().copied())
        });
    });
}

fn bench_lagrange(c: &mut BenchmarkGroup<WallTime>) {
    let mut arr = Vec::with_capacity(1000);
    black_box({
        for i in 0..21 {
            arr.push((i as f64, i as f64));
        }
    });

    c.bench_function("lagrange", |b| {
        b.iter(|| {
            for i in 0..100 {
                Polynomial::<f64, ArrayVec<f64, 21>>::lagrange(arr.iter().copied());
            }
        });
    });
}

pub fn bench() {
    let mut criterion = Criterion::default();
    let mut group = criterion.benchmark_group("benches");

    group.sampling_mode(criterion::SamplingMode::Linear);

    bench_polyfit(&mut group);
    bench_lagrange(&mut group);

    group.finish();
}

criterion_main!(bench);
