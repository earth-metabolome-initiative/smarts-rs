//! Criterion benchmark of `PreparedTarget::new` on molecules with and without
//! stereo marks, tetrahedral (cholesterol) and double-bond (retinol).

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use smarts_rs::PreparedTarget;
use smiles_rs::Smiles;
use std::hint::black_box;

const TARGETS: [(&str, &str); 4] = [
    (
        "cholesterol",
        "C[C@H](CCCC(C)C)[C@H]1CC[C@@H]2[C@@]1(CC[C@H]3[C@H]2CC=C4[C@@]3(CC[C@@H](C4)O)C)C",
    ),
    (
        "cholesterol_without_stereo",
        "CC(CCCC(C)C)C1CCC2C1(CCC3C2CC=C4C3(CCC(C4)O)C)C",
    ),
    ("retinol", r"CC1=C(C(CCC1)(C)C)/C=C/C(=C/C=C/C(=C/CO)/C)/C"),
    (
        "retinol_without_stereo",
        "CC1=C(C(CCC1)(C)C)C=CC(=CC=CC(=CCO)C)C",
    ),
];

fn bench_prepare_target(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("prepare_target");
    for (name, text) in TARGETS {
        let parsed = Smiles::from_str(text).expect("benchmark SMILES parses");
        group.bench_with_input(
            BenchmarkId::from_parameter(name),
            &parsed,
            |bencher, parsed| {
                bencher.iter_batched(
                    || parsed.clone(),
                    |target| black_box(PreparedTarget::new(target)),
                    criterion::BatchSize::SmallInput,
                );
            },
        );
    }
    group.finish();
}

criterion_group!(benches, bench_prepare_target);
criterion_main!(benches);
