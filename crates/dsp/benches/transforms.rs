use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use spectrum_dsp::signal::{Signal, SignalConfig};
use spectrum_dsp::spectral::{dft, stft, Transform, Window};
use std::hint::black_box;

fn input(count: usize) -> Vec<spectrum_dsp::Sample> {
    SignalConfig {
        sample_rate: 96_000.0,
        count,
        amplitude: 1.0,
        phase_rad: 0.0,
        signal: Signal::Noise { seed: 123 },
    }
    .generate()
    .unwrap()
}

fn transforms(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("transforms");
    for size in [256, 1024, 4096] {
        let samples = input(size);
        let plan = Transform::new(size).unwrap();
        let frequency = plan.fft(&samples).unwrap();
        group.throughput(Throughput::Elements(size as u64));
        group.bench_with_input(BenchmarkId::new("fft", size), &samples, |bench, iq| {
            bench.iter(|| plan.fft(black_box(iq)).unwrap());
        });
        group.bench_with_input(BenchmarkId::new("ifft", size), &frequency, |bench, iq| {
            bench.iter(|| plan.ifft(black_box(iq)).unwrap());
        });
        if size <= 1024 {
            group.bench_with_input(
                BenchmarkId::new("reference_dft", size),
                &samples,
                |bench, iq| {
                    bench.iter(|| dft(black_box(iq), false).unwrap());
                },
            );
        }
    }
    group.finish();

    let samples = input(65_536);
    criterion.bench_function("stft_welch/65536_1024", |bench| {
        bench.iter(|| {
            stft(black_box(&samples), 96_000.0, 1024, 512, Window::Hann, 64)
                .unwrap()
                .welch()
        });
    });
}

criterion_group!(benches, transforms);
criterion_main!(benches);
