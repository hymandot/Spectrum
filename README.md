# Spectrum

Spectrum is a software-defined radio and digital signal processing laboratory written in stable Rust. Its default workflow generates deterministic complex baseband samples, models a channel, recovers the simulated signal, and measures receiver performance. It runs on a CPU from the command line or as an interactive egui dashboard.

## Run a QPSK experiment

```sh
mkdir -p out
cargo run --release --locked -- simulate --modulation qpsk --bits 8192 --seed 17 \
  --sample-rate 96000 --samples-per-symbol 8 --snr-db 18 --frequency-offset 137 \
  --attenuation-db 6 --echo 3,0.05,-0.02 --output out/qpsk.sigmf-meta \
  --constellation out/qpsk-symbols.svg
cargo run --release --locked -- analyze out/qpsk.sigmf-data --demod qpsk \
  --samples-per-symbol 8 --demod-output out/decoded-bits.txt
cargo run --release --locked -- export out/qpsk.sigmf-meta out/qpsk-spectrum.png --plot spectrum
cargo run --release --locked -- export out/qpsk.sigmf-meta out/qpsk-waterfall.svg --plot waterfall
```

The simulation reports waveform SNR against the clean channel output, pilot-estimated frequency offset, payload EVM against the mapped symbols, bit errors, BER, and a classification of the equalized symbols. Analysis reopens the capture and can write decoded bits as one binary digit per line. It also reports peak baseband frequency and equal-tail occupied bandwidth. An undefined or infinite metric is represented by JSON `null`. A SigMF export creates a pair and requires a fresh basename.

## Commands

| Command | Use |
| --- | --- |
| `simulate` | Generate tone, chirp, impulse, seeded noise, conventional AM, FM, BPSK, QPSK, or 16-QAM. Configure sample rate, seed, SNR, frequency offset, attenuation, and delayed complex echo gains. |
| `analyze` | Estimate peak frequency and occupied bandwidth, classify IQ, optionally compare an aligned IQ reference for SNR, or demodulate an authorized capture. |
| `export` | Convert raw IQ and SigMF captures or render spectrum, waterfall, waveform, and constellation to SVG or PNG. |
| `filter` | Apply a causal FIR or IIR low-pass, high-pass, band-pass, or band-stop filter and optionally render its magnitude response. |
| `benchmark` | Measure FFT and inverse FFT on the local CPU and optionally time the direct DFT and compare its output. |
| `dashboard` | Run the interactive laboratory with Cargo feature `gui`. |
| `receive` | Take a bounded, receive-only capture with Cargo feature `rtl-sdr` and Osmocom's `rtl_sdr` executable. |

Use `cargo run --locked -- <command> --help` for arguments, units, and defaults. Running `simulate` with no options exercises a clean QPSK link. To produce a synthetic chirp and filter the result:

```sh
cargo run --locked -- simulate --source chirp --frequency -15000 --chirp-end 18000 \
  --samples 32768 --output out/chirp.iq
cargo run --locked -- filter out/chirp.iq out/chirp-filtered.iq --sample-rate 96000 \
  --family fir --shape band-pass --cutoff 3000 --upper 9000 --taps 129 \
  --plot out/band-pass.svg
```

Raw IQ stores interleaved I and Q components and takes an explicit sample rate. The supported formats are `cf32-le`, `cf32-be`, `ci16-le`, `ci16-be`, and `cu8`. SigMF accepts either filename in the pair and reads the format and rate from metadata. Integer encodings quantize and saturate values. Float encodings preserve finite f32 components. See [file and framing details](docs/design.md#recording-compatibility).

## Dashboard and optional hardware

```sh
cargo run --release --locked --features gui -- dashboard
cargo run --release --locked --features gui -- dashboard --input out/qpsk.sigmf-meta
```

Switch among spectrum, waterfall, waveform, constellation, and filter-response views. Scroll within a plot to zoom, drag to move the view, and double-click to reset. The simulation panel exposes symbol modulation and channel settings. For a loaded recording, constellation points are raw IQ. The dashboard requires a native display and OpenGL support. A software OpenGL driver is suitable.

For an RTL-SDR dongle, install the Osmocom `rtl_sdr` executable, configure normal USB access, and choose a frequency you are authorized to receive:

```sh
cargo run --release --locked --features rtl-sdr -- receive out/capture.sigmf-meta \
  --center-hz "$AUTHORIZED_CENTER_HZ" --sample-rate 2048000 --samples 262144
```

The application uses simulated signals and files or captures that you are authorized to process. Hardware support is receive-only.

## Build and verify

Use current stable Rust and Cargo. Default features require no display, GPU, SDR, or privileged access. Smaller systems can build with `-j 2` or set `CARGO_BUILD_JOBS=2`. Linux desktop builds can use X11 or Wayland. On Debian-derived systems the GUI build may need `pkg-config`, `libx11-dev`, `libxkbcommon-dev`, `libwayland-dev`, and `libgl1-mesa-dev`.

```sh
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo test --locked --workspace
cargo test --locked --workspace --all-features
cargo bench --locked -p spectrum-dsp --bench transforms -- --quick
cargo run --release --locked -- benchmark --size 256 --iterations 100 --reference
```

The benchmark commands measure locally. Criterion results depend on CPU, compiler, build profile, frequency scaling, and concurrent load. The benchmark includes input validation and output allocation in FFT/IFFT costs and excludes plan creation from those two measurements.

## Architecture

[`crates/dsp/`](crates/dsp) implements transforms, filters, channel models, and receiver metrics. [`crates/io/`](crates/io) reads and writes raw IQ and SigMF recordings. [`crates/app/`](crates/app) provides the CLI, plots, and optional egui dashboard. The default CLI build needs no radio hardware. Set sample rate and format explicitly for raw IQ, or supply a SigMF pair with that metadata.

## Design and license

Read [DSP equations, architecture, and limitations](docs/design.md) for spectral normalization, filter design, framing, and metric definitions. Spectrum source is distributed under the [MIT license](LICENSE). The font bundled for headless rendering is distributed under the [SIL Open Font License](crates/app/assets/FONT-LICENSE.txt).
