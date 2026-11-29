#![forbid(unsafe_code)]

mod experiment;
#[cfg(feature = "gui")]
mod gui;
mod view;

use anyhow::{bail, ensure, Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use serde::Serialize;
use spectrum_dsp::channel::{Channel, Tap};
use spectrum_dsp::filter::{Fir, Iir, Shape};
use spectrum_dsp::metrics::{self, Bandwidth, Classification};
use spectrum_dsp::modem::{Analog, AnalogLink, Digital, DigitalLink};
use spectrum_dsp::signal::{Signal, SignalConfig};
use spectrum_dsp::spectral::{dft, Transform, Window};
use spectrum_dsp::{validate_count, Sample, MAX_SAMPLES};
use spectrum_io::{Format, Recording};
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use view::Plot;

#[derive(Parser)]
#[command(version, about = "Software-defined radio and DSP laboratory")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    #[command(about = "Generate synthetic IQ and measure a simulated channel or link")]
    Simulate(Simulation),
    #[command(about = "Measure or demodulate an authorized IQ recording")]
    Analyze(Analysis),
    #[command(about = "Convert an IQ recording or render a headless plot")]
    Export(Export),
    #[command(about = "Apply a causal filter and optionally plot its response")]
    Filter(Filter),
    #[command(about = "Time FFT, IFFT and optionally the reference DFT on this CPU")]
    Benchmark(Benchmark),
    #[cfg(feature = "gui")]
    #[command(about = "Open the interactive DSP dashboard")]
    Dashboard {
        #[arg(long)]
        input: Option<PathBuf>,
        #[arg(long, value_enum)]
        format: Option<IqFormat>,
        #[arg(long)]
        sample_rate: Option<f32>,
    },
    #[cfg(feature = "rtl-sdr")]
    #[command(about = "Record a bounded, authorized receive-only RTL-SDR capture")]
    Receive(Rtl),
}

#[derive(Clone, Copy, ValueEnum)]
enum IqFormat {
    #[value(name = "cf32-le")]
    Cf32Le,
    #[value(name = "cf32-be")]
    Cf32Be,
    #[value(name = "ci16-le")]
    Ci16Le,
    #[value(name = "ci16-be")]
    Ci16Be,
    Cu8,
}

impl From<IqFormat> for Format {
    fn from(value: IqFormat) -> Self {
        match value {
            IqFormat::Cf32Le => Self::Cf32Le,
            IqFormat::Cf32Be => Self::Cf32Be,
            IqFormat::Ci16Le => Self::Ci16Le,
            IqFormat::Ci16Be => Self::Ci16Be,
            IqFormat::Cu8 => Self::Cu8,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum Apodization {
    Rectangular,
    Hann,
    Hamming,
    Blackman,
}

impl From<Apodization> for Window {
    fn from(value: Apodization) -> Self {
        match value {
            Apodization::Rectangular => Self::Rectangular,
            Apodization::Hann => Self::Hann,
            Apodization::Hamming => Self::Hamming,
            Apodization::Blackman => Self::Blackman,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum Modulation {
    Am,
    Fm,
    Bpsk,
    Qpsk,
    Qam16,
}

impl Modulation {
    fn digital(self, rate: f32, samples_per_symbol: usize) -> Option<DigitalLink> {
        let modulation = match self {
            Self::Bpsk => Digital::Bpsk,
            Self::Qpsk => Digital::Qpsk,
            Self::Qam16 => Digital::Qam16,
            _ => return None,
        };
        Some(DigitalLink {
            modulation,
            samples_per_symbol,
            sample_rate: rate,
        })
    }

    fn analog(self, rate: f32, tuning: &Tuning) -> Option<AnalogLink> {
        let modulation = match self {
            Self::Am => Analog::Am {
                depth: tuning.am_depth,
            },
            Self::Fm => Analog::Fm {
                deviation_hz: tuning.fm_deviation,
            },
            _ => return None,
        };
        Some(AnalogLink {
            modulation,
            sample_rate: rate,
            carrier_hz: tuning.carrier,
        })
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum Source {
    Tone,
    Chirp,
    Impulse,
    Noise,
}

#[derive(Args)]
struct Tuning {
    #[arg(
        long,
        default_value_t = 8,
        help = "Integer oversampling for a Spectrum digital frame"
    )]
    samples_per_symbol: usize,
    #[arg(
        long,
        default_value_t = 0.0,
        allow_negative_numbers = true,
        help = "Known analog carrier frequency in Hz"
    )]
    carrier: f32,
    #[arg(
        long,
        default_value_t = 0.7,
        help = "AM modulation depth from zero to one, excluding zero"
    )]
    am_depth: f32,
    #[arg(
        long,
        default_value_t = 3500.0,
        help = "Peak FM frequency deviation in Hz"
    )]
    fm_deviation: f32,
}

#[derive(Args)]
struct Simulation {
    #[arg(long, value_enum, conflicts_with = "source")]
    modulation: Option<Modulation>,
    #[arg(long, value_enum)]
    source: Option<Source>,
    #[arg(long, default_value_t = 96_000.0)]
    sample_rate: f32,
    #[arg(
        long,
        default_value_t = 8192,
        help = "Number of samples for analog or synthetic sources"
    )]
    samples: usize,
    #[arg(
        long,
        default_value_t = 8192,
        help = "Digital payload bit count, excluding the pilot"
    )]
    bits: usize,
    #[arg(long, default_value_t = 17)]
    seed: u64,
    #[arg(
        long,
        default_value_t = 1000.0,
        allow_negative_numbers = true,
        help = "Tone, analog message, or chirp start frequency in Hz"
    )]
    frequency: f32,
    #[arg(
        long,
        default_value_t = 18_000.0,
        allow_negative_numbers = true,
        help = "Final synthetic chirp frequency in Hz"
    )]
    chirp_end: f32,
    #[arg(
        long,
        default_value_t = 1.0,
        help = "Analog-message or synthetic-source amplitude"
    )]
    amplitude: f32,
    #[arg(
        long,
        default_value_t = 0.0,
        allow_negative_numbers = true,
        help = "Initial analog-message or synthetic-source phase in radians"
    )]
    phase: f32,
    #[arg(
        long,
        allow_negative_numbers = true,
        help = "Add circular Gaussian noise at this target waveform SNR in dB"
    )]
    snr_db: Option<f32>,
    #[arg(
        long,
        default_value_t = 0.0,
        allow_negative_numbers = true,
        help = "Apply a channel frequency offset in Hz"
    )]
    frequency_offset: f32,
    #[arg(long, default_value_t = 0.0, help = "Apply channel attenuation in dB")]
    attenuation_db: f32,
    #[arg(long, value_parser = parse_tap, value_name = "DELAY,REAL,IMAG", help = "Add a delayed complex echo, with delay measured in samples")]
    echo: Vec<Tap>,
    #[command(flatten)]
    tuning: Tuning,
    #[arg(long)]
    output: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "cf32-le")]
    output_format: IqFormat,
    #[arg(long)]
    constellation: Option<PathBuf>,
}

fn parse_tap(value: &str) -> Result<Tap, String> {
    let fields: Vec<_> = value.split(',').collect();
    let [delay, real, imaginary] = fields.as_slice() else {
        return Err("expected DELAY,REAL,IMAG".to_owned());
    };
    Ok(Tap {
        delay: delay.parse().map_err(|_| "invalid echo delay")?,
        gain: Sample::new(
            real.parse().map_err(|_| "invalid real gain")?,
            imaginary.parse().map_err(|_| "invalid imaginary gain")?,
        ),
    })
}

#[derive(Args)]
struct Input {
    input: PathBuf,
    #[arg(long, value_enum)]
    format: Option<IqFormat>,
    #[arg(long)]
    sample_rate: Option<f32>,
    #[arg(long, default_value_t = MAX_SAMPLES)]
    max_samples: usize,
}

impl Input {
    fn load(&self) -> Result<Recording> {
        spectrum_io::load(
            &self.input,
            self.format.map(Into::into),
            self.sample_rate,
            self.max_samples,
        )
    }
}

#[derive(Args)]
struct SpectralOptions {
    #[arg(long, default_value_t = 2048)]
    fft_size: usize,
    #[arg(long, value_enum, default_value = "hann")]
    window: Apodization,
}

#[derive(Args)]
struct Analysis {
    #[command(flatten)]
    input: Input,
    #[command(flatten)]
    spectral: SpectralOptions,
    #[command(flatten)]
    tuning: Tuning,
    #[arg(long, default_value_t = 0.99)]
    occupied_fraction: f64,
    #[arg(long, value_enum)]
    demod: Option<Modulation>,
    #[arg(
        long,
        requires = "demod",
        help = "Write one recovered bit or analog sample per line"
    )]
    demod_output: Option<PathBuf>,
    #[arg(long, help = "Aligned clean IQ recording for reference SNR")]
    reference: Option<PathBuf>,
}

#[derive(Args)]
struct Export {
    #[command(flatten)]
    input: Input,
    output: PathBuf,
    #[arg(long, value_enum, default_value = "cf32-le")]
    output_format: IqFormat,
    #[arg(long, value_enum)]
    plot: Option<Plot>,
    #[command(flatten)]
    spectral: SpectralOptions,
}

#[derive(Clone, Copy, ValueEnum)]
enum Family {
    Fir,
    Iir,
}

#[derive(Clone, Copy, ValueEnum)]
enum FilterShape {
    LowPass,
    HighPass,
    BandPass,
    BandStop,
}

#[derive(Args)]
struct Filter {
    #[command(flatten)]
    input: Input,
    output: PathBuf,
    #[arg(long, value_enum, default_value = "fir")]
    family: Family,
    #[arg(long, value_enum)]
    shape: FilterShape,
    #[arg(long)]
    cutoff: f32,
    #[arg(long)]
    upper: Option<f32>,
    #[arg(long, default_value_t = 129)]
    taps: usize,
    #[arg(long, value_enum, default_value = "hamming")]
    window: Apodization,
    #[arg(long, value_enum, default_value = "cf32-le")]
    output_format: IqFormat,
    #[arg(long)]
    plot: Option<PathBuf>,
}

#[derive(Args)]
struct Benchmark {
    #[arg(long, default_value_t = 1024)]
    size: usize,
    #[arg(long, default_value_t = 100)]
    iterations: usize,
    #[arg(long)]
    reference: bool,
}

#[cfg(feature = "rtl-sdr")]
#[derive(Args)]
struct Rtl {
    output: PathBuf,
    #[arg(long)]
    center_hz: u32,
    #[arg(long, default_value_t = 2_048_000)]
    sample_rate: u32,
    #[arg(long, default_value_t = 262_144)]
    samples: usize,
    #[arg(long, default_value_t = 0)]
    device: u32,
    #[arg(long, allow_negative_numbers = true)]
    gain_db: Option<f32>,
    #[arg(long, value_enum, default_value = "cf32-le")]
    output_format: IqFormat,
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Simulate(options) => simulate(options),
        Command::Analyze(options) => analyze(options),
        Command::Export(options) => export(&options),
        Command::Filter(options) => filter(&options),
        Command::Benchmark(options) => benchmark(&options),
        #[cfg(feature = "gui")]
        Command::Dashboard {
            input,
            format,
            sample_rate,
        } => {
            let recording = input
                .as_deref()
                .map(|path| {
                    spectrum_io::load(path, format.map(Into::into), sample_rate, MAX_SAMPLES)
                })
                .transpose()?;
            gui::run(recording)
        }
        #[cfg(feature = "rtl-sdr")]
        Command::Receive(options) => {
            let recording = spectrum_io::rtl::receive(&spectrum_io::rtl::RtlConfig {
                center_hz: options.center_hz,
                sample_rate: options.sample_rate,
                count: options.samples,
                device: options.device,
                gain_db: options.gain_db,
            })?;
            spectrum_io::save(&options.output, &recording, options.output_format.into())
        }
    }
}

fn json(value: &impl Serialize) -> Result<()> {
    let mut output = std::io::stdout().lock();
    serde_json::to_writer_pretty(&mut output, value)?;
    writeln!(output)?;
    Ok(())
}

fn export_recording(
    path: Option<&Path>,
    format: IqFormat,
    iq: Vec<Sample>,
    rate: f32,
) -> Result<()> {
    if let Some(path) = path {
        spectrum_io::save(path, &Recording::new(iq, rate)?, format.into())?;
    }
    Ok(())
}

fn simulate(options: Simulation) -> Result<()> {
    let rate = options.sample_rate;
    let channel = Channel {
        snr_db: options.snr_db,
        frequency_offset_hz: options.frequency_offset,
        attenuation_db: options.attenuation_db,
        echoes: options.echo,
        seed: options.seed ^ 0x4e4f495345,
    };
    let output = options.output.as_deref();
    if options.source.is_none() {
        let mode = options.modulation.unwrap_or(Modulation::Qpsk);
        if let Some(link) = mode.digital(rate, options.tuning.samples_per_symbol) {
            let run = experiment::digital(link, &channel, options.bits, options.seed)?;
            export_recording(output, options.output_format, run.observed.iq, rate)?;
            if let Some(path) = options.constellation {
                view::export(&path, &view::constellation(&run.symbols))?;
            }
            return json(&run.report);
        }
        ensure!(
            options.constellation.is_none(),
            "symbol constellation requires digital modulation"
        );
        let link = mode
            .analog(rate, &options.tuning)
            .context("invalid analog modulation")?;
        let message = SignalConfig {
            sample_rate: rate,
            count: options.samples,
            amplitude: options.amplitude,
            phase_rad: options.phase,
            signal: Signal::Tone {
                frequency_hz: options.frequency,
            },
        }
        .generate()?
        .into_iter()
        .map(|x| x.re)
        .collect::<Vec<_>>();
        let (observed, report) = experiment::analog(link, &channel, &message)?;
        export_recording(output, options.output_format, observed.iq, rate)?;
        return json(&report);
    }
    ensure!(
        options.constellation.is_none(),
        "symbol constellation requires digital modulation"
    );
    let signal = match options.source.context("missing signal source")? {
        Source::Tone => Signal::Tone {
            frequency_hz: options.frequency,
        },
        Source::Chirp => Signal::Chirp {
            start_hz: options.frequency,
            end_hz: options.chirp_end,
        },
        Source::Impulse => Signal::Impulse,
        Source::Noise => Signal::Noise { seed: options.seed },
    };
    let sent = SignalConfig {
        sample_rate: rate,
        count: options.samples,
        amplitude: options.amplitude,
        phase_rad: options.phase,
        signal,
    }
    .generate()?;
    let observed = channel.apply(&sent, rate)?;
    let snr = metrics::snr_db(&observed.clean, &observed.iq)
        .ok()
        .filter(|snr| snr.is_finite());
    let report = summarize(&observed.iq, rate, 2048, Window::Hann, 0.99, snr, None)?;
    export_recording(output, options.output_format, observed.iq, rate)?;
    json(&report)
}

#[derive(Serialize)]
struct AnalysisReport {
    samples: usize,
    sample_rate_hz: f32,
    center_frequency_hz: Option<f64>,
    peak_baseband_hz: Option<f64>,
    occupied_bandwidth: Option<Bandwidth>,
    reference_snr_db: Option<f64>,
    classification: Classification,
    demodulated_values: Option<usize>,
    estimated_frequency_offset_hz: Option<f32>,
}

fn summarize(
    iq: &[Sample],
    rate: f32,
    size: usize,
    window: Window,
    fraction: f64,
    snr: Option<f64>,
    center: Option<f64>,
) -> Result<AnalysisReport> {
    ensure!(
        fraction > 0.0 && fraction <= 1.0,
        "occupied fraction must lie in (0, 1]"
    );
    let psd = view::density(iq, rate, size, window)?;
    let has_energy = psd.power.iter().any(|x| *x > 0.0);
    Ok(AnalysisReport {
        samples: iq.len(),
        sample_rate_hz: rate,
        center_frequency_hz: center,
        peak_baseband_hz: has_energy
            .then(|| metrics::peak_frequency(&psd))
            .transpose()?,
        occupied_bandwidth: has_energy
            .then(|| metrics::occupied_bandwidth(&psd, fraction))
            .transpose()?,
        reference_snr_db: snr,
        classification: metrics::classify(iq)?,
        demodulated_values: None,
        estimated_frequency_offset_hz: None,
    })
}

fn save_values(
    path: &Path,
    values: impl IntoIterator<Item = impl std::fmt::Display>,
) -> Result<()> {
    let mut file = BufWriter::new(std::fs::File::create(path)?);
    for value in values {
        writeln!(file, "{value}")?;
    }
    file.flush()?;
    Ok(())
}

fn analyze(options: Analysis) -> Result<()> {
    let recording = options.input.load()?;
    let rate = recording.sample_rate;
    let snr = if let Some(path) = options.reference {
        let reference =
            spectrum_io::load(&path, None, None, options.input.max_samples).or_else(|error| {
                if matches!(
                    path.extension().and_then(|ext| ext.to_str()),
                    Some("sigmf-data" | "sigmf-meta")
                ) {
                    return Err(error);
                }
                spectrum_io::load(
                    &path,
                    options.input.format.map(Into::into),
                    Some(rate),
                    options.input.max_samples,
                )
            })?;
        ensure!(
            reference.sample_rate == rate,
            "reference sample rate differs from the recording"
        );
        let value = metrics::snr_db(&reference.iq, &recording.iq)?;
        value.is_finite().then_some(value)
    } else {
        None
    };
    let mut report = summarize(
        &recording.iq,
        rate,
        options.spectral.fft_size,
        options.spectral.window.into(),
        options.occupied_fraction,
        snr,
        recording.center_hz(),
    )?;
    if let Some(mode) = options.demod {
        if let Some(link) = mode.digital(rate, options.tuning.samples_per_symbol) {
            let decoded = link.receive(&recording.iq)?;
            report.classification = metrics::classify(&decoded.symbols)?;
            report.demodulated_values = Some(decoded.bits.len());
            report.estimated_frequency_offset_hz = Some(decoded.frequency_offset_hz);
            if let Some(path) = options.demod_output {
                save_values(&path, decoded.bits)?;
            }
        } else {
            let link = mode
                .analog(rate, &options.tuning)
                .context("invalid analog modulation")?;
            let message = link.demodulate(&recording.iq)?;
            report.demodulated_values = Some(message.len());
            if let Some(path) = options.demod_output {
                save_values(&path, message)?;
            }
        }
    }
    json(&report)
}

fn export(options: &Export) -> Result<()> {
    let recording = options.input.load()?;
    if let Some(plot) = options.plot {
        let data = view::make(
            plot,
            &recording.iq,
            recording.sample_rate,
            options.spectral.fft_size,
            options.spectral.window.into(),
        )?;
        view::export(&options.output, &data)
    } else {
        spectrum_io::save(&options.output, &recording, options.output_format.into())
    }
}

fn filter(options: &Filter) -> Result<()> {
    let mut recording = options.input.load()?;
    let rate = recording.sample_rate;
    let shape = match (options.shape, options.upper) {
        (FilterShape::LowPass, None) => Shape::LowPass {
            cutoff_hz: options.cutoff,
        },
        (FilterShape::HighPass, None) => Shape::HighPass {
            cutoff_hz: options.cutoff,
        },
        (FilterShape::BandPass, Some(high_hz)) => Shape::BandPass {
            low_hz: options.cutoff,
            high_hz,
        },
        (FilterShape::BandStop, Some(high_hz)) => Shape::BandStop {
            low_hz: options.cutoff,
            high_hz,
        },
        _ => bail!("--upper is required for band filters and unavailable for single-edge filters"),
    };
    let plot = match options.family {
        Family::Fir => {
            let mut filter = Fir::design(shape, rate, options.taps, options.window.into())?;
            filter.process(&mut recording.iq)?;
            options
                .plot
                .as_ref()
                .map(|_| view::response(rate, |frequency| filter.magnitude(frequency)))
        }
        Family::Iir => {
            let mut filter = Iir::design(shape, rate)?;
            filter.process(&mut recording.iq)?;
            options
                .plot
                .as_ref()
                .map(|_| view::response(rate, |frequency| filter.magnitude(frequency)))
        }
    };
    spectrum_io::save(&options.output, &recording, options.output_format.into())?;
    if let Some((path, plot)) = options.plot.as_ref().zip(plot) {
        view::export(path, &plot)?;
    }
    Ok(())
}

#[derive(Serialize)]
struct Timings {
    size: usize,
    iterations: usize,
    fft_ns_per_call: f64,
    ifft_ns_per_call: f64,
    reference_dft_ns: Option<f64>,
    max_fft_dft_error: Option<f32>,
}

fn benchmark(options: &Benchmark) -> Result<()> {
    ensure!(
        (1..=2000).contains(&options.iterations),
        "iterations must be between 1 and 2000"
    );
    validate_count(options.size)?;
    let transform = Transform::new(options.size)?;
    let samples = SignalConfig {
        sample_rate: 48_000.0,
        count: options.size,
        amplitude: 1.0,
        phase_rad: 0.0,
        signal: Signal::Noise { seed: 1234 },
    }
    .generate()?;
    let forward = transform.fft(&samples)?;
    black_box(transform.ifft(&forward)?);
    let measure = |mut run: Box<dyn FnMut() -> spectrum_dsp::Result<Vec<Sample>>>| -> Result<f64> {
        let started = Instant::now();
        for _ in 0..options.iterations {
            black_box(run()?);
        }
        Ok(started.elapsed().as_secs_f64() * 1e9 / options.iterations as f64)
    };
    let fft = measure(Box::new(|| transform.fft(black_box(&samples))))?;
    let ifft = measure(Box::new(|| transform.ifft(black_box(&forward))))?;
    let (reference_dft_ns, max_fft_dft_error) = if options.reference {
        let started = Instant::now();
        let reference = dft(black_box(&samples), false)?;
        let elapsed = started.elapsed().as_secs_f64() * 1e9;
        let error = reference
            .iter()
            .zip(&forward)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f32, f32::max);
        (Some(elapsed), Some(error))
    } else {
        (None, None)
    };
    json(&Timings {
        size: options.size,
        iterations: options.iterations,
        fft_ns_per_call: fft,
        ifft_ns_per_call: ifft,
        reference_dft_ns,
        max_fft_dft_error,
    })
}
