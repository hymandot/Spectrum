use anyhow::{bail, ensure, Result};
use clap::ValueEnum;
use plotters::coord::Shift;
use plotters::prelude::*;
use plotters::style::register_font;
use spectrum_dsp::spectral::{bin_frequency, stft, Spectrum, Stft, Window, MAX_SPECTROGRAM_CELLS};
use spectrum_dsp::Sample;
use std::path::Path;
use std::sync::OnceLock;

const BACKGROUND: RGBColor = RGBColor(12, 20, 31);
const INK: RGBColor = RGBColor(221, 233, 244);
const GRID: RGBColor = RGBColor(52, 70, 88);
const BLUE: RGBColor = RGBColor(62, 211, 229);
const ORANGE: RGBColor = RGBColor(255, 187, 100);

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Plot {
    Spectrum,
    Waterfall,
    Waveform,
    Constellation,
}

pub struct PlotData {
    pub title: &'static str,
    pub x_label: &'static str,
    pub y_label: &'static str,
    pub x: (f64, f64),
    pub y: (f64, f64),
    pub content: Content,
}

pub enum Content {
    Lines(Vec<Vec<(f64, f64)>>),
    Points(Vec<(f64, f64)>),
    Heatmap {
        width: usize,
        height: usize,
        cells: Vec<[u8; 3]>,
    },
}

fn db(value: f64) -> f64 {
    10.0 * value.max(1e-30).log10()
}

fn extent(points: impl Iterator<Item = f64>) -> (f64, f64) {
    let (lo, hi) = points.fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), value| {
        (low.min(value), high.max(value))
    });
    let pad = ((hi - lo) * 0.07).max(1e-6);
    (lo - pad, hi + pad)
}

pub fn time_frequency(samples: &[Sample], rate: f32, size: usize, window: Window) -> Result<Stft> {
    ensure!(size > 0, "FFT size must be positive");
    let frames = (MAX_SPECTROGRAM_CELLS / size).clamp(1, 160);
    Ok(stft(
        samples,
        rate,
        size,
        (size / 2).max(1),
        window,
        frames,
    )?)
}

pub fn density(samples: &[Sample], rate: f32, size: usize, window: Window) -> Result<Spectrum> {
    Ok(time_frequency(samples, rate, size, window)?.welch())
}

pub fn spectrum_plot(spectrum: &Spectrum) -> PlotData {
    let stride = spectrum.power.len().div_ceil(2048).max(1);
    let points: Vec<_> = spectrum
        .power
        .chunks(stride)
        .enumerate()
        .map(|(i, group)| {
            let max = group.iter().copied().fold(0.0_f64, f64::max);
            (spectrum.frequency(i * stride), db(max))
        })
        .collect();
    let y = extent(points.iter().map(|&(_, y)| y));
    let rate = f64::from(spectrum.sample_rate);
    PlotData {
        title: "Power spectrum",
        x_label: "Baseband frequency (Hz)",
        y_label: "PSD (dB/Hz)",
        x: (-rate / 2.0, rate / 2.0),
        y,
        content: Content::Lines(vec![points]),
    }
}

pub fn waveform(samples: &[Sample], rate: f32) -> PlotData {
    let samples = &samples[..samples.len().min(1024)];
    let trace = |imaginary: bool| {
        samples
            .iter()
            .enumerate()
            .map(|(index, x)| {
                (
                    index as f64 / f64::from(rate) * 1000.0,
                    f64::from(if imaginary { x.im } else { x.re }),
                )
            })
            .collect()
    };
    let y = extent(
        samples
            .iter()
            .flat_map(|x| [f64::from(x.re), f64::from(x.im)]),
    );
    PlotData {
        title: "Waveform (I and Q)",
        x_label: "Time (ms)",
        y_label: "Amplitude",
        x: (0.0, samples.len() as f64 / f64::from(rate) * 1000.0),
        y,
        content: Content::Lines(vec![trace(false), trace(true)]),
    }
}

pub fn constellation(samples: &[Sample]) -> PlotData {
    let stride = samples.len().div_ceil(4096).max(1);
    let points: Vec<_> = samples
        .iter()
        .step_by(stride)
        .map(|s| (f64::from(s.re), f64::from(s.im)))
        .collect();
    let max = points
        .iter()
        .flat_map(|&(x, y)| [x.abs(), y.abs()])
        .fold(0.1_f64, f64::max)
        * 1.12;
    PlotData {
        title: "Constellation",
        x_label: "In-phase (I)",
        y_label: "Quadrature (Q)",
        x: (-max, max),
        y: (-max, max),
        content: Content::Points(points),
    }
}

pub fn waterfall(transform: &Stft) -> PlotData {
    let rate = transform.sample_rate();
    let density = transform.spectrogram();
    let size = density.ncols();
    let height = density.nrows();
    let width = size.min(480);
    let peak = db(density.iter().copied().fold(0.0_f64, f64::max));
    let mut cells = Vec::with_capacity(width * height);
    for row in density.rows().into_iter().rev() {
        for x in 0..width {
            let start = x * size / width;
            let stop = (x + 1) * size / width;
            let max = (start..stop).map(|i| row[i]).fold(0.0_f64, f64::max);
            cells.push(heat_color(((db(max) - peak) / 65.0 + 1.0).clamp(0.0, 1.0)));
        }
    }
    let start_times = transform.frame_starts();
    let frame_step = if height <= 1 {
        (size / 2).max(1) as f64
    } else {
        start_times[height - 1] as f64 / (height - 1) as f64
    };
    let time = (start_times[height - 1] as f64 + frame_step) / f64::from(rate);
    let left = bin_frequency(rate, size, 0) - f64::from(rate) / (2.0 * size as f64);
    PlotData {
        title: "Waterfall (65 dB relative to peak)",
        x_label: "Baseband frequency (Hz)",
        y_label: "Frame start (s)",
        x: (left, left + f64::from(rate)),
        y: (0.0, time),
        content: Content::Heatmap {
            width,
            height,
            cells,
        },
    }
}

fn heat_color(level: f64) -> [u8; 3] {
    let stops = [
        [12.0, 20.0, 31.0],
        [54.0, 55.0, 130.0],
        [29.0, 157.0, 181.0],
        [255.0, 222.0, 120.0],
    ];
    let scaled = level * 3.0;
    let start = (scaled as usize).min(2);
    let mix = scaled - start as f64;
    std::array::from_fn(|i| (stops[start][i] * (1.0 - mix) + stops[start + 1][i] * mix) as u8)
}

pub fn response(rate: f32, magnitude: impl Fn(f64) -> f64) -> PlotData {
    let points = (0..=512)
        .map(|index| {
            let frequency = index as f64 / 1024.0;
            let gain = 20.0 * magnitude(frequency).max(1e-6).log10();
            (frequency * f64::from(rate), gain.max(-100.0))
        })
        .collect();
    PlotData {
        title: "Filter magnitude response",
        x_label: "Frequency (Hz)",
        y_label: "Gain (dB)",
        x: (0.0, f64::from(rate) / 2.0),
        y: (-100.0, 6.0),
        content: Content::Lines(vec![points]),
    }
}

pub fn make(
    kind: Plot,
    samples: &[Sample],
    rate: f32,
    size: usize,
    window: Window,
) -> Result<PlotData> {
    Ok(match kind {
        Plot::Spectrum => spectrum_plot(&density(samples, rate, size, window)?),
        Plot::Waterfall => waterfall(&time_frequency(samples, rate, size, window)?),
        Plot::Waveform => waveform(samples, rate),
        Plot::Constellation => constellation(samples),
    })
}

pub fn export(path: &Path, plot: &PlotData) -> Result<()> {
    static FONT: OnceLock<bool> = OnceLock::new();
    ensure!(
        *FONT.get_or_init(|| register_font(
            "Liberation Sans",
            FontStyle::Normal,
            include_bytes!("../assets/LiberationSans-Regular.ttf")
        )
        .is_ok()),
        "could not initialize plot font"
    );
    const SIDE: u32 = 640;
    let dimensions = if matches!(&plot.content, Content::Points(_)) {
        (SIDE, SIDE)
    } else {
        (1040, SIDE)
    };
    match path.extension().and_then(|ext| ext.to_str()) {
        Some("svg") => render(SVGBackend::new(path, dimensions).into_drawing_area(), plot),
        Some("png") => render(
            BitMapBackend::new(path, dimensions).into_drawing_area(),
            plot,
        ),
        _ => bail!("plot filename must end in .svg or .png"),
    }
}

fn render<B: DrawingBackend>(area: DrawingArea<B, Shift>, plot: &PlotData) -> Result<()>
where
    B::ErrorType: std::error::Error + Send + Sync + 'static,
{
    area.fill(&BACKGROUND)?;
    let y_label_width = if matches!(&plot.content, Content::Points(_)) {
        64
    } else {
        76
    };
    let mut chart = ChartBuilder::on(&area)
        .margin(24)
        .caption(plot.title, ("Liberation Sans", 26).into_font().color(&INK))
        .x_label_area_size(52)
        .y_label_area_size(y_label_width)
        .build_cartesian_2d(plot.x.0..plot.x.1, plot.y.0..plot.y.1)?;
    let draw_mesh = |chart: &mut ChartContext<
        '_,
        B,
        Cartesian2d<plotters::coord::types::RangedCoordf64, plotters::coord::types::RangedCoordf64>,
    >| {
        chart
            .configure_mesh()
            .x_desc(plot.x_label)
            .y_desc(plot.y_label)
            .axis_style(INK)
            .light_line_style(GRID.mix(0.4))
            .bold_line_style(GRID)
            .axis_desc_style(("Liberation Sans", 17).into_font().color(&INK))
            .label_style(("Liberation Sans", 14).into_font().color(&INK))
            .draw()
    };
    if let Content::Heatmap {
        width,
        height,
        cells,
    } = &plot.content
    {
        let dx = (plot.x.1 - plot.x.0) / *width as f64;
        let dy = (plot.y.1 - plot.y.0) / *height as f64;
        chart.draw_series(cells.iter().enumerate().map(|(index, &[r, g, b])| {
            let x = plot.x.0 + (index % width) as f64 * dx;
            let y = plot.y.1 - (index / width) as f64 * dy;
            Rectangle::new([(x, y - dy), (x + dx, y)], RGBColor(r, g, b).filled())
        }))?;
    }
    draw_mesh(&mut chart)?;
    match &plot.content {
        Content::Lines(lines) => {
            for (index, (line, color)) in lines.iter().zip([BLUE, ORANGE]).enumerate() {
                let series = chart
                    .draw_series(LineSeries::new(line.iter().copied(), color.stroke_width(2)))?;
                if lines.len() == 2 {
                    series.label(["I", "Q"][index]).legend(move |(x, y)| {
                        PathElement::new(vec![(x, y), (x + 16, y)], color.stroke_width(2))
                    });
                }
            }
            if lines.len() == 2 {
                chart
                    .configure_series_labels()
                    .background_style(BACKGROUND)
                    .border_style(GRID)
                    .label_font(("Liberation Sans", 14).into_font().color(&INK))
                    .draw()?;
            }
        }
        Content::Points(points) => {
            chart.draw_series(
                points
                    .iter()
                    .map(|&point| Circle::new(point, 2, BLUE.mix(0.6).filled())),
            )?;
        }
        Content::Heatmap { .. } => {}
    }
    area.present()?;
    Ok(())
}
