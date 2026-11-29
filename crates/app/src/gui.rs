use crate::experiment::{self, LinkReport};
use crate::view::{self, Content, PlotData};
use anyhow::{Context, Result};
use eframe::egui::{
    self, pos2, vec2, Align2, Color32, FontId, Pos2, Rect, RichText, Sense, Stroke, TextureHandle,
    TextureOptions,
};
use spectrum_dsp::channel::{Channel, Tap};
use spectrum_dsp::filter::{Fir, Iir, Shape};
use spectrum_dsp::metrics;
use spectrum_dsp::modem::{Digital, DigitalLink};
use spectrum_dsp::spectral::Window;
use spectrum_dsp::Sample;
use spectrum_io::Recording;

const PANEL: Color32 = Color32::from_rgb(12, 20, 31);
const GRID: Color32 = Color32::from_rgb(45, 63, 80);
const INK: Color32 = Color32::from_rgb(221, 233, 244);
const MUTED: Color32 = Color32::from_rgb(151, 173, 192);
const BLUE: Color32 = Color32::from_rgb(62, 211, 229);
const ORANGE: Color32 = Color32::from_rgb(255, 187, 100);
const PLOT_LABELS: [&str; 5] = [
    "Spectrum",
    "Waterfall",
    "Waveform",
    "Constellation",
    "Filter response",
];
const RATE: f32 = 96_000.0;

pub fn run(recording: Option<Recording>) -> Result<()> {
    let native = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([840.0, 570.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Spectrum",
        native,
        Box::new(move |context| {
            let mut dashboard = Dashboard::new(recording);
            let mut visuals = egui::Visuals::dark();
            visuals.panel_fill = Color32::from_rgb(19, 29, 42);
            visuals.window_fill = PANEL;
            visuals.override_text_color = Some(INK);
            visuals.selection.bg_fill = Color32::from_rgb(29, 84, 103);
            context.egui_ctx.set_visuals(visuals);
            dashboard.refresh(&context.egui_ctx);
            Ok(Box::new(dashboard))
        }),
    )
    .map_err(|error| anyhow::anyhow!("{error}"))
}

struct Dashboard {
    recording: Option<Recording>,
    modulation: Digital,
    noise: f32,
    offset: f32,
    attenuation: f32,
    echo: f32,
    fft: usize,
    window: usize,
    tab: usize,
    iir: bool,
    shape: usize,
    edge: f32,
    upper: f32,
    plots: Vec<PlotData>,
    filter: Option<PlotData>,
    texture: Option<TextureHandle>,
    report: Option<LinkReport>,
    analysis: String,
    error: Option<String>,
    filter_error: Option<String>,
    viewport: Viewport,
}

impl Dashboard {
    fn new(recording: Option<Recording>) -> Self {
        let rate = recording.as_ref().map_or(RATE, |input| input.sample_rate);
        Self {
            recording,
            modulation: Digital::Qpsk,
            noise: 18.0,
            offset: 137.0,
            attenuation: 6.0,
            echo: 0.05,
            fft: 1024,
            window: 1,
            tab: 0,
            iir: false,
            shape: 0,
            edge: rate / 24.0,
            upper: rate / 12.0,
            plots: Vec::new(),
            filter: None,
            texture: None,
            report: None,
            analysis: String::new(),
            error: None,
            filter_error: None,
            viewport: Viewport::default(),
        }
    }

    fn rate(&self) -> f32 {
        self.recording
            .as_ref()
            .map_or(RATE, |input| input.sample_rate)
    }

    fn refresh(&mut self, context: &egui::Context) {
        self.error = self
            .compute(context)
            .err()
            .map(|error| format!("{error:#}"));
        self.update_filter();
        self.viewport = Viewport::default();
    }

    fn compute(&mut self, context: &egui::Context) -> Result<()> {
        let rate = self.rate();
        let window = [
            Window::Rectangular,
            Window::Hann,
            Window::Hamming,
            Window::Blackman,
        ][self.window];
        let experiment = if self.recording.is_none() {
            let link = DigitalLink {
                modulation: self.modulation,
                sample_rate: rate,
                samples_per_symbol: 8,
            };
            let channel = Channel {
                snr_db: Some(self.noise),
                frequency_offset_hz: self.offset,
                attenuation_db: self.attenuation,
                echoes: vec![Tap {
                    delay: 3,
                    gain: Sample::new(self.echo, 0.0),
                }],
                seed: 71,
            };
            Some(experiment::digital(link, &channel, 8192, 17)?)
        } else {
            None
        };
        let (samples, symbols) = if let Some(run) = &experiment {
            (&run.observed.iq, &run.symbols)
        } else {
            let iq = &self
                .recording
                .as_ref()
                .context("missing dashboard recording")?
                .iq;
            (iq, iq)
        };
        let transform = view::time_frequency(samples, rate, self.fft, window)?;
        let psd = transform.welch();
        let peak = metrics::peak_frequency(&psd)
            .ok()
            .map_or("unavailable".to_owned(), |v| format!("{v:.1} Hz"));
        let width = metrics::occupied_bandwidth(&psd, 0.99)
            .ok()
            .map_or("unavailable".to_owned(), |v| {
                format!("{:.1} Hz", v.width_hz)
            });
        let waterfall = view::waterfall(&transform);
        if let Content::Heatmap {
            width,
            height,
            cells,
        } = &waterfall.content
        {
            let colors: Vec<_> = cells.iter().flat_map(|color| *color).collect();
            let image = egui::ColorImage::from_rgb([*width, *height], &colors);
            self.texture = Some(context.load_texture("waterfall", image, TextureOptions::LINEAR));
        }
        self.analysis = format!(
            "{} samples   |   {rate:.0} samples/s   |   Peak {peak}   |   99% bandwidth {width}",
            samples.len()
        );
        self.plots = vec![
            view::spectrum_plot(&psd),
            waterfall,
            view::waveform(samples, rate),
            view::constellation(symbols),
        ];
        self.report = experiment.map(|run| run.report);
        Ok(())
    }

    fn update_filter(&mut self) {
        let rate = self.rate();
        let shape = match self.shape {
            0 => Shape::LowPass {
                cutoff_hz: self.edge,
            },
            1 => Shape::HighPass {
                cutoff_hz: self.edge,
            },
            2 => Shape::BandPass {
                low_hz: self.edge,
                high_hz: self.upper,
            },
            _ => Shape::BandStop {
                low_hz: self.edge,
                high_hz: self.upper,
            },
        };
        let response = if self.iir {
            Iir::design(shape, rate).map(|filter| view::response(rate, |f| filter.magnitude(f)))
        } else {
            Fir::design(shape, rate, 129, Window::Hamming)
                .map(|filter| view::response(rate, |f| filter.magnitude(f)))
        };
        self.filter_error = None;
        match response {
            Ok(plot) => self.filter = Some(plot),
            Err(error) => {
                self.filter = None;
                self.filter_error = Some(error.to_string());
            }
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui, context: &egui::Context) {
        ui.heading("Input");
        if self.recording.is_none() {
            egui::ComboBox::from_id_salt("mode")
                .selected_text(match self.modulation {
                    Digital::Bpsk => "BPSK",
                    Digital::Qpsk => "QPSK",
                    Digital::Qam16 => "16-QAM",
                })
                .show_ui(ui, |ui| {
                    for (mode, label) in [
                        (Digital::Bpsk, "BPSK"),
                        (Digital::Qpsk, "QPSK"),
                        (Digital::Qam16, "16-QAM"),
                    ] {
                        ui.selectable_value(&mut self.modulation, mode, label);
                    }
                });
            ui.add(egui::Slider::new(&mut self.noise, 0.0..=45.0).text("AWGN SNR (dB)"));
            ui.add(egui::Slider::new(&mut self.offset, -2500.0..=2500.0).text("Offset (Hz)"));
            ui.add(egui::Slider::new(&mut self.attenuation, 0.0..=30.0).text("Loss (dB)"));
            ui.add(egui::Slider::new(&mut self.echo, 0.0..=0.65).text("Echo gain"));
        } else {
            ui.label("Loaded IQ recording");
            if ui.button("Use simulation").clicked() {
                self.edge = self.edge / self.rate() * RATE;
                self.upper = self.upper / self.rate() * RATE;
                self.recording = None;
                self.refresh(context);
            }
        }
        ui.add_space(16.0);
        ui.heading("Spectral analysis");
        let mut changed = false;
        egui::ComboBox::from_id_salt("fft")
            .selected_text(format!("{} bins", self.fft))
            .show_ui(ui, |ui| {
                for size in [256, 512, 1024, 2048, 4096] {
                    changed |= ui
                        .selectable_value(&mut self.fft, size, format!("{size} bins"))
                        .changed();
                }
            });
        let windows = ["Rectangular", "Hann", "Hamming", "Blackman"];
        egui::ComboBox::from_id_salt("window")
            .selected_text(windows[self.window])
            .show_ui(ui, |ui| {
                for (index, label) in windows.iter().enumerate() {
                    changed |= ui
                        .selectable_value(&mut self.window, index, *label)
                        .changed();
                }
            });
        ui.add_space(8.0);
        if ui
            .button(if self.recording.is_some() {
                "Refresh plots"
            } else {
                "Run simulation"
            })
            .clicked()
            || changed
        {
            self.refresh(context);
        }
        ui.add_space(16.0);
        ui.heading("Filter response");
        let rate = self.rate();
        let mut redesign = ui.checkbox(&mut self.iir, "Use IIR biquad").changed();
        let shapes = ["Low-pass", "High-pass", "Band-pass", "Band-stop"];
        egui::ComboBox::from_id_salt("shape")
            .selected_text(shapes[self.shape])
            .show_ui(ui, |ui| {
                for (index, label) in shapes.iter().enumerate() {
                    redesign |= ui
                        .selectable_value(&mut self.shape, index, *label)
                        .changed();
                }
            });
        let range = (rate / 1000.0)..=(rate * 0.49);
        redesign |= ui
            .add(
                egui::Slider::new(&mut self.edge, range.clone())
                    .logarithmic(true)
                    .text("Cutoff (Hz)"),
            )
            .changed();
        if self.shape >= 2 {
            redesign |= ui
                .add(
                    egui::Slider::new(&mut self.upper, range)
                        .logarithmic(true)
                        .text("Upper (Hz)"),
                )
                .changed();
        }
        if redesign {
            self.update_filter();
            self.tab = 4;
            self.viewport = Viewport::default();
        }
        if let Some(error) = &self.filter_error {
            ui.colored_label(ORANGE, error);
        }
    }
}

impl Dashboard {
    fn render_ui(&mut self, context: &egui::Context) {
        egui::TopBottomPanel::top("tabs").show(context, |ui| {
            ui.add_space(7.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Spectrum").size(23.0).color(BLUE).strong());
                ui.add_space(18.0);
                for (index, label) in PLOT_LABELS.iter().enumerate() {
                    if ui.selectable_label(self.tab == index, *label).clicked() {
                        self.tab = index;
                        self.viewport = Viewport::default();
                    }
                }
            });
            ui.add_space(7.0);
        });
        egui::SidePanel::left("controls")
            .resizable(true)
            .default_width(236.0)
            .show(context, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| self.controls(ui, context));
            });
        egui::CentralPanel::default().show(context, |ui| {
            if let Some(error) = &self.error {
                ui.colored_label(ORANGE, error);
            }
            let plot = if self.tab == 4 {
                self.filter.as_ref()
            } else {
                self.plots.get(self.tab)
            };
            if let Some(plot) = plot {
                ui.horizontal(|ui| {
                    ui.heading(plot.title);
                    if self.tab == 2 {
                        ui.colored_label(BLUE, "I");
                        ui.colored_label(ORANGE, "Q");
                    }
                    if ui.button("Reset view").clicked() {
                        self.viewport = Viewport::default();
                    }
                });
                draw(ui, plot, &mut self.viewport, self.texture.as_ref());
            }
            ui.label(RichText::new(&self.analysis).color(MUTED));
            if let Some(report) = &self.report {
                ui.horizontal_wrapped(|ui| {
                    if let Some(snr) = report.input_snr_db {
                        ui.label(format!("SNR {snr:.2} dB"));
                        ui.separator();
                    }
                    ui.label(format!("EVM {:.2}%", report.symbol_evm_percent));
                    ui.separator();
                    ui.label(format!(
                        "BER {:.3e} ({}/{})",
                        report.bit_errors.rate,
                        report.bit_errors.errors,
                        report.bit_errors.compared
                    ));
                    ui.separator();
                    ui.label(format!(
                        "Offset {:.2} Hz",
                        report.estimated_frequency_offset_hz
                    ));
                });
            }
        });
    }
}

impl eframe::App for Dashboard {
    fn update(&mut self, context: &egui::Context, _frame: &mut eframe::Frame) {
        self.render_ui(context);
    }
}

struct Viewport {
    x: f32,
    y: f32,
    span: f32,
}

impl Default for Viewport {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            span: 1.0,
        }
    }
}

fn draw(
    ui: &mut egui::Ui,
    plot: &PlotData,
    viewport: &mut Viewport,
    texture: Option<&TextureHandle>,
) {
    let height = (ui.available_height() - 66.0).max(240.0);
    let width = ui.available_width();
    let (outer, response) = ui.allocate_exact_size(vec2(width, height), Sense::click_and_drag());
    let mut chart = Rect::from_min_max(outer.min + vec2(78.0, 12.0), outer.max - vec2(16.0, 46.0));
    if matches!(&plot.content, Content::Points(_)) {
        let side = chart.width().min(chart.height());
        chart = Rect::from_center_size(chart.center(), vec2(side, side));
    }
    let painter = ui.painter_at(outer);
    painter.rect_filled(outer, 5.0, PANEL);
    let hover = response.hover_pos().filter(|p| chart.contains(*p));
    if let Some(position) = hover {
        let wheel = ui.input(|i| i.raw_scroll_delta.y);
        let span = (viewport.span * (-0.0025 * wheel).exp()).clamp(0.025, 1.0);
        let anchor = position - chart.min;
        viewport.x += anchor.x / chart.width() * (viewport.span - span);
        viewport.y += anchor.y / chart.height() * (viewport.span - span);
        viewport.span = span;
    }
    if response.dragged() {
        let delta = ui.input(|i| i.pointer.delta());
        viewport.x -= delta.x / chart.width() * viewport.span;
        viewport.y -= delta.y / chart.height() * viewport.span;
    }
    if response.double_clicked() {
        *viewport = Viewport::default();
    }
    viewport.x = viewport.x.clamp(0.0, 1.0 - viewport.span);
    viewport.y = viewport.y.clamp(0.0, 1.0 - viewport.span);
    let clip = painter.with_clip_rect(chart);
    let xy = |x: f64, y: f64| {
        let xn = ((x - plot.x.0) / (plot.x.1 - plot.x.0)) as f32;
        let yn = ((plot.y.1 - y) / (plot.y.1 - plot.y.0)) as f32;
        chart.min
            + vec2(
                (xn - viewport.x) / viewport.span * chart.width(),
                (yn - viewport.y) / viewport.span * chart.height(),
            )
    };
    if matches!(&plot.content, Content::Heatmap { .. }) {
        if let Some(texture) = texture {
            let uv = Rect::from_min_size(
                pos2(viewport.x, viewport.y),
                vec2(viewport.span, viewport.span),
            );
            painter.image(texture.id(), chart, uv, Color32::WHITE);
        }
    }
    for tick in 0..=5 {
        let ratio = tick as f32 / 5.0;
        let x = chart.left() + chart.width() * ratio;
        let y = chart.top() + chart.height() * ratio;
        let x_value =
            plot.x.0 + (plot.x.1 - plot.x.0) * f64::from(viewport.x + viewport.span * ratio);
        let y_value =
            plot.y.1 - (plot.y.1 - plot.y.0) * f64::from(viewport.y + viewport.span * ratio);
        painter.line_segment(
            [pos2(x, chart.top()), pos2(x, chart.bottom())],
            Stroke::new(1.0_f32, GRID),
        );
        painter.line_segment(
            [pos2(chart.left(), y), pos2(chart.right(), y)],
            Stroke::new(1.0_f32, GRID),
        );
        painter.text(
            pos2(x, chart.bottom() + 6.0),
            Align2::CENTER_TOP,
            tick_label(x_value),
            FontId::monospace(11.0),
            MUTED,
        );
        painter.text(
            pos2(chart.left() - 7.0, y),
            Align2::RIGHT_CENTER,
            tick_label(y_value),
            FontId::monospace(11.0),
            MUTED,
        );
    }
    painter.text(
        pos2(chart.center().x, outer.bottom() - 10.0),
        Align2::CENTER_BOTTOM,
        plot.x_label,
        FontId::proportional(13.0),
        INK,
    );
    painter.text(
        outer.left_top() + vec2(9.0, 4.0),
        Align2::LEFT_TOP,
        plot.y_label,
        FontId::proportional(11.0),
        INK,
    );
    match &plot.content {
        Content::Lines(lines) => {
            for (line, color) in lines.iter().zip([BLUE, ORANGE]) {
                let points: Vec<Pos2> = line.iter().map(|&(x, y)| xy(x, y)).collect();
                if points.len() == 1 {
                    clip.circle_filled(points[0], 2.0, color);
                } else {
                    clip.add(egui::Shape::line(points, Stroke::new(1.5_f32, color)));
                }
            }
        }
        Content::Points(points) => {
            for &(x, y) in points {
                let position = xy(x, y);
                if chart.contains(position) {
                    clip.circle_filled(position, 2.2, BLUE.gamma_multiply(0.55));
                }
            }
        }
        Content::Heatmap { .. } => {}
    }
    if let Some(position) = hover {
        let relative = position - chart.min;
        let x = plot.x.0
            + (plot.x.1 - plot.x.0)
                * f64::from(viewport.x + viewport.span * relative.x / chart.width());
        let y = plot.y.1
            - (plot.y.1 - plot.y.0)
                * f64::from(viewport.y + viewport.span * relative.y / chart.height());
        clip.line_segment(
            [
                pos2(position.x, chart.top()),
                pos2(position.x, chart.bottom()),
            ],
            Stroke::new(1.0_f32, MUTED),
        );
        clip.line_segment(
            [
                pos2(chart.left(), position.y),
                pos2(chart.right(), position.y),
            ],
            Stroke::new(1.0_f32, MUTED),
        );
        painter.text(
            outer.right_top() - vec2(18.0, -16.0),
            Align2::RIGHT_TOP,
            format!("{}  /  {}", tick_label(x), tick_label(y)),
            FontId::monospace(12.0),
            INK,
        );
    }
}

fn tick_label(value: f64) -> String {
    if value.abs() >= 1000.0 {
        format!("{:.2}k", value / 1000.0)
    } else if value.abs() >= 10.0 {
        format!("{value:.1}")
    } else if value != 0.0 && value.abs() < 0.01 {
        format!("{value:.1e}")
    } else {
        format!("{value:.2}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_dashboard_plots_generate_draw_commands_without_a_native_display() {
        let context = egui::Context::default();
        let mut dashboard = Dashboard::new(None);
        dashboard.refresh(&context);
        assert!(dashboard.error.is_none());
        assert_eq!(dashboard.report.as_ref().unwrap().bit_errors.errors, 0);
        for tab in 0..PLOT_LABELS.len() {
            dashboard.tab = tab;
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0))),
                ..Default::default()
            };
            let output = context.run(input, |context| dashboard.render_ui(context));
            assert!(output.shapes.len() > 15);
        }
    }
}
