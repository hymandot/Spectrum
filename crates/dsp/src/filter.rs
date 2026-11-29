use crate::spectral::Window;
use crate::{require, validate_rate, validate_samples, Result, Sample};
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum Shape {
    LowPass { cutoff_hz: f32 },
    HighPass { cutoff_hz: f32 },
    BandPass { low_hz: f32, high_hz: f32 },
    BandStop { low_hz: f32, high_hz: f32 },
}

impl Shape {
    fn normalized(self, rate: f32) -> Result<(f64, f64)> {
        validate_rate(rate)?;
        let (low, high) = match self {
            Self::LowPass { cutoff_hz } | Self::HighPass { cutoff_hz } => (cutoff_hz, cutoff_hz),
            Self::BandPass { low_hz, high_hz } | Self::BandStop { low_hz, high_hz } => {
                require(low_hz < high_hz, "band edges must be strictly ordered")?;
                (low_hz, high_hz)
            }
        };
        require(
            low > 0.0 && high < rate / 2.0,
            "filter edges must lie strictly between DC and Nyquist",
        )?;
        Ok((
            f64::from(low) / f64::from(rate),
            f64::from(high) / f64::from(rate),
        ))
    }
}

pub struct Fir {
    taps: Vec<f32>,
    state: Vec<Sample>,
    cursor: usize,
}

impl Fir {
    pub fn design(shape: Shape, rate: f32, taps: usize, window: Window) -> Result<Self> {
        require(
            (3..=4095).contains(&taps) && taps % 2 == 1,
            "FIR length must be odd and between 3 and 4095",
        )?;
        let (low, high) = shape.normalized(rate)?;
        let center = taps / 2;
        let ideal_lowpass = |frequency: f64, offset: f64| {
            if offset == 0.0 {
                2.0 * frequency
            } else {
                (TAU * frequency * offset).sin() / (PI * offset)
            }
        };
        let mut coefficients: Vec<_> = (0..taps)
            .map(|index| {
                let offset = index as f64 - center as f64;
                let delta = f64::from(u8::from(index == center));
                let lo = ideal_lowpass(low, offset);
                let hi = ideal_lowpass(high, offset);
                let ideal = match shape {
                    Shape::LowPass { .. } => lo,
                    Shape::HighPass { .. } => delta - lo,
                    Shape::BandPass { .. } => hi - lo,
                    Shape::BandStop { .. } => delta - hi + lo,
                };
                ideal * f64::from(window.at(index, taps))
            })
            .collect();
        let reference = match shape {
            Shape::HighPass { .. } => 0.5,
            Shape::BandPass { .. } => (low + high) / 2.0,
            _ => 0.0,
        };
        let gain: f64 = coefficients
            .iter()
            .enumerate()
            .map(|(i, tap)| tap * (TAU * reference * (i as f64 - center as f64)).cos())
            .sum();
        require(gain.abs() > 1e-10, "FIR passband cannot be normalized")?;
        coefficients.iter_mut().for_each(|tap| *tap /= gain);
        Ok(Self {
            taps: coefficients.into_iter().map(|tap| tap as f32).collect(),
            state: vec![Sample::default(); taps],
            cursor: 0,
        })
    }

    pub fn coefficients(&self) -> &[f32] {
        &self.taps
    }

    pub fn reset(&mut self) {
        self.state.fill(Sample::default());
        self.cursor = 0;
    }

    pub fn process(&mut self, samples: &mut [Sample]) -> Result<()> {
        validate_samples(samples)?;
        for sample in samples {
            self.state[self.cursor] = *sample;
            let (older, newer) = self.state.split_at(self.cursor + 1);
            *sample = self
                .taps
                .iter()
                .zip(older.iter().rev().chain(newer.iter().rev()))
                .map(|(tap, x)| x * *tap)
                .sum();
            self.cursor = (self.cursor + 1) % self.taps.len();
        }
        Ok(())
    }

    pub fn magnitude(&self, cycles_per_sample: f64) -> f64 {
        response(self.taps.iter().copied().map(f64::from), cycles_per_sample).norm()
    }
}

pub struct Iir {
    b: [f64; 3],
    a: [f64; 3],
    state: [num_complex::Complex64; 2],
}

impl Iir {
    pub fn design(shape: Shape, rate: f32) -> Result<Self> {
        let (low, high) = shape.normalized(rate)?;
        let warped_low = (PI * low).tan();
        let warped_high = (PI * high).tan();
        let band = matches!(shape, Shape::BandPass { .. } | Shape::BandStop { .. });
        let center = if band {
            (warped_low * warped_high).sqrt()
        } else {
            warped_low
        };
        let damping = if band {
            warped_high - warped_low
        } else {
            std::f64::consts::SQRT_2 * center
        };
        let square = center * center;
        let a = [
            1.0 + damping + square,
            2.0 * (square - 1.0),
            1.0 - damping + square,
        ];
        let b = match shape {
            Shape::LowPass { .. } => [square, 2.0 * square, square],
            Shape::HighPass { .. } => [1.0, -2.0, 1.0],
            Shape::BandPass { .. } => [damping, 0.0, -damping],
            Shape::BandStop { .. } => [1.0 + square, 2.0 * (square - 1.0), 1.0 + square],
        };
        let a0 = a[0];
        let a = a.map(|value| value / a0);
        require(
            a[2].abs() < 1.0 && 1.0 + a[1] + a[2] > 0.0 && 1.0 - a[1] + a[2] > 0.0,
            "IIR edges are too close to a numerical stability limit",
        )?;
        Ok(Self {
            b: b.map(|value| value / a0),
            a,
            state: Default::default(),
        })
    }

    pub fn reset(&mut self) {
        self.state = Default::default();
    }

    pub fn process(&mut self, samples: &mut [Sample]) -> Result<()> {
        validate_samples(samples)?;
        for sample in samples {
            let input = num_complex::Complex64::new(f64::from(sample.re), f64::from(sample.im));
            let output = input * self.b[0] + self.state[0];
            self.state[0] = input * self.b[1] - output * self.a[1] + self.state[1];
            self.state[1] = input * self.b[2] - output * self.a[2];
            *sample = Sample::new(output.re as f32, output.im as f32);
        }
        Ok(())
    }

    pub fn magnitude(&self, cycles_per_sample: f64) -> f64 {
        (response(self.b, cycles_per_sample) / response(self.a, cycles_per_sample)).norm()
    }
}

fn response(coefficients: impl IntoIterator<Item = f64>, frequency: f64) -> num_complex::Complex64 {
    coefficients
        .into_iter()
        .enumerate()
        .map(|(i, coefficient)| {
            num_complex::Complex64::from_polar(coefficient, -TAU * frequency * i as f64)
        })
        .sum()
}
