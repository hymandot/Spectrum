use crate::{require, validate_count, validate_rate, Error, Result, Sample};
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum Signal {
    Tone { frequency_hz: f32 },
    Chirp { start_hz: f32, end_hz: f32 },
    Impulse,
    Noise { seed: u64 },
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SignalConfig {
    pub sample_rate: f32,
    pub count: usize,
    pub amplitude: f32,
    pub phase_rad: f32,
    pub signal: Signal,
}

impl SignalConfig {
    pub fn generate(self) -> Result<Vec<Sample>> {
        validate_rate(self.sample_rate)?;
        validate_count(self.count)?;
        require(
            self.amplitude.is_finite() && self.amplitude >= 0.0 && self.phase_rad.is_finite(),
            "invalid signal amplitude or phase",
        )?;
        let validate_frequency = |f: f32| {
            require(
                f.is_finite() && f.abs() < self.sample_rate / 2.0,
                "signal frequency must lie inside Nyquist",
            )
        };
        match self.signal {
            Signal::Tone { frequency_hz } => validate_frequency(frequency_hz)?,
            Signal::Chirp { start_hz, end_hz } => {
                validate_frequency(start_hz)?;
                validate_frequency(end_hz)?;
            }
            _ => {}
        }
        let mut rng = NoiseRng::new(match self.signal {
            Signal::Noise { seed } => seed,
            _ => 0,
        });
        let duration = self.count.saturating_sub(1).max(1) as f64 / f64::from(self.sample_rate);
        let phase = f64::from(self.phase_rad);
        let samples: Vec<_> = (0..self.count)
            .map(|index| {
                let time = index as f64 / f64::from(self.sample_rate);
                (match self.signal {
                    Signal::Tone { frequency_hz } => {
                        phasor(phase + TAU * f64::from(frequency_hz) * time)
                    }
                    Signal::Chirp { start_hz, end_hz } => {
                        let slope = (f64::from(end_hz) - f64::from(start_hz)) / duration;
                        phasor(phase + TAU * time * (f64::from(start_hz) + slope * time / 2.0))
                    }
                    Signal::Impulse if index == 0 => phasor(phase),
                    Signal::Impulse => Sample::default(),
                    Signal::Noise { .. } => rng.gaussian_iq() * phasor(phase),
                }) * self.amplitude
            })
            .collect();
        if samples
            .iter()
            .any(|x| !x.re.is_finite() || !x.im.is_finite())
        {
            return Err(Error::Invalid("signal amplitude overflow"));
        }
        Ok(samples)
    }
}

pub(crate) fn phasor(radians: f64) -> Sample {
    let (sin, cos) = radians.sin_cos();
    Sample::new(cos as f32, sin as f32)
}

pub(crate) struct NoiseRng(u64);

impl NoiseRng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut word = self.0;
        word = (word ^ (word >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        word = (word ^ (word >> 27)).wrapping_mul(0x94d049bb133111eb);
        word ^ (word >> 31)
    }

    fn uniform(&mut self) -> f64 {
        ((self.next() >> 12) as f64 + 0.5) / (1_u64 << 52) as f64
    }

    pub(crate) fn gaussian_iq(&mut self) -> Sample {
        let radius = (-self.uniform().ln()).sqrt() as f32;
        phasor(TAU * self.uniform()) * radius
    }
}

pub fn random_bits(count: usize, seed: u64) -> Result<Vec<u8>> {
    validate_count(count)?;
    let mut rng = NoiseRng::new(seed);
    Ok((0..count).map(|_| (rng.next() & 1) as u8).collect())
}
