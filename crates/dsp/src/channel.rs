use crate::signal::{phasor, NoiseRng};
use crate::{require, validate_rate, validate_samples, Result, Sample};
use std::f64::consts::TAU;

#[derive(Clone, Copy, Debug)]
pub struct Tap {
    pub delay: usize,
    pub gain: Sample,
}

#[derive(Clone, Debug, Default)]
pub struct Channel {
    pub snr_db: Option<f32>,
    pub frequency_offset_hz: f32,
    pub attenuation_db: f32,
    pub echoes: Vec<Tap>,
    pub seed: u64,
}

pub struct Observation {
    pub iq: Vec<Sample>,
    pub clean: Vec<Sample>,
}

impl Channel {
    pub fn apply(&self, samples: &[Sample], rate: f32) -> Result<Observation> {
        validate_samples(samples)?;
        validate_rate(rate)?;
        require(
            self.frequency_offset_hz.is_finite() && self.frequency_offset_hz.abs() < rate / 2.0,
            "frequency offset must lie inside Nyquist",
        )?;
        require(
            (0.0..=200.0).contains(&self.attenuation_db),
            "attenuation must be between 0 and 200 dB",
        )?;
        require(
            self.snr_db
                .is_none_or(|snr| (-100.0..=150.0).contains(&snr)),
            "AWGN SNR must be between -100 and 150 dB",
        )?;
        require(
            self.echoes.len() <= 32
                && self.echoes.iter().all(|tap| {
                    tap.delay < samples.len() && tap.gain.re.is_finite() && tap.gain.im.is_finite()
                }),
            "channel requires at most 32 finite taps with delays inside the capture",
        )?;
        let step = TAU * f64::from(self.frequency_offset_hz) / f64::from(rate);
        let gain = 10_f32.powf(-self.attenuation_db / 20.0);
        let clean: Vec<_> = samples
            .iter()
            .enumerate()
            .map(|(index, input)| {
                let echoes: Sample = self
                    .echoes
                    .iter()
                    .filter_map(|tap| {
                        index
                            .checked_sub(tap.delay)
                            .map(|delay| samples[delay] * tap.gain)
                    })
                    .sum();
                (input + echoes) * gain * phasor(step * index as f64)
            })
            .collect();
        validate_samples(&clean)?;
        let mut rng = NoiseRng::new(self.seed);
        let iq = match self.snr_db {
            Some(snr) => {
                let power = clean.iter().map(crate::metrics::sample_power).sum::<f64>()
                    / clean.len() as f64;
                let noise_rms = (power * 10_f64.powf(-f64::from(snr) / 10.0)).sqrt() as f32;
                clean
                    .iter()
                    .map(|value| value + rng.gaussian_iq() * noise_rms)
                    .collect()
            }
            None => clean.clone(),
        };
        validate_samples(&iq)?;
        Ok(Observation { iq, clean })
    }
}
