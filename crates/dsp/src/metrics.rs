use crate::spectral::Spectrum;
use crate::{require, validate_rate, validate_samples, Result, Sample};
use serde::Serialize;
use std::f64::consts::TAU;

pub(crate) fn sample_power(x: &Sample) -> f64 {
    f64::from(x.re).powi(2) + f64::from(x.im).powi(2)
}

fn error_power(reference: &[Sample], measured: &[Sample]) -> Result<(f64, f64)> {
    require(
        reference.len() == measured.len(),
        "reference and measurement lengths differ",
    )?;
    validate_samples(reference)?;
    validate_samples(measured)?;
    let signal = reference.iter().map(sample_power).sum();
    let error = reference
        .iter()
        .zip(measured)
        .map(|(x, y)| {
            (f64::from(x.re) - f64::from(y.re)).powi(2)
                + (f64::from(x.im) - f64::from(y.im)).powi(2)
        })
        .sum();
    require(signal > 0.0, "reference has no signal power")?;
    Ok((signal, error))
}

pub fn snr_db(reference: &[Sample], measured: &[Sample]) -> Result<f64> {
    let (signal, error) = error_power(reference, measured)?;
    Ok(10.0 * (signal / error).log10())
}

pub fn evm_percent(reference: &[Sample], measured: &[Sample]) -> Result<f64> {
    let (signal, error) = error_power(reference, measured)?;
    Ok(100.0 * (error / signal).sqrt())
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct BitErrors {
    pub compared: usize,
    pub errors: usize,
    pub rate: f64,
}

pub fn bit_errors(reference: &[u8], measured: &[u8]) -> Result<BitErrors> {
    require(
        !reference.is_empty() && reference.len() == measured.len(),
        "bit reference and measurement lengths must agree and be nonempty",
    )?;
    require(
        reference.iter().chain(measured).all(|&value| value <= 1),
        "bit streams must contain zeros and ones",
    )?;
    let compared = reference.len();
    let errors = reference
        .iter()
        .zip(measured)
        .filter(|(a, b)| a != b)
        .count();
    Ok(BitErrors {
        compared,
        errors,
        rate: errors as f64 / compared as f64,
    })
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Bandwidth {
    pub lower_hz: f64,
    pub upper_hz: f64,
    pub width_hz: f64,
}

pub fn occupied_bandwidth(spectrum: &Spectrum, fraction: f64) -> Result<Bandwidth> {
    validate_rate(spectrum.sample_rate)?;
    require(
        fraction > 0.0 && fraction <= 1.0,
        "occupied fraction must lie in (0, 1]",
    )?;
    let count = spectrum.power.len();
    let total: f64 = spectrum.power.iter().sum();
    require(
        total.is_finite() && total > 0.0 && spectrum.power.iter().all(|&p| p >= 0.0),
        "PSD must contain finite nonnegative energy",
    )?;
    let bin_width = f64::from(spectrum.sample_rate) / count as f64;
    let edge = |fraction: f64| {
        let target = total * fraction;
        let mut accumulated = 0.0;
        for (bin, &power) in spectrum.power.iter().enumerate() {
            if power > 0.0 && accumulated + power >= target {
                let within = ((target - accumulated) / power).clamp(0.0, 1.0);
                return (bin as f64 - (count / 2) as f64 + within - 0.5) * bin_width;
            }
            accumulated += power;
        }
        (count as f64 - (count / 2) as f64 - 0.5) * bin_width
    };
    let tail = (1.0 - fraction) / 2.0;
    let lower_hz = edge(tail);
    let upper_hz = edge(1.0 - tail);
    Ok(Bandwidth {
        lower_hz,
        upper_hz,
        width_hz: upper_hz - lower_hz,
    })
}

pub fn peak_frequency(spectrum: &Spectrum) -> Result<f64> {
    validate_rate(spectrum.sample_rate)?;
    let power = &spectrum.power;
    require(
        power.iter().all(|x| x.is_finite() && *x >= 0.0),
        "PSD contains invalid values",
    )?;
    let peak = power
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .filter(|(_, p)| **p > 0.0);
    let (bin, &middle) = peak.ok_or(crate::Error::Invalid("PSD has no peak energy"))?;
    let mut offset = 0.0;
    if bin > 0 && bin + 1 < power.len() {
        let log = |x: f64| x.max(f64::MIN_POSITIVE).ln();
        let left = log(power[bin - 1]);
        let center = log(middle);
        let right = log(power[bin + 1]);
        let curvature = left - 2.0 * center + right;
        if curvature < 0.0 {
            offset = (0.5 * (left - right) / curvature).clamp(-0.5, 0.5);
        }
    }
    Ok(spectrum.frequency(bin) + offset * f64::from(spectrum.sample_rate) / power.len() as f64)
}

pub fn tone_frequency(iq: &[Sample], rate: f32) -> Result<f64> {
    validate_rate(rate)?;
    validate_samples(iq)?;
    require(
        iq.len() >= 2,
        "frequency estimator needs two or more samples",
    )?;
    let correlation: num_complex::Complex64 = iq
        .windows(2)
        .map(|pair| {
            let convert = |x: Sample| num_complex::Complex64::new(f64::from(x.re), f64::from(x.im));
            convert(pair[1]) * convert(pair[0]).conj()
        })
        .sum();
    require(
        correlation.norm() > 0.0,
        "capture has no lag-one correlation",
    )?;
    Ok(correlation.arg() * f64::from(rate) / TAU)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Classification {
    Am,
    Fm,
    Bpsk,
    Qpsk,
    Qam16,
    Unknown,
}

pub fn classify(iq: &[Sample]) -> Result<Classification> {
    validate_samples(iq)?;
    if iq.len() < 32 {
        return Ok(Classification::Unknown);
    }
    let to_complex = |x: &Sample| num_complex::Complex64::new(f64::from(x.re), f64::from(x.im));
    let count = iq.len() as f64;
    let power = iq.iter().map(sample_power).sum::<f64>() / count;
    if power == 0.0 {
        return Ok(Classification::Unknown);
    }
    let scale = power.sqrt().recip();
    let mut mean = num_complex::Complex64::default();
    let mut radial = 0.0;
    let mut second = num_complex::Complex64::default();
    let mut fourth = num_complex::Complex64::default();
    let mut lag = num_complex::Complex64::default();
    let mut lag_weight = 0.0;
    let mut previous = num_complex::Complex64::default();
    for x in iq {
        let normalized = to_complex(x) * scale;
        let square = normalized * normalized;
        mean += normalized;
        radial += (normalized.norm_sqr() - 1.0).powi(2);
        second += square;
        fourth += square * square;
        let cross = normalized * previous.conj();
        lag += cross;
        lag_weight += cross.norm();
        previous = normalized;
    }
    let coherent = mean.norm() / count;
    let radial = (radial / count).sqrt();
    let second = second.norm() / count;
    let fourth = fourth.norm() / count;
    let lag_coherence = lag.norm() / lag_weight.max(f64::MIN_POSITIVE);
    if radial < 0.04 && lag_coherence > 0.99995 {
        return Ok(Classification::Unknown);
    }
    if radial > 0.12 && lag_coherence > 0.97 {
        let step = lag.arg();
        let carrier: num_complex::Complex64 = iq
            .iter()
            .enumerate()
            .map(|(index, x)| {
                to_complex(x) * num_complex::Complex64::from_polar(scale, -step * index as f64)
            })
            .sum();
        if carrier.norm() / count > 0.68 {
            return Ok(Classification::Am);
        }
    }
    if coherent < 0.5 && radial < 0.35 && second > 0.72 {
        return Ok(Classification::Bpsk);
    }
    if coherent < 0.5 && radial < 0.35 && fourth > 0.70 {
        return Ok(Classification::Qpsk);
    }
    if coherent < 0.5 && (0.35..0.78).contains(&radial) && second < 0.4 && fourth > 0.35 {
        return Ok(Classification::Qam16);
    }
    if radial < 0.22 {
        let increments = iq.windows(2).map(|pair| {
            let cross = to_complex(&pair[1]) * to_complex(&pair[0]).conj();
            cross / cross.norm().max(f64::MIN_POSITIVE)
        });
        let adjacent = increments.clone().zip(increments.skip(1));
        let smoothness = adjacent.map(|(a, b)| (a - b).norm_sqr()).sum::<f64>() / (count - 2.0);
        if lag_coherence <= 0.99995 && smoothness < 0.16 {
            return Ok(Classification::Fm);
        }
    }
    Ok(Classification::Unknown)
}
