use crate::metrics::sample_power;
use crate::{require, validate_rate, validate_samples, Error, Result, Sample};
use ndarray::Array2;
use num_complex::Complex64;
use rayon::prelude::*;
use rustfft::{Fft, FftPlanner};
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;
use std::sync::Arc;

pub const MAX_FFT: usize = 1 << 18;
pub const MAX_SPECTROGRAM_CELLS: usize = 1 << 22;

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub enum Window {
    Rectangular,
    #[default]
    Hann,
    Hamming,
    Blackman,
}

impl Window {
    pub fn coefficients(self, len: usize) -> Result<Vec<f32>> {
        require((1..=MAX_FFT).contains(&len), "invalid window length")?;
        Ok((0..len).map(|index| self.at(index, len)).collect())
    }

    pub(crate) fn at(self, index: usize, len: usize) -> f32 {
        if len <= 2 {
            return 1.0;
        }
        let angle = TAU * index as f64 / (len - 1) as f64;
        match self {
            Self::Rectangular => 1.0,
            Self::Hann => (0.5 - 0.5 * angle.cos()) as f32,
            Self::Hamming => (0.54 - 0.46 * angle.cos()) as f32,
            Self::Blackman => (0.42 - 0.5 * angle.cos() + 0.08 * (2.0 * angle).cos()) as f32,
        }
    }
}

pub struct Transform {
    size: usize,
    forward: Arc<dyn Fft<f32>>,
    inverse: Arc<dyn Fft<f32>>,
}

impl Transform {
    pub fn new(size: usize) -> Result<Self> {
        require((1..=MAX_FFT).contains(&size), "invalid FFT length")?;
        let mut planner = FftPlanner::new();
        Ok(Self {
            size,
            forward: planner.plan_fft_forward(size),
            inverse: planner.plan_fft_inverse(size),
        })
    }

    pub fn fft(&self, input: &[Sample]) -> Result<Vec<Sample>> {
        self.run(input, false)
    }

    pub fn ifft(&self, input: &[Sample]) -> Result<Vec<Sample>> {
        self.run(input, true)
    }

    fn run(&self, input: &[Sample], inverse: bool) -> Result<Vec<Sample>> {
        require(
            input.len() == self.size,
            "FFT input length differs from plan",
        )?;
        validate_samples(input)?;
        let mut values = input.to_vec();
        if inverse {
            self.inverse.process(&mut values);
            values.iter_mut().for_each(|x| *x /= self.size as f32);
        } else {
            self.forward.process(&mut values);
        }
        validate_samples(&values)?;
        Ok(values)
    }
}

pub fn dft(input: &[Sample], inverse: bool) -> Result<Vec<Sample>> {
    require(input.len() <= 4096, "reference DFT length exceeds 4096")?;
    validate_samples(input)?;
    let sign = if inverse { 1.0 } else { -1.0 };
    let normalizer = if inverse { input.len() as f64 } else { 1.0 };
    let values: Vec<_> = (0..input.len())
        .map(|bin| {
            let angle = sign * TAU * bin as f64 / input.len() as f64;
            let value = input
                .iter()
                .enumerate()
                .map(|(index, value)| {
                    Complex64::new(f64::from(value.re), f64::from(value.im))
                        * Complex64::from_polar(1.0, angle * index as f64)
                })
                .sum::<Complex64>()
                / normalizer;
            Sample::new(value.re as f32, value.im as f32)
        })
        .collect();
    validate_samples(&values)?;
    Ok(values)
}

pub struct Stft {
    bins: Array2<Sample>,
    window_energy: f64,
    sample_rate: f32,
    frame_starts: Vec<usize>,
}

impl Stft {
    pub fn bins(&self) -> &Array2<Sample> {
        &self.bins
    }

    pub fn frame_starts(&self) -> &[usize] {
        &self.frame_starts
    }

    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    pub fn spectrogram(&self) -> Array2<f64> {
        let size = self.bins.ncols();
        let scale = f64::from(self.sample_rate) * self.window_energy;
        Array2::from_shape_fn(self.bins.dim(), |(row, bin)| {
            sample_power(&self.bins[(row, (bin + size.div_ceil(2)) % size)]) / scale
        })
    }

    pub fn welch(&self) -> Spectrum {
        let size = self.bins.ncols();
        let scale = f64::from(self.sample_rate) * self.window_energy * self.bins.nrows() as f64;
        let mut power = vec![0.0; size];
        for frame in self.bins.rows() {
            for (total, value) in power.iter_mut().zip(&frame) {
                *total += sample_power(value);
            }
        }
        power.rotate_left(size.div_ceil(2));
        power.iter_mut().for_each(|value| *value /= scale);
        Spectrum {
            sample_rate: self.sample_rate,
            power,
        }
    }
}

pub struct Spectrum {
    pub sample_rate: f32,
    pub power: Vec<f64>,
}

impl Spectrum {
    pub fn frequency(&self, bin: usize) -> f64 {
        bin_frequency(self.sample_rate, self.power.len(), bin)
    }
}

pub fn bin_frequency(sample_rate: f32, bins: usize, bin: usize) -> f64 {
    (bin as f64 - (bins / 2) as f64) * (f64::from(sample_rate) / bins as f64)
}

pub fn stft(
    samples: &[Sample],
    sample_rate: f32,
    size: usize,
    hop: usize,
    window: Window,
    max_frames: usize,
) -> Result<Stft> {
    validate_rate(sample_rate)?;
    validate_samples(samples)?;
    require((1..=MAX_FFT).contains(&size), "invalid STFT length")?;
    require(
        (1..=size).contains(&hop),
        "hop must be between 1 and FFT length",
    )?;
    require(max_frames > 0, "frame limit must be positive")?;
    let available = 1 + samples.len().saturating_sub(size) / hop;
    let rows = available.min(max_frames);
    require(
        rows <= MAX_SPECTROGRAM_CELLS / size,
        "STFT exceeds cell budget; reduce FFT size or frame count",
    )?;
    let weights = window.coefficients(size.min(samples.len()))?;
    let window_energy = weights.iter().map(|&w| f64::from(w).powi(2)).sum();
    let frame_starts: Vec<_> = (0..rows)
        .map(|row| {
            if rows == 1 {
                0
            } else {
                (row as u64 * (available - 1) as u64 / (rows - 1) as u64) as usize * hop
            }
        })
        .collect();
    let fft = FftPlanner::new().plan_fft_forward(size);
    let mut output = vec![Sample::default(); rows * size];
    let process = |row: usize, frame: &mut [Sample], scratch: &mut [Sample]| {
        let start = frame_starts[row];
        for (bin, weight) in weights.iter().enumerate() {
            frame[bin] = samples.get(start + bin).copied().unwrap_or_default() * weight;
        }
        fft.process_with_scratch(frame, scratch);
    };
    let scratch_len = fft.get_inplace_scratch_len();
    if rows >= 8 && rows * size >= 32_768 {
        output
            .par_chunks_mut(size)
            .with_min_len(rows.div_ceil(4))
            .enumerate()
            .for_each_init(
                || vec![Sample::default(); scratch_len],
                |scratch, (row, frame)| process(row, frame, scratch),
            );
    } else {
        let mut scratch = vec![Sample::default(); scratch_len];
        for (row, frame) in output.chunks_mut(size).enumerate() {
            process(row, frame, &mut scratch);
        }
    }
    require(
        output.iter().all(|x| x.re.is_finite() && x.im.is_finite()),
        "STFT overflow",
    )?;
    let bins = Array2::from_shape_vec((rows, size), output)
        .map_err(|_| Error::Invalid("invalid STFT matrix dimensions"))?;
    Ok(Stft {
        bins,
        window_energy,
        sample_rate,
        frame_starts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn common_windows_are_symmetric_and_have_expected_centers() {
        for kind in [
            Window::Rectangular,
            Window::Hann,
            Window::Hamming,
            Window::Blackman,
        ] {
            let values = kind.coefficients(65).unwrap();
            assert!((values[32] - 1.0).abs() < 1e-7);
            for (a, b) in values.iter().zip(values.iter().rev()) {
                assert!((a - b).abs() < 1e-7);
            }
        }
        assert_eq!(Window::Hann.coefficients(2).unwrap(), [1.0, 1.0]);
    }

    #[test]
    fn transform_of_impulse_is_flat_and_padding_has_expected_energy() {
        let impulse = [Sample::new(1.0, 0.0)];
        let result = stft(&impulse, 32.0, 8, 4, Window::Hann, 2).unwrap();
        assert_eq!(result.bins().shape(), [1, 8]);
        assert!(result.bins().iter().all(|&value| value == impulse[0]));
        assert!(result
            .welch()
            .power
            .iter()
            .all(|&power| power == 1.0 / 32.0));
    }
}
