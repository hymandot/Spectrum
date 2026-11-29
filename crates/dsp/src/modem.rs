use crate::signal::{phasor, random_bits};
use crate::{
    require, validate_count, validate_rate, validate_samples, Error, Result, Sample, MAX_SAMPLES,
};
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Digital {
    Bpsk,
    Qpsk,
    Qam16,
}

impl Digital {
    pub fn bits_per_symbol(self) -> usize {
        match self {
            Self::Bpsk => 1,
            Self::Qpsk => 2,
            Self::Qam16 => 4,
        }
    }

    pub fn map(self, bits: &[u8]) -> Result<Vec<Sample>> {
        validate_count(bits.len())?;
        let width = self.bits_per_symbol();
        require(
            bits.len().is_multiple_of(width) && bits.iter().all(|&bit| bit <= 1),
            "invalid bit stream for modulation",
        )?;
        Ok(bits
            .chunks_exact(width)
            .map(|chunk| self.symbol(chunk))
            .collect())
    }

    fn symbol(self, bits: &[u8]) -> Sample {
        let sign = |bit: u8| 1.0 - 2.0 * f32::from(bit);
        let axis = |outer: u8, inner: u8| sign(outer) * (3.0 - 2.0 * f32::from(inner));
        match self {
            Self::Bpsk => Sample::new(sign(bits[0]), 0.0),
            Self::Qpsk => {
                Sample::new(sign(bits[0]), sign(bits[1])) * std::f32::consts::FRAC_1_SQRT_2
            }
            Self::Qam16 => {
                Sample::new(axis(bits[0], bits[1]), axis(bits[2], bits[3])) / 10_f32.sqrt()
            }
        }
    }

    pub fn slice(self, symbols: &[Sample]) -> Result<Vec<u8>> {
        validate_samples(symbols)?;
        let width = self.bits_per_symbol();
        require(
            symbols.len() <= MAX_SAMPLES / width,
            "decoded bit stream exceeds the bit budget",
        )?;
        let mut bits = Vec::with_capacity(symbols.len() * width);
        for &value in symbols {
            bits.extend_from_slice(&self.decide(value)[..width]);
        }
        Ok(bits)
    }

    fn decide(self, value: Sample) -> [u8; 4] {
        let i = u8::from(value.re < 0.0);
        let q = u8::from(value.im < 0.0);
        match self {
            Self::Bpsk => [i, 0, 0, 0],
            Self::Qpsk => [i, q, 0, 0],
            Self::Qam16 => {
                let threshold = 2.0 / 10_f32.sqrt();
                [
                    i,
                    u8::from(value.re.abs() < threshold),
                    q,
                    u8::from(value.im.abs() < threshold),
                ]
            }
        }
    }
}

pub const PILOT_SYMBOLS: usize = 128;

#[derive(Clone, Copy, Debug)]
pub struct DigitalLink {
    pub modulation: Digital,
    pub samples_per_symbol: usize,
    pub sample_rate: f32,
}

pub struct Transmitted {
    pub iq: Vec<Sample>,
    pub payload_symbols: Vec<Sample>,
}

pub struct Received {
    pub bits: Vec<u8>,
    pub symbols: Vec<Sample>,
    pub frequency_offset_hz: f32,
    pub gain: Sample,
}

impl DigitalLink {
    fn pilot(self) -> Result<Vec<Sample>> {
        validate_rate(self.sample_rate)?;
        require(
            (2..=256).contains(&self.samples_per_symbol),
            "samples per symbol must be between 2 and 256",
        )?;
        self.modulation.map(&random_bits(
            PILOT_SYMBOLS * self.modulation.bits_per_symbol(),
            0x50494c4f54,
        )?)
    }

    pub fn transmit(self, bits: &[u8]) -> Result<Transmitted> {
        let pilot = self.pilot()?;
        validate_count(bits.len())?;
        let width = self.modulation.bits_per_symbol();
        let count = (PILOT_SYMBOLS + bits.len() / width) * self.samples_per_symbol;
        validate_count(count)?;
        let payload_symbols = self.modulation.map(bits)?;
        let mut iq = Vec::with_capacity(count);
        for symbol in pilot.iter().chain(&payload_symbols) {
            iq.resize(iq.len() + self.samples_per_symbol, *symbol);
        }
        Ok(Transmitted {
            iq,
            payload_symbols,
        })
    }

    pub fn receive(self, iq: &[Sample]) -> Result<Received> {
        let pilot = self.pilot()?;
        validate_samples(iq)?;
        let sps = self.samples_per_symbol;
        let pilot_len = pilot.len() * sps;
        require(
            iq.len() > pilot_len && iq.len().is_multiple_of(sps),
            "capture must contain a complete pilot and whole payload symbols",
        )?;
        let despread: Vec<_> = iq[..pilot_len]
            .iter()
            .enumerate()
            .map(|(n, sample)| sample * pilot[n / sps].conj() / pilot[n / sps].norm_sqr())
            .collect();
        let mut step = 0.0;
        let mut lag = 1;
        while lag <= pilot_len / 2 {
            let correlation: Sample = despread[lag..]
                .iter()
                .zip(&despread)
                .map(|(late, early)| late * early.conj())
                .sum();
            let residual = f64::from((correlation * phasor(-step * lag as f64)).arg());
            step += residual / lag as f64;
            lag *= 2;
        }
        let step = (step + TAU / 2.0).rem_euclid(TAU) - TAU / 2.0;
        let gain: Sample = despread
            .iter()
            .enumerate()
            .map(|(n, x)| x * phasor(-step * n as f64))
            .sum::<Sample>()
            / pilot_len as f32;
        require(
            gain.norm_sqr().is_finite() && gain.norm() > 1e-12,
            "pilot gain is too small to recover symbols",
        )?;
        let mut phase = 0.0;
        let mut phase_step = 0.0;
        let symbols: Vec<_> = iq[pilot_len..]
            .chunks_exact(sps)
            .enumerate()
            .map(|(symbol, chunk)| {
                let start = pilot_len + symbol * sps;
                let corrected = chunk
                    .iter()
                    .enumerate()
                    .map(|(n, x)| x * phasor(-step * (start + n) as f64))
                    .sum::<Sample>()
                    * phasor(-phase)
                    / (gain * sps as f32);
                let decision = self.modulation.symbol(&self.modulation.decide(corrected));
                let error = f64::from((corrected * decision.conj()).arg());
                phase_step = (phase_step + 0.00035 * error).clamp(-0.05, 0.05);
                phase = (phase + phase_step + 0.035 * error).rem_euclid(TAU);
                corrected
            })
            .collect();
        Ok(Received {
            bits: self.modulation.slice(&symbols)?,
            symbols,
            frequency_offset_hz: (step * f64::from(self.sample_rate) / TAU) as f32,
            gain,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Analog {
    Am { depth: f32 },
    Fm { deviation_hz: f32 },
}

#[derive(Clone, Copy, Debug)]
pub struct AnalogLink {
    pub modulation: Analog,
    pub sample_rate: f32,
    pub carrier_hz: f32,
}

impl AnalogLink {
    fn validate(self) -> Result<()> {
        validate_rate(self.sample_rate)?;
        require(
            self.carrier_hz.is_finite() && self.carrier_hz.abs() < self.sample_rate / 2.0,
            "carrier must lie inside Nyquist",
        )?;
        match self.modulation {
            Analog::Am { depth } => require(
                0.0 < depth && depth <= 1.0,
                "AM depth must be positive and at most one",
            ),
            Analog::Fm { deviation_hz } => require(
                deviation_hz > 0.0 && self.carrier_hz.abs() + deviation_hz < self.sample_rate / 2.0,
                "FM instantaneous frequency must lie inside Nyquist",
            ),
        }
    }

    pub fn modulate(self, message: &[f32]) -> Result<Vec<Sample>> {
        self.validate()?;
        validate_count(message.len())?;
        require(
            message.iter().all(|x| x.abs() <= 1.0),
            "analog message must lie within [-1, 1]",
        )?;
        let radians_per_hz = TAU / f64::from(self.sample_rate);
        let carrier = f64::from(self.carrier_hz);
        let mut phase = 0.0;
        Ok(message
            .iter()
            .map(|&x| match self.modulation {
                Analog::Am { depth } => {
                    let y = phasor(phase) * (1.0 + depth * x);
                    phase += radians_per_hz * carrier;
                    y
                }
                Analog::Fm { deviation_hz } => {
                    phase = (phase
                        + radians_per_hz * (carrier + f64::from(deviation_hz) * f64::from(x)))
                    .rem_euclid(TAU);
                    phasor(phase)
                }
            })
            .collect())
    }

    pub fn demodulate(self, iq: &[Sample]) -> Result<Vec<f32>> {
        self.validate()?;
        validate_samples(iq)?;
        match self.modulation {
            Analog::Am { depth } => Ok(iq.iter().map(|x| (x.norm() - 1.0) / depth).collect()),
            Analog::Fm { deviation_hz } => {
                if iq.len() < 2 {
                    return Err(Error::Invalid("FM discriminator needs two or more samples"));
                }
                let scale = f64::from(self.sample_rate) / TAU;
                Ok(iq
                    .windows(2)
                    .map(|pair| {
                        let hz = f64::from((pair[1] * pair[0].conj()).arg()) * scale;
                        ((hz - f64::from(self.carrier_hz)) / f64::from(deviation_hz)) as f32
                    })
                    .collect())
            }
        }
    }
}
