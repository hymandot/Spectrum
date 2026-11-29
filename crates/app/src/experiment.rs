use anyhow::Result;
use serde::Serialize;
use spectrum_dsp::channel::{Channel, Observation};
use spectrum_dsp::metrics::{bit_errors, classify, evm_percent, snr_db, BitErrors, Classification};
use spectrum_dsp::modem::{AnalogLink, DigitalLink};
use spectrum_dsp::signal::random_bits;
use spectrum_dsp::Sample;

#[derive(Serialize)]
pub struct LinkReport {
    pub sample_rate_hz: f32,
    pub samples_per_symbol: usize,
    pub samples: usize,
    pub input_snr_db: Option<f64>,
    pub estimated_frequency_offset_hz: f32,
    pub symbol_evm_percent: f64,
    pub bit_errors: BitErrors,
    pub classification: Classification,
}

pub struct DigitalExperiment {
    pub observed: Observation,
    pub symbols: Vec<Sample>,
    pub report: LinkReport,
}

pub fn digital(
    link: DigitalLink,
    channel: &Channel,
    count: usize,
    seed: u64,
) -> Result<DigitalExperiment> {
    let bits = random_bits(count, seed)?;
    let sent = link.transmit(&bits)?;
    let observed = channel.apply(&sent.iq, link.sample_rate)?;
    let received = link.receive(&observed.iq)?;
    let measured_snr = snr_db(&observed.clean, &observed.iq)?;
    let report = LinkReport {
        sample_rate_hz: link.sample_rate,
        samples_per_symbol: link.samples_per_symbol,
        samples: observed.iq.len(),
        input_snr_db: measured_snr.is_finite().then_some(measured_snr),
        estimated_frequency_offset_hz: received.frequency_offset_hz,
        symbol_evm_percent: evm_percent(&sent.payload_symbols, &received.symbols)?,
        bit_errors: bit_errors(&bits, &received.bits)?,
        classification: classify(&received.symbols)?,
    };
    Ok(DigitalExperiment {
        observed,
        symbols: received.symbols,
        report,
    })
}

#[derive(Serialize)]
pub struct AnalogReport {
    pub samples: usize,
    pub input_snr_db: Option<f64>,
    pub message_rmse: f64,
}

pub fn analog(
    link: AnalogLink,
    channel: &Channel,
    message: &[f32],
) -> Result<(Observation, AnalogReport)> {
    let sent = link.modulate(message)?;
    let observed = channel.apply(&sent, link.sample_rate)?;
    let demodulated = link.demodulate(&observed.iq)?;
    let reference = &message[message.len() - demodulated.len()..];
    let squared_error = reference
        .iter()
        .zip(&demodulated)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum::<f64>();
    let measured_snr = snr_db(&observed.clean, &observed.iq)?;
    let report = AnalogReport {
        samples: observed.iq.len(),
        input_snr_db: measured_snr.is_finite().then_some(measured_snr),
        message_rmse: (squared_error / demodulated.len() as f64).sqrt(),
    };
    Ok((observed, report))
}
