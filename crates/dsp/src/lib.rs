#![forbid(unsafe_code)]

pub mod channel;
pub mod filter;
pub mod metrics;
pub mod modem;
pub mod signal;
pub mod spectral;

pub type Sample = num_complex::Complex32;
pub type Result<T> = std::result::Result<T, Error>;
pub const MAX_SAMPLES: usize = 4_194_304;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Invalid(&'static str),
}

pub fn require(condition: bool, message: &'static str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(Error::Invalid(message))
    }
}

pub fn validate_rate(rate: f32) -> Result<()> {
    require(
        rate.is_finite() && rate > 0.0,
        "sample rate must be positive and finite",
    )
}

pub fn validate_count(count: usize) -> Result<()> {
    require(
        (1..=MAX_SAMPLES).contains(&count),
        "sample count must be between 1 and 4194304",
    )
}

pub fn validate_samples(samples: &[Sample]) -> Result<()> {
    validate_count(samples.len())?;
    require(
        samples.iter().all(|x| x.re.is_finite() && x.im.is_finite()),
        "IQ samples must be finite",
    )
}
