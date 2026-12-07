#![forbid(unsafe_code)]

#[cfg(feature = "rtl-sdr")]
pub mod rtl;

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use spectrum_dsp::{validate_rate, validate_samples, Sample, MAX_SAMPLES};
use std::ffi::OsStr;
use std::fs::File;
use std::io::{BufReader, BufWriter, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use tempfile::NamedTempFile;

const META_LIMIT: u64 = 1_048_576;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Format {
    #[default]
    #[serde(rename = "cf32_le")]
    Cf32Le,
    #[serde(rename = "cf32_be")]
    Cf32Be,
    #[serde(rename = "ci16_le")]
    Ci16Le,
    #[serde(rename = "ci16_be")]
    Ci16Be,
    #[serde(rename = "cu8")]
    Cu8,
}

impl Format {
    fn stride(self) -> usize {
        match self {
            Self::Cf32Le | Self::Cf32Be => 8,
            Self::Ci16Le | Self::Ci16Be => 4,
            Self::Cu8 => 2,
        }
    }

    fn decode(self, bytes: &[u8]) -> Sample {
        let float = |p: usize| {
            let word = [bytes[p], bytes[p + 1], bytes[p + 2], bytes[p + 3]];
            match self {
                Self::Cf32Be => f32::from_be_bytes(word),
                _ => f32::from_le_bytes(word),
            }
        };
        let signed = |p: usize| {
            let word = [bytes[p], bytes[p + 1]];
            let value = match self {
                Self::Ci16Be => i16::from_be_bytes(word),
                _ => i16::from_le_bytes(word),
            };
            f32::from(value) / 32_768.0
        };
        let unsigned = |p: usize| (f32::from(bytes[p]) - 127.5) / 127.5;
        match self {
            Self::Cf32Le | Self::Cf32Be => Sample::new(float(0), float(4)),
            Self::Ci16Le | Self::Ci16Be => Sample::new(signed(0), signed(2)),
            Self::Cu8 => Sample::new(unsigned(0), unsigned(1)),
        }
    }

    fn write(self, value: Sample, writer: &mut impl Write) -> Result<()> {
        for sample in [value.re, value.im] {
            match self {
                Self::Cf32Le => writer.write_all(&sample.to_le_bytes())?,
                Self::Cf32Be => writer.write_all(&sample.to_be_bytes())?,
                Self::Ci16Le | Self::Ci16Be => {
                    let count = (sample * 32_768.0).round() as i16;
                    let bytes = if self == Self::Ci16Le {
                        count.to_le_bytes()
                    } else {
                        count.to_be_bytes()
                    };
                    writer.write_all(&bytes)?;
                }
                Self::Cu8 => {
                    writer.write_all(&[((sample.clamp(-1.0, 1.0) + 1.0) * 127.5).round() as u8])?
                }
            }
        }
        Ok(())
    }
}

pub fn read_iq(reader: impl Read, format: Format, limit: usize) -> Result<Vec<Sample>> {
    ensure!(
        (1..=MAX_SAMPLES).contains(&limit),
        "invalid IQ sample limit"
    );
    let stride = format.stride();
    let mut buffer = BufReader::new(reader);
    let mut values = Vec::new();
    let mut record = [0; 8];
    while values.len() < limit {
        match buffer.read(&mut record[..stride]) {
            Ok(0) => break,
            Ok(count) if count < stride => buffer
                .read_exact(&mut record[count..stride])
                .context("incomplete IQ sample")?,
            Ok(_) => {}
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => return Err(error.into()),
        }
        values.push(format.decode(&record[..stride]));
    }
    validate_samples(&values)?;
    Ok(values)
}

fn write_iq(writer: impl Write, format: Format, values: &[Sample]) -> Result<()> {
    validate_samples(values)?;
    let mut writer = BufWriter::new(writer);
    for &sample in values {
        format.write(sample, &mut writer)?;
    }
    writer.flush()?;
    Ok(())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Capture {
    #[serde(rename = "core:sample_start")]
    pub sample_start: u64,
    #[serde(rename = "core:frequency", skip_serializing_if = "Option::is_none")]
    pub frequency_hz: Option<f64>,
    #[serde(rename = "core:header_bytes", default, skip_serializing_if = "is_zero")]
    header_bytes: u64,
}

impl Capture {
    pub fn new(sample_start: u64, frequency_hz: Option<f64>) -> Self {
        Self {
            sample_start,
            frequency_hz,
            header_bytes: 0,
        }
    }
}

fn is_zero(value: &u64) -> bool {
    *value == 0
}

pub struct Recording {
    pub iq: Vec<Sample>,
    pub sample_rate: f32,
    pub captures: Vec<Capture>,
}

impl Recording {
    pub fn new(iq: Vec<Sample>, sample_rate: f32) -> Result<Self> {
        validate_rate(sample_rate)?;
        validate_samples(&iq)?;
        Ok(Self {
            iq,
            sample_rate,
            captures: vec![Capture::new(0, None)],
        })
    }

    pub fn center_hz(&self) -> Option<f64> {
        self.captures
            .first()
            .filter(|capture| capture.sample_start == 0)?
            .frequency_hz
    }
}

#[derive(Serialize, Deserialize)]
struct Global {
    #[serde(rename = "core:datatype")]
    format: Format,
    #[serde(rename = "core:version")]
    version: String,
    #[serde(rename = "core:sample_rate", skip_serializing_if = "Option::is_none")]
    sample_rate: Option<f32>,
    #[serde(rename = "core:num_channels", skip_serializing_if = "Option::is_none")]
    channels: Option<usize>,
    #[serde(rename = "core:offset", default, skip_serializing_if = "is_zero")]
    offset: u64,
    #[serde(
        rename = "core:trailing_bytes",
        default,
        skip_serializing_if = "is_zero"
    )]
    trailing_bytes: u64,
    #[serde(rename = "core:dataset", skip_serializing_if = "Option::is_none")]
    dataset: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct Metadata {
    global: Global,
    captures: Vec<Capture>,
    annotations: Vec<serde_json::Value>,
}

fn sigmf_paths(path: &Path) -> Option<(PathBuf, PathBuf)> {
    match path.extension().and_then(OsStr::to_str) {
        Some("sigmf-meta" | "sigmf-data") => Some((
            path.with_extension("sigmf-meta"),
            path.with_extension("sigmf-data"),
        )),
        _ => None,
    }
}

fn validate_captures(captures: &[Capture], count: u64) -> Result<()> {
    ensure!(
        captures
            .windows(2)
            .all(|pair| pair[0].sample_start <= pair[1].sample_start)
            && captures.iter().all(|c| c.sample_start < count
                && c.header_bytes == 0
                && c.frequency_hz.is_none_or(|hz| hz.is_finite() && hz >= 0.0)),
        "invalid capture indexes, center frequencies, or unsupported embedded headers"
    );
    Ok(())
}

pub fn load(
    path: &Path,
    format: Option<Format>,
    rate: Option<f32>,
    limit: usize,
) -> Result<Recording> {
    if let Some((meta_path, data_path)) = sigmf_paths(path) {
        ensure!(format.is_none(), "SigMF sample format comes from metadata");
        let mut text = Vec::new();
        File::open(&meta_path)
            .with_context(|| format!("opening {}", meta_path.display()))?
            .take(META_LIMIT + 1)
            .read_to_end(&mut text)?;
        ensure!(
            text.len() as u64 <= META_LIMIT,
            "SigMF metadata exceeds the byte budget"
        );
        let metadata: Metadata = serde_json::from_slice(&text).context("parsing SigMF metadata")?;
        let global = metadata.global;
        ensure!(
            global.channels.unwrap_or(1) == 1 && global.offset == 0 && global.trailing_bytes == 0,
            "only single-channel SigMF with a zero sample offset and no trailing bytes is supported"
        );
        if let Some(name) = global.dataset {
            ensure!(
                data_path.file_name() == Some(OsStr::new(&name)),
                "SigMF dataset path must name the paired .sigmf-data file"
            );
        }
        let sample_rate = rate
            .or(global.sample_rate)
            .context("SigMF has no sample rate; supply one explicitly")?;
        validate_rate(sample_rate)?;
        let file =
            File::open(&data_path).with_context(|| format!("opening {}", data_path.display()))?;
        let length = file.metadata()?.len();
        let stride = global.format.stride() as u64;
        ensure!(length.is_multiple_of(stride), "incomplete SigMF IQ sample");
        validate_captures(&metadata.captures, length / stride)?;
        let iq = read_iq(file, global.format, limit)?;
        let captures = metadata
            .captures
            .into_iter()
            .filter(|c| c.sample_start < iq.len() as u64)
            .collect();
        Ok(Recording {
            iq,
            sample_rate,
            captures,
        })
    } else {
        let sample_rate = rate.context("raw IQ requires a sample rate")?;
        validate_rate(sample_rate)?;
        let format = format.unwrap_or_default();
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        ensure!(
            file.metadata()?
                .len()
                .is_multiple_of(format.stride() as u64),
            "incomplete raw IQ sample"
        );
        Recording::new(read_iq(file, format, limit)?, sample_rate)
    }
}

fn staged(path: &Path) -> Result<NamedTempFile> {
    let directory = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    NamedTempFile::new_in(directory).with_context(|| format!("staging {}", path.display()))
}

pub fn save(path: &Path, recording: &Recording, format: Format) -> Result<()> {
    validate_rate(recording.sample_rate)?;
    validate_samples(&recording.iq)?;
    if let Some((meta_path, data_path)) = sigmf_paths(path) {
        validate_captures(&recording.captures, recording.iq.len() as u64)?;
        let metadata = Metadata {
            global: Global {
                format,
                version: "1.2.0".to_owned(),
                sample_rate: Some(recording.sample_rate),
                channels: None,
                offset: 0,
                trailing_bytes: 0,
                dataset: None,
            },
            captures: recording.captures.clone(),
            annotations: Vec::new(),
        };
        let mut meta_stage = staged(&meta_path)?;
        serde_json::to_writer_pretty(&mut meta_stage, &metadata)?;
        meta_stage.write_all(b"\n")?;
        ensure!(
            meta_stage.as_file().metadata()?.len() <= META_LIMIT,
            "SigMF metadata exceeds the byte budget"
        );
        let mut data_stage = staged(&data_path)?;
        write_iq(&mut data_stage, format, &recording.iq)?;
        data_stage
            .persist_noclobber(&data_path)
            .with_context(|| format!("publishing {}", data_path.display()))?;
        if let Err(error) = meta_stage.persist_noclobber(&meta_path) {
            if let Err(rollback) = std::fs::remove_file(&data_path) {
                bail!(
                    "could not publish {} ({error}) and could not remove {} ({rollback})",
                    meta_path.display(),
                    data_path.display()
                );
            }
            return Err(error).with_context(|| format!("publishing {}", meta_path.display()));
        }
    } else {
        let mut file = staged(path)?;
        write_iq(&mut file, format, &recording.iq)?;
        file.persist(path)
            .with_context(|| format!("publishing {}", path.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_and_sigmf_round_trip_with_center_metadata() {
        let directory = tempfile::tempdir().unwrap();
        let mut recording = Recording::new(
            vec![Sample::new(0.25, -0.5), Sample::new(-0.75, 0.125)],
            48_000.0,
        )
        .unwrap();
        recording.captures = vec![Capture::new(0, Some(10_000_000.0))];
        for (format, tolerance) in [
            (Format::Cf32Le, 0.0),
            (Format::Cf32Be, 0.0),
            (Format::Ci16Le, 0.0),
            (Format::Ci16Be, 0.0),
            (Format::Cu8, 0.006),
        ] {
            let path = directory.path().join("test.iq");
            save(&path, &recording, format).unwrap();
            let actual = load(
                &path,
                Some(format),
                Some(recording.sample_rate),
                MAX_SAMPLES,
            )
            .unwrap();
            assert!(actual
                .iq
                .iter()
                .zip(&recording.iq)
                .all(|(a, b)| (a - b).norm() <= tolerance));
        }
        let path = directory.path().join("test.sigmf-meta");
        save(&path, &recording, Format::Cf32Le).unwrap();
        assert!(save(&path, &recording, Format::Cf32Le).is_err());
        let actual = load(&path.with_extension("sigmf-data"), None, None, 1).unwrap();
        assert_eq!(actual.sample_rate, 48_000.0);
        assert_eq!(actual.center_hz(), Some(10_000_000.0));
        assert_eq!(actual.iq, recording.iq[..1]);
    }

    #[test]
    fn failed_metadata_publication_preserves_existing_file_and_cleans_staged_data() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("test.sigmf-meta");
        std::fs::write(&path, b"existing").unwrap();
        let recording = Recording::new(vec![Sample::new(1.0, 0.0)], 100.0).unwrap();
        assert!(save(&path, &recording, Format::Cf32Le).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"existing");
        assert!(!path.with_extension("sigmf-data").exists());
    }

    #[test]
    fn rejects_partial_or_nonfinite_iq() {
        assert!(read_iq([0; 7].as_slice(), Format::Cf32Le, 8).is_err());
        let mut invalid = f32::INFINITY.to_le_bytes().to_vec();
        invalid.extend_from_slice(&0_f32.to_le_bytes());
        assert!(read_iq(invalid.as_slice(), Format::Cf32Le, 1).is_err());
    }
}
