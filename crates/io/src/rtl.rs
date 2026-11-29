use crate::{read_iq, Capture, Format, Recording};
use anyhow::{ensure, Context, Result};
use spectrum_dsp::validate_count;
use std::io::Read;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

pub struct RtlConfig {
    pub center_hz: u32,
    pub sample_rate: u32,
    pub count: usize,
    pub device: u32,
    pub gain_db: Option<f32>,
}

pub fn receive(config: &RtlConfig) -> Result<Recording> {
    capture(config, Command::new("rtl_sdr"))
}

fn capture(config: &RtlConfig, mut command: Command) -> Result<Recording> {
    validate_count(config.count)?;
    ensure!(
        config.center_hz > 0 && config.sample_rate > 0,
        "RTL-SDR frequency and sample rate must be positive"
    );
    ensure!(
        config
            .gain_db
            .is_none_or(|gain| (-10.0..=60.0).contains(&gain)),
        "RTL-SDR gain is outside the supported range"
    );
    let block_samples = 8192_usize;
    let mut request_count = config.count + 1;
    if request_count.is_multiple_of(block_samples) {
        request_count += 1;
    }
    command.args([
        "-d",
        &config.device.to_string(),
        "-f",
        &config.center_hz.to_string(),
        "-s",
        &config.sample_rate.to_string(),
        "-b",
        &(block_samples * 2).to_string(),
        "-n",
        &request_count.to_string(),
    ]);
    if let Some(gain) = config.gain_db {
        command.args(["-g", &gain.to_string()]);
    }
    let mut child = command
        .arg("-")
        .stdout(Stdio::piped())
        .spawn()
        .context("starting rtl_sdr; install the Osmocom rtl-sdr tools")?;
    let Some(stdout) = child.stdout.take() else {
        let _ = child.kill();
        let _ = child.wait();
        anyhow::bail!("RTL-SDR sample pipe is unavailable");
    };
    let (sender, receiver) = mpsc::sync_channel(1);
    let byte_budget = request_count * 2 + 1;
    let reader = std::thread::Builder::new()
        .name("rtl-sdr-input".to_owned())
        .spawn(move || {
            let mut bytes = Vec::new();
            let result = stdout
                .take(byte_budget as u64)
                .read_to_end(&mut bytes)
                .map(|_| bytes);
            let _ = sender.send(result);
        });
    let started = Instant::now();
    let timeout =
        Duration::from_secs(30 + (config.count as u64 / u64::from(config.sample_rate)).min(30));
    let outcome = (|| {
        let _reader = reader.context("starting RTL-SDR reader")?;
        let bytes = receiver
            .recv_timeout(timeout)
            .context("timed out reading RTL-SDR samples")??;
        loop {
            if let Some(status) = child.try_wait()? {
                ensure!(status.success(), "rtl_sdr exited with {status}");
                break;
            }
            ensure!(
                started.elapsed() < timeout,
                "timed out waiting for rtl_sdr to exit"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        ensure!(
            bytes.len() == request_count * 2,
            "RTL-SDR returned an unexpected byte count"
        );
        let iq = read_iq(bytes.as_slice(), Format::Cu8, config.count)?;
        let mut recording = Recording::new(iq, config.sample_rate as f32)?;
        recording.captures = vec![Capture::new(0, Some(f64::from(config.center_hz)))];
        Ok(recording)
    })();
    if outcome.is_err() {
        let _ = child.kill();
        let _ = child.wait();
    }
    outcome
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use spectrum_dsp::Sample;

    #[test]
    fn accepts_bounded_unsigned_iq_from_receive_command() {
        let config = RtlConfig {
            center_hz: 433_000_000,
            sample_rate: 2_048_000,
            count: 2,
            device: 1,
            gain_db: Some(18.0),
        };
        let mut command = Command::new("sh");
        command.args([
            "-c",
            r#"test "$*" = "-d 1 -f 433000000 -s 2048000 -b 16384 -n 3 -g 18 -" || exit 2
printf '\377\000\000\377\000\000'"#,
            "rtl_sdr",
        ]);
        let capture = capture(&config, command).unwrap();
        assert_eq!(capture.iq, [Sample::new(1.0, -1.0), Sample::new(-1.0, 1.0)]);
        assert_eq!(capture.center_hz(), Some(433_000_000.0));
        assert_eq!(capture.sample_rate, 2_048_000.0);
    }
}
