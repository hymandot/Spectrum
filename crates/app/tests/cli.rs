use serde_json::Value;
use std::path::Path;
use std::process::Command;

fn run(directory: &Path, args: &[&str]) -> Vec<u8> {
    let output = Command::new(env!("CARGO_BIN_EXE_spectrum"))
        .current_dir(directory)
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

#[test]
fn qpsk_cli_generates_decodes_plots_and_converts() {
    let directory = tempfile::tempdir().unwrap();
    let dir = directory.path();
    let output = run(
        dir,
        &[
            "simulate",
            "--modulation",
            "qpsk",
            "--bits",
            "8192",
            "--seed",
            "17",
            "--snr-db",
            "18",
            "--frequency-offset",
            "137",
            "--attenuation-db",
            "6",
            "--echo",
            "3,0.05,-0.02",
            "--output",
            "link.sigmf-meta",
            "--constellation",
            "symbols.svg",
        ],
    );
    let report: Value = serde_json::from_slice(&output).unwrap();
    assert_eq!(report["bit_errors"]["errors"], 0);
    assert_eq!(report["bit_errors"]["compared"], 8192);
    assert!((report["input_snr_db"].as_f64().unwrap() - 18.0).abs() < 0.15);
    assert!(report["symbol_evm_percent"].as_f64().unwrap() < 10.0);
    assert!(std::fs::read_to_string(dir.join("symbols.svg"))
        .unwrap()
        .contains("Constellation"));

    let output = run(
        dir,
        &[
            "analyze",
            "link.sigmf-data",
            "--demod",
            "qpsk",
            "--demod-output",
            "decoded.txt",
        ],
    );
    let report: Value = serde_json::from_slice(&output).unwrap();
    assert_eq!(report["demodulated_values"], 8192);
    assert_eq!(report["classification"], "Qpsk");
    let expected = spectrum_dsp::signal::random_bits(8192, 17).unwrap();
    let decoded = std::fs::read_to_string(dir.join("decoded.txt")).unwrap();
    assert!(decoded
        .lines()
        .map(|line| line.parse::<u8>().unwrap())
        .eq(expected));

    run(
        dir,
        &[
            "export",
            "link.sigmf-meta",
            "spectrum.png",
            "--plot",
            "spectrum",
        ],
    );
    assert!(std::fs::read(dir.join("spectrum.png"))
        .unwrap()
        .starts_with(b"\x89PNG\r\n\x1a\n"));
    run(
        dir,
        &[
            "export",
            "link.sigmf-meta",
            "waterfall.svg",
            "--plot",
            "waterfall",
            "--fft-size",
            "256",
        ],
    );
    assert!(std::fs::read_to_string(dir.join("waterfall.svg"))
        .unwrap()
        .contains("Waterfall"));
    run(
        dir,
        &[
            "filter",
            "link.sigmf-meta",
            "filtered.iq",
            "--family",
            "iir",
            "--shape",
            "band-stop",
            "--cutoff",
            "2200",
            "--upper",
            "4000",
            "--plot",
            "response.svg",
        ],
    );
    assert!(std::fs::read_to_string(dir.join("response.svg"))
        .unwrap()
        .contains("Filter magnitude response"));
    assert_eq!(
        std::fs::metadata(dir.join("filtered.iq")).unwrap().len(),
        33_792 * 8
    );
}
