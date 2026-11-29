use proptest::prelude::*;
use spectrum_dsp::channel::{Channel, Tap};
use spectrum_dsp::filter::{Fir, Iir, Shape};
use spectrum_dsp::metrics::{self, Classification};
use spectrum_dsp::modem::{Analog, AnalogLink, Digital, DigitalLink};
use spectrum_dsp::signal::{random_bits, Signal, SignalConfig};
use spectrum_dsp::spectral::{dft, stft, Transform, Window};
use spectrum_dsp::Sample;

const RATE: f32 = 96_000.0;

fn tone(count: usize, frequency_hz: f32) -> Vec<Sample> {
    SignalConfig {
        sample_rate: RATE,
        count,
        amplitude: 1.0,
        phase_rad: 0.0,
        signal: Signal::Tone { frequency_hz },
    }
    .generate()
    .unwrap()
}

fn close(actual: f64, reference: f64, tolerance: f64) {
    assert!(
        (actual - reference).abs() <= tolerance,
        "{actual} differs from {reference} by more than {tolerance}"
    );
}

#[test]
fn deterministic_bit_and_dft_fixtures() {
    let values = [1.0, 2.0, 3.0, 4.0].map(|re| Sample::new(re, 0.0));
    let expected = [
        Sample::new(10.0, 0.0),
        Sample::new(-2.0, 2.0),
        Sample::new(-2.0, 0.0),
        Sample::new(-2.0, -2.0),
    ];
    for actual in [
        dft(&values, false).unwrap(),
        Transform::new(4).unwrap().fft(&values).unwrap(),
    ] {
        for (a, b) in actual.iter().zip(expected) {
            close(f64::from((a - b).norm()), 0.0, 1e-6);
        }
    }
    assert_eq!(random_bits(8, 0).unwrap(), [1, 0, 1, 0, 1, 0, 1, 0]);
}

#[test]
fn two_sided_density_integrates_to_complex_power() {
    for size in [255, 256] {
        let frequency = -22.0 * RATE / size as f32;
        let samples = tone(2048, frequency);
        let result = stft(&samples, RATE, size, size / 2, Window::Hann, 8).unwrap();
        let density = result.spectrogram();
        assert_eq!(density.dim(), (8, size));
        assert_eq!(result.frame_starts()[0], 0);
        assert_eq!(
            result.frame_starts()[7],
            (2048 - size) / (size / 2) * (size / 2)
        );
        let welch = result.welch();
        let integral = welch.power.iter().sum::<f64>() * f64::from(RATE) / size as f64;
        close(integral, 1.0, 1e-5);
        close(
            metrics::peak_frequency(&welch).unwrap(),
            f64::from(frequency),
            0.02,
        );
        close(
            metrics::tone_frequency(&samples, RATE).unwrap(),
            f64::from(frequency),
            0.02,
        );
        assert!(
            metrics::occupied_bandwidth(&welch, 0.99).unwrap().width_hz
                < 4.0 * f64::from(RATE) / size as f64
        );
    }
}

#[test]
fn filters_have_expected_passbands_and_cutoff_gains() {
    let low = 9600.0;
    let high = 19_200.0;
    let cases = [
        (Shape::LowPass { cutoff_hz: low }, 0.0, 0.3, vec![0.1]),
        (Shape::HighPass { cutoff_hz: low }, 0.5, 0.0, vec![0.1]),
        (
            Shape::BandPass {
                low_hz: low,
                high_hz: high,
            },
            0.15,
            0.0,
            vec![0.1, 0.2],
        ),
        (
            Shape::BandStop {
                low_hz: low,
                high_hz: high,
            },
            0.0,
            0.15,
            vec![0.1, 0.2],
        ),
    ];
    for (shape, pass, stop, edges) in cases {
        let fir = Fir::design(shape, RATE, 129, Window::Hamming).unwrap();
        close(fir.magnitude(pass), 1.0, 2e-3);
        close(fir.magnitude(stop), 0.0, 0.004);
        let iir = Iir::design(shape, RATE).unwrap();
        for edge in edges {
            close(iir.magnitude(edge), std::f64::consts::FRAC_1_SQRT_2, 1e-12);
        }
    }
}

#[test]
fn streaming_filters_preserve_history_and_reset() {
    let shape = Shape::LowPass { cutoff_hz: 9600.0 };
    let input = tone(600, 3200.0);
    let mut fir_whole = Fir::design(shape, RATE, 65, Window::Hann).unwrap();
    let mut fir_chunked = Fir::design(shape, RATE, 65, Window::Hann).unwrap();
    let mut fir_full_output = input.clone();
    let mut fir_chunked_output = input.clone();
    fir_whole.process(&mut fir_full_output).unwrap();
    for chunk in fir_chunked_output.chunks_mut(37) {
        fir_chunked.process(chunk).unwrap();
    }
    assert_eq!(fir_full_output, fir_chunked_output);

    let mut iir_whole = Iir::design(shape, RATE).unwrap();
    let mut iir_chunked = Iir::design(shape, RATE).unwrap();
    let mut iir_full_output = input.clone();
    let mut iir_chunked_output = input;
    iir_whole.process(&mut iir_full_output).unwrap();
    for chunk in iir_chunked_output.chunks_mut(37) {
        iir_chunked.process(chunk).unwrap();
    }
    assert_eq!(iir_full_output, iir_chunked_output);
    let mut impulse = vec![Sample::default(); 65];
    impulse[0].re = 1.0;
    let mut fir = Fir::design(shape, RATE, 65, Window::Hann).unwrap();
    fir.process(&mut impulse.clone()).unwrap();
    fir.reset();
    fir.process(&mut impulse).unwrap();
    assert_eq!(
        impulse.iter().map(|x| x.re).collect::<Vec<_>>(),
        fir.coefficients()
    );
}

#[test]
fn seeded_channel_has_expected_noise_offset_and_echo() {
    let tx = tone(32_768, 2700.0);
    let channel = Channel {
        snr_db: Some(18.0),
        frequency_offset_hz: -313.0,
        attenuation_db: 6.0,
        echoes: vec![Tap {
            delay: 3,
            gain: Sample::new(0.1, 0.05),
        }],
        seed: 101,
    };
    let output = channel.apply(&tx, RATE).unwrap();
    assert_eq!(output.iq, channel.apply(&tx, RATE).unwrap().iq);
    close(
        metrics::snr_db(&output.clean, &output.iq).unwrap(),
        18.0,
        0.09,
    );
    close(
        metrics::tone_frequency(&output.clean[3..], RATE).unwrap(),
        2387.0,
        0.01,
    );
    let gain = 10_f32.powf(-6.0 / 20.0);
    close(
        f64::from((output.clean[0] - tx[0] * gain).norm()),
        0.0,
        1e-7,
    );
    let expected_gain = (tx[3] + tx[0] * Sample::new(0.1, 0.05)).norm() * gain;
    close(
        f64::from(output.clean[3].norm()),
        f64::from(expected_gain),
        1e-6,
    );
}

#[test]
fn analog_messages_recover_and_classify() {
    let message: Vec<_> = tone(4096, 900.0).iter().map(|s| s.re).collect();
    for (modulation, class, skip) in [
        (Analog::Am { depth: 0.7 }, Classification::Am, 0),
        (
            Analog::Fm {
                deviation_hz: 4200.0,
            },
            Classification::Fm,
            1,
        ),
    ] {
        let baseband = AnalogLink {
            modulation,
            sample_rate: RATE,
            carrier_hz: 0.0,
        };
        assert_eq!(
            metrics::classify(&baseband.modulate(&message).unwrap()).unwrap(),
            class
        );
        let link = AnalogLink {
            carrier_hz: 18_000.0,
            ..baseband
        };
        let iq = link.modulate(&message).unwrap();
        assert_eq!(metrics::classify(&iq).unwrap(), class);
        let recovered = link.demodulate(&iq).unwrap();
        for (&actual, &expected) in recovered.iter().zip(&message[skip..]) {
            close(f64::from(actual), f64::from(expected), 3e-6);
        }
    }
    assert_eq!(
        metrics::classify(&tone(4096, RATE / 4.0)).unwrap(),
        Classification::Unknown
    );
}

#[test]
fn rejects_invalid_parameters_and_zero_power() {
    assert!(stft(&tone(64, 10.0), RATE, 16, 17, Window::Hann, 1).is_err());
    assert!(Fir::design(Shape::LowPass { cutoff_hz: 10.0 }, RATE, 64, Window::Hann).is_err());
    assert!(Iir::design(
        Shape::BandStop {
            low_hz: 500.0,
            high_hz: 500.0
        },
        RATE
    )
    .is_err());
    assert!(metrics::snr_db(&[Sample::default()], &[Sample::default()]).is_err());
    assert!(metrics::bit_errors(&[0, 1], &[0]).is_err());
    let bit_errors = metrics::bit_errors(&[1, 0, 0, 1], &[0, 0, 0, 1]).unwrap();
    assert_eq!(bit_errors.errors, 1);
    assert_eq!(bit_errors.rate, 0.25);
}

#[test]
fn digital_modes_receive_noisy_frames() {
    let bits = random_bits(8192, 81).unwrap();
    for (mode, class) in [
        (Digital::Bpsk, Classification::Bpsk),
        (Digital::Qpsk, Classification::Qpsk),
        (Digital::Qam16, Classification::Qam16),
    ] {
        let link = DigitalLink {
            modulation: mode,
            samples_per_symbol: 8,
            sample_rate: RATE,
        };
        let tx = link.transmit(&bits).unwrap();
        let channel = Channel {
            snr_db: Some(19.0),
            frequency_offset_hz: 137.0,
            attenuation_db: 6.0,
            echoes: vec![Tap {
                delay: 3,
                gain: Sample::new(0.05, -0.02),
            }],
            seed: 71,
        };
        let received = link
            .receive(&channel.apply(&tx.iq, RATE).unwrap().iq)
            .unwrap();
        assert_eq!(
            metrics::bit_errors(&bits, &received.bits).unwrap().errors,
            0
        );
        assert!(metrics::evm_percent(&tx.payload_symbols, &received.symbols).unwrap() < 9.0);
        close(f64::from(received.frequency_offset_hz), 137.0, 1.0);
        assert_eq!(metrics::classify(&received.symbols).unwrap(), class);
    }
}

#[test]
fn ideal_qpsk_in_awgn_matches_the_coherent_error_probability() {
    let bits = random_bits(65_536, 592).unwrap();
    let symbols = Digital::Qpsk.map(&bits).unwrap();
    let channel = Channel {
        snr_db: Some(0.0),
        seed: 723,
        ..Default::default()
    };
    let measured = channel.apply(&symbols, RATE).unwrap();
    let decisions = Digital::Qpsk.slice(&measured.iq).unwrap();
    close(
        metrics::bit_errors(&bits, &decisions).unwrap().rate,
        0.1586552539,
        0.008,
    );
    close(
        metrics::evm_percent(&symbols, &measured.iq).unwrap(),
        100.0,
        1.5,
    );
}

proptest! {
    #[test]
    fn fft_matches_reference_and_reconstructs(real in prop::collection::vec(-1.0_f32..1.0, 1..65)) {
        let input: Vec<_> = real.iter().zip(real.iter().rev()).map(|(&re, &im)| Sample::new(re, im)).collect();
        let transform = Transform::new(input.len()).unwrap();
        let fast = transform.fft(&input).unwrap();
        let slow = dft(&input, false).unwrap();
        let reconstructed = transform.ifft(&fast).unwrap();
        let reference_inverse = dft(&fast, true).unwrap();
        prop_assert!(fast.iter().zip(slow).all(|(a, b)| (a - b).norm() < 4e-5));
        prop_assert!(reconstructed.iter().zip(&input).all(|(a, b)| (a - b).norm() < 2e-6));
        prop_assert!(reference_inverse.iter().zip(input).all(|(a, b)| (a - b).norm() < 3e-6));
    }

    #[test]
    fn bit_mapping_is_invertible(words in prop::collection::vec(0_u8..16, 1..256)) {
        let bits: Vec<_> = words.iter().flat_map(|word| (0..4).map(move |shift| (word >> shift) & 1)).collect();
        for mode in [Digital::Bpsk, Digital::Qpsk, Digital::Qam16] {
            prop_assert_eq!(mode.slice(&mode.map(&bits).unwrap()).unwrap().as_slice().to_vec(), &bits[..]);
        }
    }
}
