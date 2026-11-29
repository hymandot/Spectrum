# DSP design

## Architecture and resource bounds

| Crate | Responsibility |
| --- | --- |
| `spectrum-dsp` | CPU numerical routines on Complex32 IQ, plans and windows, ndarray time-frequency matrices, streaming filters, modems, channel models, and measurements. |
| `spectrum-io` | Bounded raw IQ and SigMF readers and writers. The optional RTL-SDR adapter invokes a bounded Osmocom receiver subprocess. |
| `spectrum` | Clap CLI, experiments, JSON results, headless Plotters rendering, and a feature-gated egui dashboard over the same DSP APIs. |

The workspace limits a capture to 4,194,304 complex samples (32 MiB), a transform to 262,144 bins, an STFT to 4,194,304 cells, and the educational DFT to 4,096 bins. FFT plans are reused per transform and across STFT frames. Independent STFT frames use bounded work splitting and private FFT scratch. A display exports a bounded number of points or raster cells. The file reader keeps a bounded capture prefix and the RTL-SDR subprocess has both a byte budget and a deadline. Rayon honors its standard `RAYON_NUM_THREADS` environment variable if set.

Sample rates and frequencies use Hz. All signal data is complex baseband, with real I and imaginary Q. Signal and channel phase calculations use f64 time/phase and produce f32 samples. The deterministic generator uses SplitMix64 with a caller-specified seed, while Box–Muller supplies circular Gaussian IQ with unit mean power. Numerical results can differ slightly across CPU SIMD implementations and math libraries.

## Signal sources and channel

For sample time $t=n/f_s$, a tone is $x[n]=A e^{j(2\pi ft+\phi)}$. A linear chirp uses phase $2\pi(f_0t+(f_1-f_0)t^2/(2T))+\phi$, where $T$ is the last sample's time. The impulse occupies index zero. Circular Gaussian noise has independent real and imaginary components of variance $1/2$ before amplitude scaling.

For attenuation $L$ dB, offset $\Delta f$, and complex echo taps $(d_k,h_k)$, the clean channel output is

```text
c[n] = 10^(-L/20) exp(j 2π Δf n / fs) (x[n] + Σk h_k x[n-d_k])
```

Samples before index zero are zero. Echo delays are integer multiples of the sample period, and the output has the same length as the input. For target SNR $S$ dB, the noise sample power is $P_c 10^{-S/10}$, where $P_c$ is measured over the clean output. Channel SNR includes echo energy as part of the clean reference. Fractional delays, sample-clock drift, fading, and independent interferers are outside this model.

## Transforms and spectral estimates

Spectrum uses the complex DFT sign convention

```text
X[k] = Σ(n=0..N−1) x[n] exp(−j 2π kn/N)
x[n] = (1/N) Σ(k=0..N−1) X[k] exp(+j 2π kn/N)
```

The direct DFT evaluates the sum in quadratic time. RustFFT plans the optimized transforms, generally using FFT decomposition with a fallback for difficult lengths. The inverse transform applies the explicit $1/N$ factor. Tests use analytical DFT bins, complex tones, impulses, and generated round trips to compare both paths.

The available windows are rectangular (unity), Hann $0.5-0.5\cos\theta$, Hamming $0.54-0.46\cos\theta$, and Blackman $0.42-0.5\cos\theta+0.08\cos(2\theta)$, where $\theta=2\pi n/(N-1)$. Lengths one and two use unity to avoid degenerate windows.

STFT multiplies each frame by these weights and transforms it. A short capture is windowed over its measured samples and zero-padded to produce one frame. Longer captures use complete frames. When the frame cap is reached, the implementation selects frame starts across the capture. The STFT exposes the exact start sample for each row and stores its complex coefficients in native FFT order. The power output is two-sided and FFT-shifted, with 0 Hz at index $\lfloor N/2\rfloor$. The per-frame density is

```text
PSD[k] = |FFT(w[n] x[n])[k]|² / (fs Σn w[n]²)
```

Welch PSD is the arithmetic mean over selected frames. Summing the density over frequency with bin width $f_s/N$ gives the window-weighted mean power. The waterfall shows per-frame density with a 65 dB range below its peak and pools neighboring frequency bins by maximum for display. The spectrum also uses peak-preserving display decimation. The numerical PSD retains all requested bins.

## Filters

FIR design starts with the ideal low-pass kernel $h[m]=\sin(2\pi f_c m/f_s)/(\pi m)$, with center value $2f_c/f_s$. A high-pass inverts the low-pass around the impulse, a band-pass subtracts the lower edge's kernel from the upper one's, and a band-stop inverts that band-pass. The implementation applies the selected window and normalizes at DC, Nyquist, or the middle of the passband. Filters have an odd tap count, a group delay of $(M-1)/2$ samples, and a history ring retained between blocks. FIR cutoff behavior depends on tap count and window. The input duration is preserved and the tail stays in the filter state.

IIR design transforms a second-order analog prototype via the bilinear transform. For each specified edge prewarp with $\Omega=\tan(\pi f/f_s)$. Low-pass and high-pass use denominator $s^2+\sqrt{2}\Omega s+\Omega^2$, with numerators $\Omega^2$ and $s^2$. Band filters use $B=\Omega_2-\Omega_1$, $\Omega_0^2=\Omega_1\Omega_2$, and denominator $s^2+B s+\Omega_0^2$. Band-pass uses numerator $B s$, and band-stop uses $s^2+\Omega_0^2$. Substitute $s=(1-z^{-1})/(1+z^{-1})$, normalize by the leading denominator coefficient, and implement transposed direct form II with f64 state. The specified edges are half-power points. Near-degenerate coefficients that cannot be represented stably are rejected. The response chart evaluates the transfer function directly on the unit circle.

## Modulation and recovery

Conventional AM uses $(1+\mu m[n])e^{j2\pi f_c n/f_s}$, with normalized real message $|m[n]|\le1$ and depth $0<\mu\le1$. The envelope detector subtracts the nominal unity carrier level and divides by $\mu$. The caller supplies an amplitude-calibrated capture for meaningful amplitude recovery.

FM advances phase by $2\pi(f_c+f_d m[n])/f_s$ per sample. The receiver takes the argument of $x[n]x[n-1]^*$, converts it to Hz, subtracts the known carrier, and divides by deviation. The first message sample is absent from the recovered sequence, which has one fewer value than the input. Offset biases the output. The configured deviation and carrier keep instantaneous frequency strictly inside Nyquist.

Digital modes use unit average symbol power. BPSK maps 0 and 1 to +1 and −1. QPSK maps the I and Q signs independently and scales each by $1/\sqrt 2$. Gray-coded 16-QAM uses the sign and inner/outer bit for each axis, mapping to $\pm1,\pm3$ with scale $1/\sqrt{10}$. The pulse is rectangular at an integer number of samples per symbol. A known 128-symbol pilot (SplitMix64 seed `0x50494c4f54`) precedes the payload. A proper frame begins at the first pilot sample and ends at a symbol boundary.

The receiver removes the pilot modulation, estimates phase slope via the phase of progressively longer complex-lag correlations, then estimates the residual complex gain from the corrected pilot. It compensates this gain and offset, averages each rectangular symbol, and tracks residual rotation with a second-order decision-directed phase loop before hard slicing. Timing recovery, frame search, shaping matched to other formats, adaptive multipath equalization, packet framing for external protocols, and forward error correction are outside the receiver model. Strong echoes, very low SNR, or phase ambiguity can defeat carrier recovery.

## Measurements and classification

- SNR is $10\log_{10}(\sum|r|^2/\sum|y-r|^2)$ against the clean waveform or an explicitly provided aligned reference.
- RMS EVM is $100\sqrt{\sum|s-\hat s|^2/\sum|s|^2}$ percent against the ideal transmitted payload symbols.
- BER is the number of wrong hard bits divided by the number of aligned reference bits. The analytical fixture also checks coherent QPSK at symbol SNR of 0 dB, where the ideal probability is Q(1), approximately 0.158655. A zero measured BER only describes the tested payload. Under independent errors, an approximate one-sided 95% upper bound after zero errors in $N$ trials is $3/N$.
- Peak frequency uses a quadratic fit to the log PSD near the strongest bin. The lag-one phase estimator provided by the library targets single complex tones. The modem's pilot frequency estimate is separate from both.
- Occupied bandwidth discards equal power in the two spectral tails and interpolates within edge bins. Background noise contributes to the estimate, and a signal crossing the FFT axis boundary can yield a wide span.
- Classification uses normalized amplitude variation, DC coherence, second and fourth complex moments, and phase-increment smoothness. It tests for a coherent AM carrier after estimating its average phase increment. It works best on centered, high-SNR groups with balanced symbols. A pure tone or a short, zero, or ambiguous capture can return unknown. It does not identify protocols.

## Recording compatibility

Spectrum reads single-channel, interleaved complex raw IQ and paired SigMF files. Floating samples use native IEEE binary32 with explicit file byte order. Signed 16-bit samples decode as integer divided by 32,768. Unsigned bytes decode around 127.5. Signed and unsigned exports round and saturate. A filename with either SigMF extension resolves its sibling. SigMF metadata supplies the datatype and rate and preserves capture start/center-frequency fields in conversions. Arbitrary annotations and extensions are outside the export model, as are archives, alternate data paths, multichannel datasets, global offsets, and embedded header or trailing bytes. Record prefixes are clipped to the configured sample budget. Raw writes replace the target through a staged file, while SigMF pair publication refuses to overwrite either member.

For parallel tests and benchmarks on a small system, `CARGO_BUILD_JOBS=2` and `RAYON_NUM_THREADS=4` are practical settings.

## References

- [RustFFT project and API](https://github.com/ejmahler/RustFFT)
- [SigMF specification](https://sigmf.org/)
- [Osmocom RTL-SDR recorder source](https://github.com/osmocom/rtl-sdr/blob/master/src/rtl_sdr.c)
