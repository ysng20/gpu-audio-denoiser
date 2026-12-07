# GPU Batch Audio Denoiser (GPU Specialization Capstone)

## Goal
Remove background noise from a large batch of audio signals at once, on
the GPU. Every signal is turned into frequencies with **cuFFT**. Custom
**CUDA kernels** decide which frequencies are real sound and which are just
noise, throw the noise away, and turn the result back into audio. The program
also measures how much each signal improved (SNR in dB), finds each signal's
dominant frequency, and compares everything with a CPU implementation.

I chose this project because signal processing (audio, sensors, radio) is
where GPUs give large speedups for real workloads, and it combines most of
the topics from the specialization: CUDA kernels, shared memory, atomics,
streams, pinned memory, events and the cuFFT library.

## Dataset
`scripts/make_signals.py` generates **256 signals x 16384 samples @ 16 kHz**
(about 1 s of audio each, 4.2 million samples). Each signal contains 2-4 sine
tones (80-3000 Hz) buried in white noise with an SNR between -5 and +5 dB.
Because the clean signals are known, the result can be measured exactly.
`data/signals_meta.csv` lists the true frequencies of every signal.

## GPU pipeline (src/denoise_gpu.cu)
For each chunk of signals, on its own **CUDA stream**:

1. Async copy (pinned host memory -> GPU).
2. `cufftExecR2C`: **batched** real-to-complex FFT of all signals in the chunk (one `cufftPlanMany` call).
3. `SpectrumStatsKernel`: one block per signal; a **shared-memory tree reduction** computes the mean power (noise level) and the strongest bin (dominant frequency).
4. `SpectralGateKernel`: one thread per frequency bin; keeps bins with power > `threshold x mean power` and zeroes the rest; counts kept bins with **shared + global atomics**.
5. `cufftExecC2R`: batched inverse FFT back to audio.
6. `SquaredDifferenceKernel`: shared-memory reductions for clean energy and error energy, giving the SNR before and after.
7. Async copy back to the host.

The batch is split across N streams (default 4), so the copies of one chunk
overlap the FFTs and kernels of another. The CPU version
(`src/cpu_reference.cpp`, a radix-2 FFT) applies the same gating rule and is
used to check the GPU output and measure the speedup.

## Project structure

    src/main.cu              CLI, logging, metrics CSV, CPU comparison
    src/denoise_gpu.cu/.h    cuFFT plans, CUDA kernels, streams
    src/cpu_reference.*      CPU radix-2 FFT version (verification + speedup)
    src/signal_batch.*       binary batch file reader/writer
    scripts/make_signals.py  dataset generator
    scripts/make_report.py   WAV files, CSV samples, PNG plots, summary
    Makefile, run.sh         build and run everything
    logs/                    logs of every run (proof of execution)
    results/                 metrics CSVs, summary, threshold sweep, WAV audio
    docs/                    PNG plots

## Requirements
* NVIDIA GPU + CUDA toolkit with cuFFT (tested in the Coursera cuFFT lab, NVIDIA L4, CUDA 12)
* Python 3 (standard library only)

## Build and run
Everything (build, dataset, all experiments, report):

    ./run.sh

Build only:

    make build

Single run:

    ./bin/gpu_denoise --input data/noisy.sig --clean data/clean.sig --threshold 8 --streams 4 --verify-cpu

### Command-line arguments
| Argument | Meaning | Default |
|---|---|---|
| `--input FILE` | noisy signal batch (.sig) | required |
| `--clean FILE` | clean reference batch, used to measure SNR | none |
| `--output FILE` | denoised batch | `results/denoised.sig` |
| `--metrics FILE` | per-signal CSV | `results/metrics.csv` |
| `--log FILE` | log file | `logs/run_log.txt` |
| `--threshold X` | keep bins with power > X x mean power | `8` |
| `--streams N` | CUDA streams (1-32) | `4` |
| `--block N` | threads per block (power of two, 32-1024) | `256` |
| `--verify-cpu` | also run the CPU version and compare | off |

## Results and proof of execution
* `logs/run_main.txt`: main run with all 256 signals in one execution, GPU time, throughput, average SNR before/after and the CPU comparison.
* `logs/run_threshold_*.txt`, `results/threshold_sweep.csv`: effect of the threshold.
* `logs/run_1_stream.txt`: 1 stream vs 4 streams.
* `results/metrics.csv`: SNR before/after, dominant frequency and kept bins for every signal.
* `results/summary.txt`: overall numbers, including dominant-frequency accuracy against the ground truth.
* `results/signal0X_samples.csv`: input / output / reference samples.
* `results/audio/*.wav`: listen to noisy vs GPU-denoised vs clean audio.
* `docs/waveforms_noisy_denoised_clean.png`: rows = signals 0, 1, 2; columns = noisy input | GPU output | clean reference.
* `docs/snr_before_after.png`: one dot pair per signal (gray = SNR before, black = SNR after; the horizontal line is 0 dB).

## Lessons learned
* Batching matters: one `cufftPlanMany` call transforms a whole chunk of signals, which is much faster than one FFT call per signal.
* The threshold is a trade-off: too low keeps noise, too high starts deleting quieter real tones (see the threshold sweep).
* Streams only help when there is enough work to overlap; with small batches, launch and copy overhead dominate.
* The out-of-place C2R inverse FFT overwrites its input, so all statistics that need the spectrum must be computed before it.
* GPU float and CPU double results differ by about 1e-6, which is fine; the dominant frequency matched on all signals.

## Next steps
* Read real WAV recordings and use overlapping windows (STFT) so that the noise estimate can change over time.
* A soft (Wiener-style) gain instead of a hard gate, to reduce "musical noise".
* Process audio in real time from a microphone stream.

## Results (NVIDIA L4, all 256 signals in one run)
| Metric | Value |
|---|---|
| Average SNR before denoising | -0.01 dB |
| Average SNR after denoising | 15.26 dB (+15.27 dB gain) |
| Signals improved | 256/256 |
| GPU pipeline time (copies + FFTs + kernels) | 6.2 ms (4 streams), 4.3 ms (1 stream) |
| GPU throughput | 672.8 M samples/s |
| CPU reference time | 204.3 ms (GPU speedup 32.8x) |
| CPU vs GPU max difference | 2.12e-06; dominant frequency matched 256/256 |
| Dominant frequency within 2 Hz of ground truth | 206/256 (misses are signals with two tones of nearly equal loudness) |

Threshold sweep (`results/threshold_sweep.csv`): factor 4 gives 14.78 dB, factor 8 gives 15.26 dB (best), factor 16 gives 13.91 dB and factor 32 gives 12.51 dB. Too low keeps noise; too high deletes real tones.

Streams test (`results/streams_sweep.txt`, 3 runs each): for this small batch (16 MB), extra streams do not help, because the copies are very short and the cost of managing more streams outweighs the overlap. Streams pay off with much larger batches or continuous input.
