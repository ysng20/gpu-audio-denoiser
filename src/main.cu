// Copyright 2026 GPU Specialization capstone project.
//
// gpu_denoise: batch audio denoiser. Loads many noisy signals, removes
// broadband noise on the GPU (batched cuFFT + custom CUDA kernels doing
// spectral gating), reports SNR improvement and dominant frequency per
// signal, and can compare everything against a CPU implementation.

#include <cuda_runtime.h>
#include <sys/stat.h>
#include <sys/types.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "cpu_reference.h"
#include "denoise_gpu.h"
#include "signal_batch.h"

namespace gpudenoise {
namespace {

struct Options {
  std::string input_path;
  std::string clean_path;
  std::string output_path = "results/denoised.sig";
  std::string metrics_path = "results/metrics.csv";
  std::string log_path = "logs/run_log.txt";
  DenoiseParams params;
  bool verify_cpu = false;
};

void PrintUsage(const char* program) {
  std::printf(
      "Usage: %s --input FILE [options]\n"
      "  --input FILE     noisy signal batch (.sig), required\n"
      "  --clean FILE     clean reference batch (.sig) to measure SNR\n"
      "  --output FILE    denoised batch (default: results/denoised.sig)\n"
      "  --metrics FILE   per-signal CSV (default: results/metrics.csv)\n"
      "  --log FILE       log file (default: logs/run_log.txt)\n"
      "  --threshold X    keep bins with power > X * mean power (default 8)\n"
      "  --streams N      number of CUDA streams, 1-32 (default 4)\n"
      "  --block N        threads per block, power of two 32-1024 (default 256)\n"
      "  --verify-cpu     also run the CPU version and compare results/time\n"
      "  --help           show this message\n",
      program);
}

bool IsPowerOfTwo(int value) { return value > 0 && (value & (value - 1)) == 0; }

bool ParseArgs(int argc, char** argv, Options* options) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const bool has_value = i + 1 < argc;
    if (arg == "--help") {
      return false;
    } else if (arg == "--verify-cpu") {
      options->verify_cpu = true;
    } else if (arg == "--input" && has_value) {
      options->input_path = argv[++i];
    } else if (arg == "--clean" && has_value) {
      options->clean_path = argv[++i];
    } else if (arg == "--output" && has_value) {
      options->output_path = argv[++i];
    } else if (arg == "--metrics" && has_value) {
      options->metrics_path = argv[++i];
    } else if (arg == "--log" && has_value) {
      options->log_path = argv[++i];
    } else if (arg == "--threshold" && has_value) {
      options->params.threshold_factor = static_cast<float>(std::atof(argv[++i]));
    } else if (arg == "--streams" && has_value) {
      options->params.num_streams = std::atoi(argv[++i]);
    } else if (arg == "--block" && has_value) {
      options->params.block_size = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown or incomplete argument: %s\n", arg.c_str());
      return false;
    }
  }
  if (options->input_path.empty()) {
    std::fprintf(stderr, "--input is required.\n");
    return false;
  }
  if (options->params.threshold_factor <= 0.0f) {
    std::fprintf(stderr, "--threshold must be greater than 0.\n");
    return false;
  }
  if (options->params.num_streams < 1 || options->params.num_streams > 32) {
    std::fprintf(stderr, "--streams must be between 1 and 32.\n");
    return false;
  }
  if (!IsPowerOfTwo(options->params.block_size) ||
      options->params.block_size < 32 || options->params.block_size > 1024) {
    std::fprintf(stderr, "--block must be a power of two from 32 to 1024.\n");
    return false;
  }
  return true;
}

// Creates every folder along the path, like "mkdir -p".
void MakeDirs(const std::string& path) {
  for (size_t pos = 1; pos <= path.size(); ++pos) {
    if (pos == path.size() || path[pos] == '/') {
      mkdir(path.substr(0, pos).c_str(), 0755);
    }
  }
}

std::string DirName(const std::string& path) {
  const size_t slash = path.find_last_of('/');
  return slash == std::string::npos ? "." : path.substr(0, slash);
}

// Writes each line to stdout and to the log file.
class Logger {
 public:
  explicit Logger(const std::string& path) : file_(path) {}

  void Write(const std::string& line) {
    std::printf("%s\n", line.c_str());
    if (file_) file_ << line << "\n";
  }

 private:
  std::ofstream file_;
};

double SnrDb(double signal_energy, double error_energy) {
  if (signal_energy <= 0.0) return 0.0;
  if (error_energy <= 0.0) return 200.0;
  return 10.0 * std::log10(signal_energy / error_energy);
}

int Run(const Options& options) {
  MakeDirs(DirName(options.log_path));
  Logger logger(options.log_path);
  char line[512];
  std::string error;

  SignalBatch noisy;
  if (!ReadSignalBatch(options.input_path, &noisy, &error)) {
    logger.Write("Error: " + error);
    return 1;
  }
  SignalBatch clean;
  const bool has_clean = !options.clean_path.empty();
  if (has_clean) {
    if (!ReadSignalBatch(options.clean_path, &clean, &error)) {
      logger.Write("Error: " + error);
      return 1;
    }
    if (clean.count != noisy.count || clean.length != noisy.length) {
      logger.Write("Error: clean and noisy batches have different sizes");
      return 1;
    }
  }

  cudaDeviceProp prop;
  const cudaError_t prop_status = cudaGetDeviceProperties(&prop, 0);
  if (prop_status != cudaSuccess) {
    logger.Write(std::string("CUDA error: ") + cudaGetErrorString(prop_status));
    return 1;
  }
  const int count = noisy.count;
  const int length = noisy.length;
  const float rate = noisy.sample_rate;
  std::snprintf(line, sizeof(line), "GPU: %s (compute %d.%d, %d SMs)",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);
  logger.Write(line);
  std::snprintf(line, sizeof(line),
                "Dataset: %d signals x %d samples @ %.0f Hz (%.2f s each, "
                "%.2f M samples total)",
                count, length, rate, length / rate,
                static_cast<double>(count) * length / 1.0e6);
  logger.Write(line);
  std::snprintf(line, sizeof(line),
                "Settings: threshold %.1f x mean power | streams %d | block %d",
                options.params.threshold_factor, options.params.num_streams,
                options.params.block_size);
  logger.Write(line);

  SignalBatch denoised;
  denoised.count = count;
  denoised.length = length;
  denoised.sample_rate = rate;
  denoised.samples.resize(noisy.samples.size());
  std::vector<SignalStats> stats;
  float gpu_ms = 0.0f;
  if (!DenoiseOnGpu(options.params, count, length, noisy.samples.data(),
                    has_clean ? clean.samples.data() : nullptr,
                    denoised.samples.data(), &stats, &gpu_ms, &error)) {
    logger.Write("GPU error: " + error);
    return 1;
  }

  MakeDirs(DirName(options.metrics_path));
  std::ofstream csv(options.metrics_path);
  csv << "signal,snr_in_db,snr_out_db,snr_gain_db,dominant_freq_hz,kept_bins\n";
  double sum_in = 0.0;
  double sum_out = 0.0;
  int improved = 0;
  long long total_kept = 0;
  for (int i = 0; i < count; ++i) {
    const SignalStats& s = stats[i];
    const double snr_in = SnrDb(s.clean_energy, s.noisy_error_energy);
    const double snr_out = SnrDb(s.clean_energy, s.denoised_error_energy);
    const double freq = static_cast<double>(s.dominant_bin) * rate / length;
    sum_in += snr_in;
    sum_out += snr_out;
    total_kept += s.kept_bins;
    if (snr_out > snr_in) ++improved;
    std::snprintf(line, sizeof(line), "%d,%.3f,%.3f,%.3f,%.2f,%d", i, snr_in,
                  snr_out, snr_out - snr_in, freq, s.kept_bins);
    csv << line << "\n";
    if (i < 5) {
      std::snprintf(line, sizeof(line),
                    "signal %3d | SNR in %6.2f dB -> out %6.2f dB (gain %+6.2f "
                    "dB) | dominant %7.1f Hz | kept bins %d",
                    i, snr_in, snr_out, snr_out - snr_in, freq, s.kept_bins);
      logger.Write(line);
    }
  }
  if (count > 5) {
    std::snprintf(line, sizeof(line), "... %d more signals in %s", count - 5,
                  options.metrics_path.c_str());
    logger.Write(line);
  }

  MakeDirs(DirName(options.output_path));
  if (!WriteSignalBatch(options.output_path, denoised)) {
    logger.Write("Error: could not write " + options.output_path);
    return 1;
  }

  logger.Write("---------------- Summary ----------------");
  std::snprintf(line, sizeof(line), "Signals processed in one run: %d", count);
  logger.Write(line);
  std::snprintf(line, sizeof(line),
                "GPU pipeline time (H2D + FFT + kernels + IFFT + D2H): %.3f ms",
                gpu_ms);
  logger.Write(line);
  std::snprintf(line, sizeof(line), "GPU throughput: %.1f M samples/s",
                static_cast<double>(count) * length / 1.0e6 / (gpu_ms / 1000.0));
  logger.Write(line);
  std::snprintf(line, sizeof(line), "Average kept frequency bins per signal: %.1f of %d",
                static_cast<double>(total_kept) / count, length / 2 + 1);
  logger.Write(line);
  if (has_clean) {
    std::snprintf(line, sizeof(line),
                  "Average SNR: %.2f dB in -> %.2f dB out (average gain %.2f dB)",
                  sum_in / count, sum_out / count, (sum_out - sum_in) / count);
    logger.Write(line);
    std::snprintf(line, sizeof(line), "Signals improved: %d/%d", improved, count);
    logger.Write(line);
  }

  if (options.verify_cpu) {
    if (!IsPowerOfTwo(length)) {
      logger.Write("CPU check skipped: length is not a power of two");
    } else {
      std::vector<float> cpu_out(noisy.samples.size());
      std::vector<int> cpu_peak(count);
      const auto cpu_start = std::chrono::steady_clock::now();
      for (int i = 0; i < count; ++i) {
        const size_t offset = static_cast<size_t>(i) * length;
        CpuDenoiseSignal(noisy.samples.data() + offset, length,
                         options.params.threshold_factor,
                         cpu_out.data() + offset, &cpu_peak[i]);
      }
      const double cpu_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - cpu_start)
                                .count();
      double max_diff = 0.0;
      for (size_t j = 0; j < cpu_out.size(); ++j) {
        max_diff = std::max(
            max_diff, static_cast<double>(std::fabs(cpu_out[j] - denoised.samples[j])));
      }
      int peaks_matched = 0;
      for (int i = 0; i < count; ++i) {
        if (cpu_peak[i] == stats[i].dominant_bin) ++peaks_matched;
      }
      std::snprintf(line, sizeof(line),
                    "CPU reference time: %.1f ms | GPU speedup: %.1fx", cpu_ms,
                    cpu_ms / gpu_ms);
      logger.Write(line);
      std::snprintf(line, sizeof(line),
                    "CPU vs GPU: max abs difference %.2e | dominant frequency "
                    "matched %d/%d",
                    max_diff, peaks_matched, count);
      logger.Write(line);
    }
  }
  logger.Write("Denoised signals written to " + options.output_path);
  return 0;
}

}  // namespace
}  // namespace gpudenoise

int main(int argc, char** argv) {
  gpudenoise::Options options;
  if (!gpudenoise::ParseArgs(argc, argv, &options)) {
    gpudenoise::PrintUsage(argv[0]);
    return 1;
  }
  return gpudenoise::Run(options);
}
