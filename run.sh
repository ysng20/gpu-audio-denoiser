#!/usr/bin/env bash
# Builds gpu_denoise, generates the dataset, runs the main experiment plus a
# threshold sweep and a streams comparison, then builds the report artifacts.
set -euo pipefail
cd "$(dirname "$0")"

make build
python3 scripts/make_signals.py --count 256 --length 16384 \
    --sample-rate 16000 --seed 42

# Main run: 256 signals, 4 CUDA streams, CPU verification.
./bin/gpu_denoise --input data/noisy.sig --clean data/clean.sig \
    --output results/denoised.sig --metrics results/metrics.csv \
    --log logs/run_main.txt --threshold 8 --streams 4 --block 256 --verify-cpu
cp results/metrics.csv results/metrics_t8.csv

# Experiment 1: how the gate threshold changes the output quality.
for t in 4 16 32; do
  ./bin/gpu_denoise --input data/noisy.sig --clean data/clean.sig \
      --output "results/denoised_t${t}.sig" \
      --metrics "results/metrics_t${t}.csv" \
      --log "logs/run_threshold_${t}.txt" --threshold "${t}"
done

# Experiment 2: one CUDA stream instead of four.
./bin/gpu_denoise --input data/noisy.sig --clean data/clean.sig \
    --output results/denoised_1stream.sig \
    --metrics results/metrics_1stream.csv \
    --log logs/run_1_stream.txt --streams 1

python3 scripts/make_report.py
echo "All done. See logs/, results/ and docs/."
