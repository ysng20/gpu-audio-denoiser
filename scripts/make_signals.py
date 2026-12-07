#!/usr/bin/env python3
"""Generates the dataset: a batch of synthetic audio signals.

Each signal is 2-4 sine tones (80-3000 Hz) buried in white noise with a
random SNR between -5 and +5 dB. Writes data/clean.sig, data/noisy.sig and
data/signals_meta.csv (true tone frequencies, used to check the GPU result).
"""
import argparse
import array
import csv
import math
import os
import random
import struct


def write_batch(path, count, length, sample_rate, samples):
    with open(path, "wb") as f:
        f.write(b"SIGB")
        f.write(struct.pack("<iif", count, length, sample_rate))
        samples.tofile(f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--length", type=int, default=16384)
    parser.add_argument("--sample-rate", type=float, default=16000.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs("data", exist_ok=True)
    rnd = random.Random(args.seed)
    two_pi = 2.0 * math.pi
    clean = array.array("f")
    noisy = array.array("f")
    meta = []
    for s in range(args.count):
        num_tones = rnd.randint(2, 4)
        tones = [(rnd.uniform(80.0, 3000.0), rnd.uniform(0.2, 0.6),
                  rnd.uniform(0.0, two_pi)) for _ in range(num_tones)]
        snr_db = rnd.uniform(-5.0, 5.0)
        signal = [0.0] * args.length
        for freq, amp, phase in tones:
            w = two_pi * freq / args.sample_rate
            for n in range(args.length):
                signal[n] += amp * math.sin(w * n + phase)
        power = sum(x * x for x in signal) / args.length
        sigma = math.sqrt(power / (10.0 ** (snr_db / 10.0)))
        gauss = rnd.gauss
        clean.extend(signal)
        noisy.extend(x + gauss(0.0, sigma) for x in signal)
        strongest = max(tones, key=lambda t: t[1])
        meta.append([s, num_tones, "%.2f" % strongest[0], "%.2f" % snr_db,
                     ";".join("%.1f" % t[0] for t in tones)])
        if (s + 1) % 64 == 0:
            print("  generated %d/%d signals" % (s + 1, args.count))

    write_batch("data/clean.sig", args.count, args.length, args.sample_rate, clean)
    write_batch("data/noisy.sig", args.count, args.length, args.sample_rate, noisy)
    with open("data/signals_meta.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["signal", "num_tones", "strongest_freq_hz",
                         "target_snr_db", "all_freqs_hz"])
        writer.writerows(meta)
    print("Wrote data/clean.sig, data/noisy.sig and data/signals_meta.csv "
          "(%d signals x %d samples)" % (args.count, args.length))


if __name__ == "__main__":
    main()
