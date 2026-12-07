#!/usr/bin/env python3
"""Turns gpu_denoise output into proof artifacts using only the standard
library: WAV files to listen to, CSV sample dumps, PNG plots, a threshold
sweep table and a text summary."""
import array
import csv
import glob
import os
import re
import struct
import wave
import zlib


def read_batch(path):
    with open(path, "rb") as f:
        if f.read(4) != b"SIGB":
            raise ValueError(path + " is not a signal batch")
        count, length, rate = struct.unpack("<iif", f.read(12))
        data = array.array("f")
        data.fromfile(f, count * length)
    return count, length, rate, data


def write_png(path, width, height, pixels):
    raw = b"".join(b"\x00" + bytes(pixels[y * width:(y + 1) * width])
                   for y in range(height))

    def chunk(tag, body):
        return (struct.pack(">I", len(body)) + tag + body +
                struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)


class Canvas:
    def __init__(self, width, height):
        self.width, self.height = width, height
        self.pixels = bytearray([255]) * (width * height)

    def set(self, x, y, value):
        if 0 <= x < self.width and 0 <= y < self.height:
            self.pixels[y * self.width + x] = value

    def line(self, x0, y0, x1, y1, value):
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
        err = dx + dy
        while True:
            self.set(x0, y0, value)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy

    def rect(self, x0, y0, x1, y1, value):
        self.line(x0, y0, x1, y0, value)
        self.line(x1, y0, x1, y1, value)
        self.line(x1, y1, x0, y1, value)
        self.line(x0, y1, x0, y0, value)

    def save(self, path):
        write_png(path, self.width, self.height, self.pixels)
        print("Wrote", path)


def plot_wave(canvas, x0, y0, w, h, values, scale):
    canvas.rect(x0, y0, x0 + w - 1, y0 + h - 1, 170)
    mid = y0 + h // 2
    canvas.line(x0, mid, x0 + w - 1, mid, 225)
    prev = None
    n = len(values)
    for i, v in enumerate(values):
        x = x0 + i * (w - 1) // max(1, n - 1)
        y = mid - int(v / scale * (h // 2 - 3))
        if prev is not None:
            canvas.line(prev[0], prev[1], x, y, 0)
        prev = (x, y)


def write_wav(path, samples, rate, peak):
    frames = array.array("h", (max(-32767, min(32767, int(s / peak * 30000)))
                               for s in samples))
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(rate))
        w.writeframes(frames.tobytes())


def mean(values):
    return sum(values) / len(values) if values else 0.0


def main():
    os.makedirs("results/audio", exist_ok=True)
    os.makedirs("docs", exist_ok=True)
    _, length, rate, noisy = read_batch("data/noisy.sig")
    _, _, _, clean = read_batch("data/clean.sig")
    count, _, _, den = read_batch("results/denoised.sig")
    examples = [0, 1, 2]

    # Audio + CSV samples for a few signals (listen to these in the demo).
    for s in examples:
        a, b = s * length, (s + 1) * length
        peak = max(abs(v) for v in noisy[a:b]) or 1.0
        write_wav("results/audio/signal%02d_1_noisy.wav" % s, noisy[a:b], rate, peak)
        write_wav("results/audio/signal%02d_2_denoised_gpu.wav" % s, den[a:b], rate, peak)
        write_wav("results/audio/signal%02d_3_clean_reference.wav" % s, clean[a:b], rate, peak)
        with open("results/signal%02d_samples.csv" % s, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["sample", "noisy_input", "gpu_denoised_output", "clean_reference"])
            for n in range(2048):
                writer.writerow([n, "%.5f" % noisy[a + n], "%.5f" % den[a + n],
                                 "%.5f" % clean[a + n]])
    print("Wrote WAV files to results/audio/ and sample CSVs to results/")

    # Waveforms: one row per example signal; columns noisy | denoised | clean.
    pw, ph, gap = 420, 120, 12
    canvas = Canvas(3 * (pw + gap) + gap, len(examples) * (ph + gap) + gap)
    for r, s in enumerate(examples):
        a = s * length
        cols = [noisy[a:a + 500], den[a:a + 500], clean[a:a + 500]]
        scale = max(abs(v) for v in cols[0]) or 1.0
        for c, values in enumerate(cols):
            plot_wave(canvas, gap + c * (pw + gap), gap + r * (ph + gap), pw, ph,
                      values, scale)
    canvas.save("docs/waveforms_noisy_denoised_clean.png")

    # SNR per signal: gray = before, black = after (higher is better).
    rows = list(csv.DictReader(open("results/metrics.csv")))
    snr_in = [float(r["snr_in_db"]) for r in rows]
    snr_out = [float(r["snr_out_db"]) for r in rows]
    width, height = 900, 320
    canvas = Canvas(width, height)
    lo, hi = min(snr_in + [-10.0]), max(snr_out + [30.0])

    def ymap(v):
        return int(height - 12 - (v - lo) / (hi - lo) * (height - 24))

    canvas.rect(0, 0, width - 1, height - 1, 170)
    canvas.line(0, ymap(0.0), width - 1, ymap(0.0), 200)
    for i in range(len(rows)):
        x = 10 + i * (width - 20) // max(1, len(rows) - 1)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                canvas.set(x + dx, ymap(snr_in[i]) + dy, 150)
                canvas.set(x + dx, ymap(snr_out[i]) + dy, 0)
    canvas.save("docs/snr_before_after.png")

    # Dominant-frequency accuracy against the known ground truth.
    truth = {int(r["signal"]): float(r["strongest_freq_hz"])
             for r in csv.DictReader(open("data/signals_meta.csv"))}
    errors = [abs(float(r["dominant_freq_hz"]) - truth[int(r["signal"])]) for r in rows]
    within = sum(1 for e in errors if e <= 2.0)

    # Threshold sweep table.
    sweep = []
    for path in glob.glob("results/metrics_t*.csv"):
        match = re.search(r"metrics_t([0-9.]+)\.csv$", path)
        if not match:
            continue
        rs = list(csv.DictReader(open(path)))
        sweep.append((float(match.group(1)),
                      mean([float(r["snr_out_db"]) for r in rs]),
                      mean([float(r["snr_gain_db"]) for r in rs]),
                      mean([float(r["kept_bins"]) for r in rs])))
    sweep.sort()
    with open("results/threshold_sweep.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["threshold_factor", "mean_snr_out_db", "mean_gain_db",
                         "mean_kept_bins"])
        for t, out, gain, kept in sweep:
            writer.writerow(["%.0f" % t, "%.2f" % out, "%.2f" % gain, "%.1f" % kept])

    lines = [
        "Signals: %d x %d samples @ %.0f Hz" % (count, length, rate),
        "Average SNR before: %.2f dB" % mean(snr_in),
        "Average SNR after:  %.2f dB" % mean(snr_out),
        "Average gain:       %.2f dB" % (mean(snr_out) - mean(snr_in)),
        "Signals improved:   %d/%d" % (sum(1 for a, b in zip(snr_in, snr_out) if b > a), len(rows)),
        "Dominant frequency within 2 Hz of the truth: %d/%d" % (within, len(rows)),
        "Threshold sweep (factor: mean SNR out, mean gain, kept bins):",
    ] + ["  %4.0f: %6.2f dB, %+6.2f dB, %6.1f bins" % s for s in sweep]
    with open("results/summary.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
