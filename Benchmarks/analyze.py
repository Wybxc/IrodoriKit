#!/usr/bin/env python3
"""Pair benchmark trials with macmon JSONL. No third-party Python dependencies."""
import argparse
import csv
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
from statistics import mean, median


def read_jsonl(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def window(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def duration(d):
    return d["end"] - d["start"]


def summarize(trial, power):
    stages = trial["stages"]
    elapsed = trial["elapsed"]
    wall = trial["startEpoch"]
    offset = wall - trial["uptime"]
    hops = [(s["decode"]["start"] + offset, s["decode"]["end"] + offset) for s in stages]
    gpu = [(s["encode"]["start"] + offset, s["sample"]["end"] + offset) for s in stages]
    # A DiT micro-batch shares a single device interval across all its rows.
    gpu = list(dict.fromkeys(gpu))
    overlap = sum(window(d, g) for d in hops for g in gpu)
    row = dict(precision=stages[0]["precision"], decoder=trial["decoder"], pair=trial["pair"],
               mode=trial["mode"], count=len(stages), elapsed_s=elapsed, audio_s=trial["audioSeconds"],
               rtf=elapsed / trial["audioSeconds"], overlap_ms=1000*overlap,
               first_ms=1000*(stages[0]["decode"]["end"] - trial["uptime"]))
    for key in ["prepare", "adapter", "encode", "duration", "sample", "decode"]:
        row[key+"_ms"] = mean(duration(s[key]) for s in stages)*1000
    # Compute the time on the critical path of a batch. In the common
    # sampler-bound case, elapsed = MLX + final decode + remaining gaps.
    mlx = [end - start for start, end in gpu]
    decode = [duration(s["decode"]) for s in stages]
    row.update(mlx_total_ms=1000*sum(mlx), mlx_first_ms=1000*mlx[0],
               mlx_last_ms=1000*mlx[-1], last_decode_ms=1000*decode[-1],
               prior_decode_ms=1000*sum(decode[:-1]),
               other_ms=1000*(elapsed-sum(mlx)-decode[-1]))
    # Path assignment counts useful Stage 3 positions, excluding both halos.
    paths = [s["stage3"] for s in stages if s.get("stage3")]
    row.update(run=trial.get("run"), family=trial.get("family"), generator=trial.get("generator"),
               steps=trial.get("steps"), gpu_target=trial.get("gpuDecodeFraction"),
               ane_width=paths[0]["aneWidth"] if paths else None,
               gpu_assigned=None, ane_windows=None, gpu_windows=None, ane_path_ms=None, gpu_path_ms=None)
    if paths:
        if len(paths) != len(stages):
            raise ValueError("Incomplete Stage 3 metrics")
        total = sum(s["frames"] for s in stages)
        assigned = sum(s["frames"] * d["assignedGPUFraction"] for s, d in zip(stages, paths))
        row.update(gpu_assigned=assigned / total,
                   ane_windows=sum(d["aneWindows"] for d in paths),
                   gpu_windows=sum(d["gpuWindows"] for d in paths),
                   ane_path_ms=1000*sum(d["aneSeconds"] for d in paths),
                   gpu_path_ms=1000*sum(d["gpuSeconds"] for d in paths))
    if not power:
        return row

    # Each macmon reading describes the interval ending at its timestamp.
    # Apportion partial boundary samples rather than counting them twice.
    total = active = freq = gpu_busy = p_freq = 0
    keys = ("cpu_power", "gpu_power", "ane_power", "chip_power", "ram_power")
    energy = dict.fromkeys(keys, 0.0)
    paired = 0
    for a, b, sample in power:
        dt = window((wall, wall+elapsed), (a, b))
        if not dt:
            continue
        total += dt
        for key in keys:
            energy[key] += dt * sample[key]
        # Average only the GPU portion of each trial. Including serial
        # decode gaps would bias frequency towards the pipeline.
        busy = sum(window((a, b), g) for g in gpu)
        active += busy
        freq += busy * sample["gpu_freq_mhz"]
        gpu_busy += busy * sample["gpu_active_ratio"]
        p_freq += dt * sample["pcpu_freq_mhz"]
        if sample["gpu_active_ratio"] > 0.25 and sample["ane_power"] > 0.05:
            paired += dt
    if total < elapsed * 0.98 or active == 0:
        raise ValueError("Power log does not cover trial")
    row.update({k.replace("_power", "_w"): v / total for k, v in energy.items()})
    row.update(gpu_mhz=freq/active, gpu_active_pct=100*gpu_busy/active,
               pcpu_mhz=p_freq/total, chip_j_per_s=energy["chip_power"]/trial["audioSeconds"],
               gpu_ane_coactive_s=paired)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path)
    parser.add_argument("--power", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    samples = []
    if args.power:
        previous = None
        for sample in read_jsonl(args.power):
            t = datetime.fromisoformat(sample["timestamp"].replace("Z", "+00:00")).timestamp()
            if previous is not None:
                samples.append((previous, t, sample))
            previous = t
    rows = [summarize(t, samples) for t in read_jsonl(args.trials) if t["pair"] >= 0]
    if not rows:
        raise SystemExit("No measured trials yet")
    if args.csv:
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    keys = ("precision", "decoder", "family", "generator", "steps", "count", "gpu_target", "ane_width")
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    for group, trials in groups.items():
        print(", ".join(f"{key}={value}" for key, value in zip(keys, group) if value is not None))
        report(keys, trials)


def report(keys, rows):
    # Repeated runs restart pair numbering. Never overwrite a previous pair.
    grouped = defaultdict(lambda: {"serial": [], "pipeline": []})
    for row in rows:
        grouped[row["run"], row["pair"]][row["mode"]].append(row)
    pairs = []
    for modes in grouped.values():
        if len(modes["serial"]) != len(modes["pipeline"]):
            raise ValueError("Incomplete pair within a run and decoder configuration")
        pairs.extend(zip(modes["serial"], modes["pipeline"]))

    def values(mode, key):
        index = 0 if mode == "serial" else 1
        return [pair[index][key] for pair in pairs]
    print(f"{len(pairs)} measured pairs. Means for serial and pipeline.")
    for key in rows[0]:
        if key in keys or key in ("run", "pair", "mode") or rows[0][key] is None:
            continue
        a, b = values("serial", key), values("pipeline", key)
        print(f"{key:<20} {mean(a):>10.4f} {mean(b):>10.4f}")
    def delta(key):
        return mean(values("pipeline", key)) - mean(values("serial", key))
    print(f"Per batch: {delta('other_ms'):+.1f} ms other, {delta('mlx_total_ms'):+.1f} ms MLX, "
          f"{delta('last_decode_ms'):+.1f} ms final decode = {1000*delta('elapsed_s'):+.1f} ms")
    reductions = [100*(1-y/x) for x, y in zip(values("serial","elapsed_s"), values("pipeline","elapsed_s"))]
    print("Paired %:", [round(x, 2) for x in reductions], "median", round(median(reductions), 2),
          "pipeline wins", sum(r > 0 for r in reductions))


if __name__ == "__main__":
    main()
