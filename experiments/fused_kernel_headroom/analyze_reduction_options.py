"""E9.3 of plan 09: GEMM + ReduceScatter with Flux's two ways of adding the 8 partial results.

Every number is computed inside one variant (data type and place of the addition), from that variant's own launches:
  time of an arm   = median over the 3 launches of the launch time (see analyze.py)
  GEMM alone       = the faster of PyTorch's GEMM and Flux's GEMM kernel
  lower bound      = max(collective alone, GEMM alone)
  saved            = (sequential - fused) / sequential
  above the bound  = (fused - lower bound) / fused
NCCL's CTA count is 64 in every launch.

Usage: python analyze_reduction_options.py RESULTS_DIR
       (reads reduction_options.jsonl; writes reduction_options_summary.csv and reduction_options_tables.md)
"""
import json
import os
import statistics
import sys
from collections import defaultdict

from analyze import EQUAL_TOLERANCE, launchTimeMs, writeCsv

VARIANTS = [(("bfloat16", False), "bfloat16, separate adding step"),
            (("float16", False), "float16, separate adding step"),
            (("float16", True), "float16, adding inside the kernel")]


def loadLaunches(resultsDirectory):
    """{(variant, rows, width, arm): [launch times in ms]} and the result checks per variant."""
    launches = defaultdict(list)
    checks = defaultdict(lambda: [0, 0])
    with open(os.path.join(resultsDirectory, "reduction_options.jsonl")) as source:
        for line in source:
            record = json.loads(line)
            variant = (record["dtype"], record["fluxFuseReduction"])
            launches[(variant, record["rows"], record["sliceWidth"], record["arm"])].append(launchTimeMs(record))
            if record["arm"] == "fused_flux":
                within = all(difference <= EQUAL_TOLERANCE * value for difference, value in
                             zip(record["maxAbsDifferencePerProcess"], record["maxAbsValuePerProcess"]))
                checks[variant][0] += 1
                checks[variant][1] += int(within)
    return launches, checks


def summarize(launches):
    summary = []
    shapes = sorted({key[1:3] for key in launches})
    for variant, variantName in VARIANTS:
        for rows, width in shapes:
            def median(arm):
                times = launches.get((variant, rows, width, arm))
                return statistics.median(times) if times else None
            fusedTimes = launches[(variant, rows, width, "fused_flux")]
            payloadGb = rows * 8192 * 2 / 1e9
            row = {"variant": variantName, "dtype": variant[0], "addingInsideKernel": variant[1], "rows": rows, "sliceWidth": width,
                   "payloadMiB": rows * 8192 * 2 // (1 << 20), "launches": len(fusedTimes),
                   "collectiveAloneMs": median("collective_alone"), "gemmAloneTorchMs": median("gemm_alone_torch"),
                   "gemmAloneFluxMs": median("gemm_alone_flux"), "sequentialMs": median("sequential"),
                   "splitPiecesMs": median("split_pieces_torch"),
                   "fusedMs": median("fused_flux"), "fusedMinMs": min(fusedTimes), "fusedMaxMs": max(fusedTimes)}
            row["gemmAloneMs"] = min(row["gemmAloneTorchMs"], row["gemmAloneFluxMs"])
            row["lowerBoundMs"] = max(row["collectiveAloneMs"], row["gemmAloneMs"])
            row["fusedSavedPercent"] = 100 * (row["sequentialMs"] - row["fusedMs"]) / row["sequentialMs"]
            row["fusedAboveBoundPercent"] = 100 * (row["fusedMs"] - row["lowerBoundMs"]) / row["fusedMs"]
            row["fusedOverSequential"] = row["fusedMs"] / row["sequentialMs"]
            row["fusedMinusFluxGemmMs"] = row["fusedMs"] - row["gemmAloneFluxMs"]
            row["payloadOverFusedMinusFluxGemmGbPerS"] = payloadGb / (row["fusedMinusFluxGemmMs"] / 1e3)
            summary.append(row)
    return summary


def markdownTables(summary, checks):
    lines = ["Fused kernel (Flux) per variant, times in ms:", "",
             "| Rows M | Slice width | Payload (MiB) | Variant | Sequential | Lower bound | Fused (min–max of 3 launches) | Fused ÷ sequential | Fused: saved of sequential (%) | Fused: above bound (%) | Fused − GEMM alone, Flux | Payload ÷ (fused − GEMM alone, Flux) (GB/s) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in sorted(summary, key=lambda r: (r["rows"], r["sliceWidth"], [name for _, name in VARIANTS].index(r["variant"]))):
        lines.append(f"| {row['rows']} | {row['sliceWidth']} | {row['payloadMiB']} | {row['variant']} | {row['sequentialMs']:.3f} | {row['lowerBoundMs']:.3f} | "
                     f"{row['fusedMs']:.3f} ({row['fusedMinMs']:.3f}–{row['fusedMaxMs']:.3f}) | {row['fusedOverSequential']:.2f} | "
                     f"{row['fusedSavedPercent']:.1f} | {row['fusedAboveBoundPercent']:.1f} | {row['fusedMinusFluxGemmMs']:.3f} | "
                     f"{row['payloadOverFusedMinusFluxGemmGbPerS']:.0f} |")
    lines += ["", "Parts alone per variant, times in ms:", "",
              "| Rows M | Slice width | Variant | Collective alone | GEMM alone, PyTorch | GEMM alone, Flux | Split into pieces (PyTorch) |", "|---|---|---|---|---|---|---|"]
    for row in sorted(summary, key=lambda r: (r["rows"], r["sliceWidth"], [name for _, name in VARIANTS].index(r["variant"]))):
        split = f"{row['splitPiecesMs']:.3f}" if row["splitPiecesMs"] is not None else "not run"
        lines.append(f"| {row['rows']} | {row['sliceWidth']} | {row['variant']} | {row['collectiveAloneMs']:.3f} | {row['gemmAloneTorchMs']:.3f} | "
                     f"{row['gemmAloneFluxMs']:.3f} | {split} |")
    lines += ["", "Range over the 9 shapes per variant:", "",
              "| Variant | Fused ÷ sequential | Fused: above bound (%) | Payload ÷ (fused − GEMM alone, Flux) (GB/s) | Shapes where fused is faster than sequential |", "|---|---|---|---|---|"]
    for _, variantName in VARIANTS:
        rows = [row for row in summary if row["variant"] == variantName]
        ratios = [row["fusedOverSequential"] for row in rows]
        above = [row["fusedAboveBoundPercent"] for row in rows]
        rates = [row["payloadOverFusedMinusFluxGemmGbPerS"] for row in rows]
        lines.append(f"| {variantName} | {min(ratios):.2f}–{max(ratios):.2f} | {min(above):.1f}–{max(above):.1f} | {min(rates):.0f}–{max(rates):.0f} | "
                     f"{sum(ratio < 1 for ratio in ratios)} of {len(rows)} |")
    lines += ["", "Result checks (fused arm against the sequential result):", "", "| Variant | Launches checked | Within 2% of the largest value |", "|---|---|---|"]
    for variant, variantName in VARIANTS:
        lines.append(f"| {variantName} | {checks[variant][0]} | {checks[variant][1]} |")
    return "\n".join(lines) + "\n"


def main():
    resultsDirectory = sys.argv[1]
    launches, checks = loadLaunches(resultsDirectory)
    summary = summarize(launches)
    columns = ["variant", "dtype", "addingInsideKernel", "rows", "sliceWidth", "payloadMiB", "launches", "collectiveAloneMs", "gemmAloneTorchMs",
               "gemmAloneFluxMs", "gemmAloneMs", "lowerBoundMs", "sequentialMs", "splitPiecesMs", "fusedMs", "fusedMinMs", "fusedMaxMs",
               "fusedOverSequential", "fusedSavedPercent", "fusedAboveBoundPercent", "fusedMinusFluxGemmMs", "payloadOverFusedMinusFluxGemmGbPerS"]
    writeCsv(os.path.join(resultsDirectory, "reduction_options_summary.csv"), summary, columns)
    with open(os.path.join(resultsDirectory, "reduction_options_tables.md"), "w") as target:
        target.write(markdownTables(summary, checks))
    print(f"{len(launches)} arm settings, {len(summary)} rows")


if __name__ == "__main__":
    main()
