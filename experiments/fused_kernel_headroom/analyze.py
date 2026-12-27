"""Plan 09 analysis: from the recorded calls to the summary tables.

Time of one call        = the largest of the 8 processes' host times of that call (the slowest GPU ends the operation).
Time of one launch      = median over the timed calls of that launch.
Time of an arm          = median over the launches of one shape and NCCL setting; minimum and maximum over launches are kept.
Collective alone        = the faster of the two NCCL settings.
GEMM alone              = the fastest of PyTorch's GEMM (both kinds of launches pooled) and Flux's GEMM-only kernel.
Sequential              = the faster of the two NCCL settings.
Lower bound             = max(collective alone, GEMM alone).
Saved by an arm         = (sequential - arm) / sequential.
Above the bound         = (arm - lower bound) / arm.

Usage: python analyze.py RESULTS_DIR      (reads headroom.jsonl; writes arm_times.csv, headroom_summary.csv, report_tables.md)
"""
import csv
import json
import os
import statistics
import sys
from collections import defaultdict

EQUAL_TOLERANCE = 0.02  # largest allowed difference from the sequential result, as a share of the largest value
OVERLAP_ARMS = {"fused_flux": "Fused (Flux)", "split_pieces_torch": "Split into pieces (PyTorch)"}


def loadRecords(resultsDirectory):
    with open(os.path.join(resultsDirectory, "headroom.jsonl")) as source:
        return [json.loads(line) for line in source]


def launchTimeMs(record):
    callTimesMs = [max(column) for column in zip(*record["timesMsPerProcess"])]
    return statistics.median(callTimesMs)


def ncclSetting(record):
    return "nccl_choice" if record["NCCL_MIN_CTAS"] is None else f"nccl_{record['NCCL_MIN_CTAS']}ctas"


def armTimes(records):
    """{(collective, rows, width, arm, setting): [launch times in ms]}"""
    launches = defaultdict(list)
    for record in records:
        key = (record["collective"], record["rows"], record["sliceWidth"], record["arm"], ncclSetting(record))
        launches[key].append(launchTimeMs(record))
    return launches


def resultChecks(records):
    """{(collective, arm): (launches checked, launches within tolerance, launches bitwise equal)}"""
    counts = defaultdict(lambda: [0, 0, 0])
    for record in records:
        if "maxAbsDifferencePerProcess" not in record:
            continue
        withinTolerance = all(difference <= EQUAL_TOLERANCE * value for difference, value in
                              zip(record["maxAbsDifferencePerProcess"], record["maxAbsValuePerProcess"]))
        entry = counts[(record["collective"], record["arm"])]
        entry[0] += 1
        entry[1] += int(withinTolerance)
        entry[2] += int(all(record["bitwiseEqualPerProcess"]))
    return counts


def fastest(launches, collective, rows, width, arms, settings):
    """Median launch time of the fastest (arm, setting) among the given ones, with its launch times and name."""
    candidates = [(statistics.median(launches[key]), launches[key], key[3], key[4])
                  for key in [(collective, rows, width, arm, setting) for arm in arms for setting in settings] if key in launches]
    return min(candidates) if candidates else None


def summarizeShapes(launches):
    settings = ["nccl_choice", "nccl_64ctas"]
    shapes = sorted({key[:3] for key in launches})
    summary = []
    for collective, rows, width in shapes:
        collectiveAlone = fastest(launches, collective, rows, width, ["collective_alone"], settings)
        gemmAlone = fastest(launches, collective, rows, width, ["gemm_alone_torch", "gemm_alone_flux"], settings)
        sequential = fastest(launches, collective, rows, width, ["sequential"], settings)
        row = {
            "collective": collective, "rows": rows, "sliceWidth": width, "payloadMiB": rows * 8192 * 2 // (1 << 20),
            "collectiveAloneMs": collectiveAlone[0], "collectiveAloneSetting": collectiveAlone[3],
            "gemmAloneMs": gemmAlone[0], "gemmAloneKernel": gemmAlone[2],
            "collectiveOverGemm": collectiveAlone[0] / gemmAlone[0],
            "sequentialMs": sequential[0], "sequentialSetting": sequential[3],
            "lowerBoundMs": max(collectiveAlone[0], gemmAlone[0]),
            "sequentialAboveBoundPercent": 100 * (sequential[0] - max(collectiveAlone[0], gemmAlone[0])) / sequential[0],
            "collective16BytesMs": fastest(launches, collective, rows, width, ["collective_16_bytes"], settings)[0],
            "gemmAloneTorchMs": fastest(launches, collective, rows, width, ["gemm_alone_torch"], settings)[0],
            "gemmAloneFluxMs": fastest(launches, collective, rows, width, ["gemm_alone_flux"], settings)[0],
        }
        for arm in OVERLAP_ARMS:
            times = launches.get((collective, rows, width, arm, "nccl_choice"))
            if not times:
                continue
            armMs = statistics.median(times)
            row[arm + "Ms"] = armMs
            row[arm + "MinMs"], row[arm + "MaxMs"] = min(times), max(times)
            row[arm + "SavedPercent"] = 100 * (row["sequentialMs"] - armMs) / row["sequentialMs"]
            row[arm + "AboveBoundPercent"] = 100 * (armMs - row["lowerBoundMs"]) / armMs
            row[arm + "AboveBoundMs"] = armMs - row["lowerBoundMs"]
        payloadGb = rows * 8192 * 2 / 1e9
        row["collectiveAloneGbPerS"] = payloadGb / (row["collectiveAloneMs"] / 1e3)
        # How the fused kernel's time relates to its own two parts (Flux's GEMM kernel, not the fastest GEMM).
        row["fusedMinusLargerPartMs"] = row["fused_fluxMs"] - max(row["collectiveAloneMs"], row["gemmAloneFluxMs"])
        row["fusedMinusFluxGemmMs"] = row["fused_fluxMs"] - row["gemmAloneFluxMs"]
        row["payloadOverFusedMinusFluxGemmGbPerS"] = payloadGb / (row["fusedMinusFluxGemmMs"] / 1e3)
        summary.append(row)
    return summary


def writeCsv(path, rows, columns):
    with open(path, "w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: (f"{row[column]:.6f}" if isinstance(row.get(column), float) else row.get(column, "")) for column in columns})


def armTimeRows(launches):
    rows = []
    for (collective, rowsCount, width, arm, setting), times in sorted(launches.items()):
        rows.append({"collective": collective, "rows": rowsCount, "sliceWidth": width, "arm": arm, "ncclSetting": setting,
                     "launches": len(times), "medianMs": statistics.median(times), "minMs": min(times), "maxMs": max(times)})
    return rows


def markdownTables(summary, launches, checks):
    lines = []
    for collective in ("allgather", "reducescatter"):
        rows = [row for row in summary if row["collective"] == collective]
        lines += [f"## {collective}", "", "Parts measured alone and the lower bound:", "",
                  "| Rows M | Slice width | Payload (MiB) | Collective alone (ms) | GEMM alone (ms) | Collective ÷ GEMM | Lower bound (ms) |",
                  "|---|---|---|---|---|---|---|"]
        for row in rows:
            lines.append(f"| {row['rows']} | {row['sliceWidth']} | {row['payloadMiB']} | {row['collectiveAloneMs']:.3f} | {row['gemmAloneMs']:.3f} | "
                         f"{row['collectiveOverGemm']:.2f} | {row['lowerBoundMs']:.3f} |")
        lines += ["", "Whole operation:", "",
                  "| Rows M | Slice width | Sequential (ms) | Split into pieces (ms) | Fused, Flux (ms) (min–max of 3 launches) | Fused: saved of sequential (%) | Fused: above bound (%) | Fused: above bound (ms) | Split: saved of sequential (%) | Split: above bound (%) |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for row in rows:
            lines.append(
                f"| {row['rows']} | {row['sliceWidth']} | {row['sequentialMs']:.3f} | {row['split_pieces_torchMs']:.3f} | "
                f"{row['fused_fluxMs']:.3f} ({row['fused_fluxMinMs']:.3f}–{row['fused_fluxMaxMs']:.3f}) | "
                f"{row['fused_fluxSavedPercent']:.1f} | {row['fused_fluxAboveBoundPercent']:.1f} | {row['fused_fluxAboveBoundMs']:.3f} | "
                f"{row['split_pieces_torchSavedPercent']:.1f} | {row['split_pieces_torchAboveBoundPercent']:.1f} |")
        lines += ["", "The fused kernel against its own two parts:", "",
                  "| Rows M | Slice width | Fused, Flux (ms) | GEMM alone, Flux (ms) | Collective alone (ms) | Fused − larger of the two parts (ms) | Fused − GEMM alone, Flux (ms) | Payload ÷ (fused − GEMM alone, Flux) (GB/s) | Payload ÷ collective alone (GB/s) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for row in rows:
            lines.append(f"| {row['rows']} | {row['sliceWidth']} | {row['fused_fluxMs']:.3f} | {row['gemmAloneFluxMs']:.3f} | {row['collectiveAloneMs']:.3f} | "
                         f"{row['fusedMinusLargerPartMs']:.3f} | {row['fusedMinusFluxGemmMs']:.3f} | {row['payloadOverFusedMinusFluxGemmGbPerS']:.0f} | "
                         f"{row['collectiveAloneGbPerS']:.0f} |")
        lines += ["", "Settings behind the fastest values:", "", "| Rows M | Slice width | Collective alone, NCCL's choice (ms) | Collective alone, 64 CTAs (ms) | Sequential, NCCL's choice (ms) | Sequential, 64 CTAs (ms) | GEMM alone, PyTorch (ms) | GEMM alone, Flux (ms) | Collective of 16 bytes (ms) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for row in rows:
            key = (collective, row["rows"], row["sliceWidth"])

            def cell(arm, setting):
                times = launches.get(key + (arm, setting))
                return f"{statistics.median(times):.3f}" if times else "n/a"
            lines.append(f"| {row['rows']} | {row['sliceWidth']} | {cell('collective_alone', 'nccl_choice')} | {cell('collective_alone', 'nccl_64ctas')} | "
                         f"{cell('sequential', 'nccl_choice')} | {cell('sequential', 'nccl_64ctas')} | {row['gemmAloneTorchMs']:.3f} | "
                         f"{row['gemmAloneFluxMs']:.3f} | {row['collective16BytesMs']:.3f} |")
        lines.append("")
    lines += ["## result checks", "", "| Collective | Arm | Launches checked | Within 2% of the largest value | Bitwise equal |", "|---|---|---|---|---|"]
    for (collective, arm), (checked, within, bitwise) in sorted(checks.items()):
        lines.append(f"| {collective} | {arm} | {checked} | {within} | {bitwise} |")
    return "\n".join(lines) + "\n"


def main():
    resultsDirectory = sys.argv[1]
    records = loadRecords(resultsDirectory)
    launches = armTimes(records)
    summary = summarizeShapes(launches)
    checks = resultChecks(records)
    writeCsv(os.path.join(resultsDirectory, "arm_times.csv"), armTimeRows(launches),
             ["collective", "rows", "sliceWidth", "arm", "ncclSetting", "launches", "medianMs", "minMs", "maxMs"])
    summaryColumns = ["collective", "rows", "sliceWidth", "payloadMiB", "collectiveAloneMs", "collectiveAloneSetting", "gemmAloneMs",
                      "gemmAloneKernel", "collectiveOverGemm", "lowerBoundMs", "sequentialMs", "sequentialSetting", "sequentialAboveBoundPercent", "collective16BytesMs",
                      "gemmAloneTorchMs", "gemmAloneFluxMs", "collectiveAloneGbPerS", "fusedMinusLargerPartMs", "fusedMinusFluxGemmMs",
                      "payloadOverFusedMinusFluxGemmGbPerS"]
    for arm in OVERLAP_ARMS:
        summaryColumns += [arm + "Ms", arm + "MinMs", arm + "MaxMs", arm + "SavedPercent", arm + "AboveBoundPercent", arm + "AboveBoundMs"]
    writeCsv(os.path.join(resultsDirectory, "headroom_summary.csv"), summary, summaryColumns)
    with open(os.path.join(resultsDirectory, "report_tables.md"), "w") as target:
        target.write(markdownTables(summary, launches, checks))
    print(f"{len(records)} records, {len(launches)} arm settings, {len(summary)} shapes")


if __name__ == "__main__":
    main()
