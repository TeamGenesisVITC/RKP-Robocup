#!/usr/bin/env python3
"""Parse Sugar Sense [CSV_ROW] telemetry into a nine-column CSV dataset.

Usage:
    python parse_csv_rows.py serial_log.txt            # parse a CoolTerm log
    python parse_csv_rows.py serial_log.txt -o out.csv
    type log.txt | python parse_csv_rows.py -          # stdin

Columns (spec section 6.5.4):
    Measurement_ID, TCRT_Voltage_Raw_V, TCRT_Voltage_Effective_V,
    PPG_Ratio_Raw_pct, PPG_Ratio_Clamped_pct, Heart_Rate_bpm,
    Melanin_Index, Skin_Thickness_mm, Estimated_BGL_mg_dL
"""
import argparse
import csv
import sys

HEADER = [
    "Measurement_ID",
    "TCRT_Voltage_Raw_V",
    "TCRT_Voltage_Effective_V",
    "PPG_Ratio_Raw_pct",
    "PPG_Ratio_Clamped_pct",
    "Heart_Rate_bpm",
    "Melanin_Index",
    "Skin_Thickness_mm",
    "Estimated_BGL_mg_dL",
]
TAG = "[CSV_ROW]"


def rows_from(lines):
    for line in lines:
        idx = line.find(TAG)
        if idx < 0:
            continue
        fields = line[idx + len(TAG):].strip().split(",")
        if len(fields) != len(HEADER):
            print(f"skip malformed row: {line.strip()}", file=sys.stderr)
            continue
        yield fields


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("logfile", help="serial capture file, or '-' for stdin")
    ap.add_argument("-o", "--out", default="sugar_sense_dataset.csv")
    args = ap.parse_args()

    src = sys.stdin if args.logfile == "-" else open(args.logfile, "r",
                                                    encoding="utf-8",
                                                    errors="replace")
    with src:
        rows = list(rows_from(src))

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(HEADER)
        writer.writerows(rows)
    print(f"{len(rows)} measurement rows -> {args.out}")


if __name__ == "__main__":
    main()
