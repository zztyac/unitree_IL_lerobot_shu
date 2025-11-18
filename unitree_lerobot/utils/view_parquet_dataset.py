#!/usr/bin/env python3
"""
Quickly inspect the Parquet dataset produced by convert_unitree_json_to_lerobot.py.

Usage example:
    python unitree_lerobot/utils/view_parquet_dataset.py \
    --chunk-dir /Users/zzz/Desktop/unitree/lerobot_datasets/zty/test_1115/data/chunk-000 \
    --limit 2 \
    --show-rows 5 \
    --output /Users/zzz/Desktop/unitree/tmp/chunk000_report.txt
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


def list_parquet_files(chunk_dir: Path) -> list[Path]:
    files = sorted(chunk_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found in {chunk_dir}")
    return files


def describe_file(parquet_path: Path) -> dict:
    pf = pq.ParquetFile(parquet_path)
    metadata = pf.metadata
    schema = pf.schema_arrow
    columns = schema.names
    num_rows = metadata.num_rows if metadata else None
    num_row_groups = metadata.num_row_groups if metadata else None
    file_size_mb = parquet_path.stat().st_size / 1024 / 1024

    return {
        "path": parquet_path,
        "num_rows": num_rows,
        "num_row_groups": num_row_groups,
        "columns": columns,
        "file_size_mb": file_size_mb,
    }


def preview_rows(parquet_path: Path, show_rows: int) -> pd.DataFrame:
    if show_rows <= 0:
        return pd.DataFrame()
    df = pd.read_parquet(parquet_path)
    return df.head(show_rows)


def format_description(desc: dict, show_rows: int) -> str:
    columns = ", ".join(desc["columns"])
    columns = textwrap.fill(columns, width=100, subsequent_indent=" " * 12)
    lines = [
        f"File: {desc['path'].name}",
        f"  Size: {desc['file_size_mb']:.2f} MB",
        f"  Rows: {desc['num_rows']} (row groups: {desc['num_row_groups']})",
        f"  Columns ({len(desc['columns'])}): {columns}",
    ]

    if show_rows > 0:
        df_preview = preview_rows(desc["path"], show_rows)
        if df_preview.empty:
            lines.append("  Preview: <empty dataframe>")
        else:
            preview_str = textwrap.indent(df_preview.to_string(), "    ")
            lines.append("  Preview:\n" + preview_str)

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect Unitree Parquet dataset chunk.")
    parser.add_argument(
        "--chunk-dir",
        type=Path,
        required=True,
        help="Path to data/chunk-XXX directory containing episode_*.parquet files.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=3,
        help="Number of parquet files to inspect (default: 3, use -1 to inspect all).",
    )
    parser.add_argument(
        "--show-rows",
        type=int,
        default=3,
        help="Number of rows to preview from each file (default: 3, 0 to disable).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save the textual report. Prints to stdout regardless.",
    )
    args = parser.parse_args()

    if not args.chunk_dir.exists():
        raise FileNotFoundError(f"{args.chunk_dir} does not exist.")

    parquet_files = list_parquet_files(args.chunk_dir)
    limit = len(parquet_files) if args.limit == -1 else min(args.limit, len(parquet_files))

    header = [
        f"Found {len(parquet_files)} parquet files in {args.chunk_dir}",
        f"Inspecting first {limit} file(s)\n",
    ]
    reports = []

    for path in parquet_files[:limit]:
        desc = describe_file(path)
        report = format_description(desc, args.show_rows)
        reports.append(report)

    full_report = "\n".join(header + [r + "\n" + "-" * 80 for r in reports])
    print(full_report)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(full_report, encoding="utf-8")
        print(f"\nReport written to {args.output}")

if __name__ == "__main__":
    main()

