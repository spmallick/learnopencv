#!/usr/bin/env python3
"""Rebuild the article's saved-result figures offline, in article order."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import build_comparison_figures


PROJECT = Path(__file__).resolve().parent.parent


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "output/article-figures")
    args = parser.parse_args(argv)
    config = json.loads((PROJECT / "article-cases.json").read_text())
    cases = [case["case_id"] for case in config["cases"]]
    return build_comparison_figures.main([
        "--summary", str(PROJECT / "results/selected-4b/all-summary.json"),
        "--sources", str(PROJECT / "sources/image-sources.json"),
        "--model", "vlm-4b", "--only", *cases,
        "--output-dir", str(args.output_dir),
    ])


if __name__ == "__main__":
    raise SystemExit(main())
