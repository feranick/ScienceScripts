#!/usr/bin/env python3
"""
build_rruff_library.py
======================

Downloads the RRUFF Raman reference spectra (zipped archives) and packs them
into a single consolidated HDF5 library file that the Raman plotter tools can
open directly.

    python build_rruff_library.py                       # all sets -> rruff_raman_library.h5
    python build_rruff_library.py --datasets excellent_unoriented
    python build_rruff_library.py --out my_lib.h5 --refresh

Source: https://rruff.info/  (Lafuente B, Downs R T, Yang H, Stone N, 2015,
"The power of databases: the RRUFF project".)

Requires:  pip install numpy scipy h5py
"""

import argparse
import os
import sys

try:
    from sciencescripts._math import detect_reference_peaks as _detect_peaks
    from sciencescripts._rruff_builder import (
        build_spectral_rruff_library,
        discover_datasets,
        fetch_zip as _fetch_zip,
        meta_from_filename,
        parse_rruff_txt,
        sanitize_group_name,
    )
except ImportError:
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from sciencescripts._math import detect_reference_peaks as _detect_peaks
    from sciencescripts._rruff_builder import (
        build_spectral_rruff_library,
        discover_datasets,
        fetch_zip as _fetch_zip,
        meta_from_filename,
        parse_rruff_txt,
        sanitize_group_name,
    )

import numpy as np

BASE_URLS = [
    "https://rruff.info/zipped_data_files/raman/",
    "https://www.rruff.net/zipped_data_files/raman/",
]

DEFAULT_DATASETS = [
    "excellent_unoriented", "excellent_oriented",
    "fair_unoriented", "fair_oriented",
    "poor_unoriented", "poor_oriented",
    "ignore_unoriented",
]

LIBRARY_FORMAT = "rruff-raman-library"
LIBRARY_VERSION = 1


def detect_reference_peaks(x, y, max_peaks=40, min_prominence=0.04):
    return _detect_peaks(x, y, max_peaks=max_peaks, min_prominence=min_prominence, distance=3).astype(np.float32)


def fetch_zip(dataset, cache_dir, refresh=False):
    return _fetch_zip(dataset, BASE_URLS, cache_dir, refresh=refresh)


def build_library(datasets, out_path, cache_dir, refresh=False,
                  max_peaks=40, min_prominence=0.04):
    return build_spectral_rruff_library(
        datasets, out_path, cache_dir,
        base_urls=BASE_URLS,
        default_datasets=DEFAULT_DATASETS,
        library_format=LIBRARY_FORMAT,
        library_version=LIBRARY_VERSION,
        refresh=refresh,
        max_peaks=max_peaks,
        min_prominence=min_prominence,
        store_raman_attrs=True,
        store_url=False,
    )


def main():
    ap = argparse.ArgumentParser(description="Build a consolidated RRUFF Raman .h5 library.")
    ap.add_argument("--out", default="rruff_raman_library.h5", help="Output .h5 path")
    ap.add_argument("--datasets", default="", help="Comma-separated set names (default: auto-discover / all)")
    ap.add_argument("--cache-dir", default="rruff_cache", help="Where to cache downloaded zips")
    ap.add_argument("--refresh", action="store_true", help="Re-download zips even if cached")
    ap.add_argument("--max-peaks", type=int, default=40, help="Max peaks stored per spectrum")
    ap.add_argument("--min-prominence", type=float, default=0.04, help="Peak prominence threshold (0-1)")
    args = ap.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    try:
        build_library(datasets, args.out, args.cache_dir, refresh=args.refresh,
                      max_peaks=args.max_peaks, min_prominence=args.min_prominence)
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(1)


if __name__ == "__main__":
    main()
