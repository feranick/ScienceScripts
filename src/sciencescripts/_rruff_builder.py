"""Shared RRUFF download, archive-parsing, and HDF5 packing helpers."""

import os
import re
import time
import zipfile
import urllib.request
from datetime import datetime, timezone

import numpy as np
import h5py

from ._math import detect_reference_peaks
from ._h5lib import h5_create_dataset, atomic_write_bytes


def http_get(url, timeout=180, user_agent="rruff-library-builder/1.0"):
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def discover_datasets(base_url, timeout=60, user_agent="rruff-library-builder/1.0"):
    """Parse an Apache/nginx directory index for *.zip links."""
    try:
        html = http_get(base_url, timeout=timeout, user_agent=user_agent).decode('utf-8', errors='ignore')
    except Exception:
        return []
    names = re.findall(r'href="([^"?]+\.zip)"', html, flags=re.IGNORECASE)
    out = []
    for n in names:
        base = os.path.splitext(os.path.basename(n))[0]
        if base and base not in out:
            out.append(base)
    return out


def fetch_zip(dataset, base_urls, cache_dir, refresh=False, user_agent="rruff-library-builder/1.0"):
    """Download and atomically cache a RRUFF dataset zip, trying each mirror in base_urls."""
    os.makedirs(cache_dir, exist_ok=True)
    dest = os.path.join(cache_dir, f"{dataset}.zip")
    if os.path.exists(dest) and not refresh and os.path.getsize(dest) > 0:
        print(f"  [cache] {dataset}.zip ({os.path.getsize(dest) // 1024} KB)")
        return dest
    last_err = None
    for base in base_urls:
        url = base + dataset + ".zip"
        try:
            print(f"  [download] {url}")
            blob = http_get(url, user_agent=user_agent)
            atomic_write_bytes(dest, blob)
            print(f"            saved {len(blob) // 1024} KB")
            return dest
        except Exception as e:
            last_err = e
            print(f"            failed: {e}")
    raise IOError(f"Could not download {dataset}.zip: {last_err}")


def sanitize_group_name(stem, existing):
    """Return a unique HDF5-safe group name."""
    g = re.sub(r'[^A-Za-z0-9._-]+', '_', stem).strip('_') or "ref"
    base = g
    i = 1
    while g in existing:
        i += 1
        g = f"{base}_{i}"
    existing.add(g)
    return g


def parse_rruff_txt(text):
    """Parse a RRUFF two-column .txt with '##' headers -> (x, y, meta) sorted ascending."""
    meta = {}
    xs, ys = [], []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith('#'):
            m = re.match(r'#+\s*([A-Za-z ]+)\s*=\s*(.*)', line)
            if m:
                meta[m.group(1).strip().upper()] = m.group(2).strip()
            continue
        for sep in (',', '\t', ';'):
            if sep in line:
                parts = line.split(sep)
                break
        else:
            parts = line.split()
        if len(parts) < 2:
            continue
        try:
            xv = float(parts[0])
            yv = float(parts[1])
        except ValueError:
            continue
        xs.append(xv)
        ys.append(yv)
    x = np.array(xs, dtype=np.float32)
    y = np.array(ys, dtype=np.float32)
    if x.size > 1:
        order = np.argsort(x)
        x, y = x[order], y[order]
    return x, y, meta


def meta_from_filename(fname):
    """Best-effort extraction of (name, rruff_id, wavelength, orientation) from a RRUFF filename."""
    stem = os.path.splitext(os.path.basename(fname))[0]
    parts = stem.split('__')
    name = parts[0] if parts else stem
    rid = ''
    wavelength = ''
    orientation = ''
    for p in parts[1:]:
        if re.fullmatch(r'R\d{5,7}', p):
            rid = p
        elif re.fullmatch(r'\d{3,4}', p):
            wavelength = p
        elif p.lower() in ('oriented', 'unoriented'):
            orientation = p.lower()
    return name, rid, wavelength, orientation


def build_spectral_rruff_library(
    datasets, out_path, cache_dir, *,
    base_urls, default_datasets, library_format, library_version=1,
    refresh=False, max_peaks=40, min_prominence=0.04,
    store_raman_attrs=True, store_url=False,
):
    """Download RRUFF Raman or IR zip sets and pack into a single HDF5 library."""
    if not datasets:
        found = []
        for base in base_urls:
            found = discover_datasets(base)
            if found:
                print(f"Discovered {len(found)} sets from {base}")
                break
        datasets = found or list(default_datasets)
        if not found:
            print("Directory listing unavailable; using default set names.")
    print(f"Datasets: {', '.join(datasets)}")

    total = 0
    skipped = 0
    used_names = set()
    t0 = time.time()

    with h5py.File(out_path, 'w') as h5:
        h5.attrs['Format'] = library_format
        h5.attrs['Version'] = library_version
        h5.attrs['Created'] = datetime.now(timezone.utc).isoformat()
        h5.attrs['Source'] = base_urls[0]
        h5.attrs['source'] = 'RRUFF'
        h5.attrs['storage'] = 'curve+peaks'
        grp_root = h5.create_group('spectra')

        for ds in datasets:
            try:
                zip_path = fetch_zip(ds, base_urls, cache_dir, refresh=refresh)
            except Exception as e:
                print(f"  Skipping '{ds}': {e}")
                continue
            try:
                zf = zipfile.ZipFile(zip_path)
            except Exception as e:
                print(f"  Bad zip '{ds}': {e}")
                continue
            with zf:
                members = [m for m in zf.namelist() if m.lower().endswith('.txt')]
                print(f"  {ds}: {len(members)} spectra")
                for m in members:
                    try:
                        text = zf.read(m).decode('utf-8', errors='ignore')
                    except Exception:
                        skipped += 1
                        continue
                    x, y, meta = parse_rruff_txt(text)
                    if x.size < 5:
                        skipped += 1
                        continue
                    fname_name, fname_id, wavelength, orientation = meta_from_filename(m)
                    name = meta.get('NAMES') or fname_name
                    rid = meta.get('RRUFFID') or fname_id
                    peaks = detect_reference_peaks(
                        x, y, max_peaks=max_peaks, min_prominence=min_prominence, distance=3
                    ).astype(np.float32)

                    gname = sanitize_group_name(os.path.splitext(os.path.basename(m))[0], used_names)
                    g = grp_root.create_group(gname)
                    h5_create_dataset(g, 'x', x)
                    h5_create_dataset(g, 'y', y)
                    h5_create_dataset(g, 'peaks', peaks)
                    g.attrs['name'] = name
                    g.attrs['rruff_id'] = rid
                    if store_url:
                        g.attrs['url'] = meta.get('URL', '')
                    g.attrs['quality'] = ds
                    if store_raman_attrs:
                        g.attrs['orientation'] = orientation or meta.get('ORIENTATION', '')
                        g.attrs['wavelength'] = wavelength or meta.get('LASER', '')
                    g.attrs['source_file'] = os.path.basename(m)
                    total += 1

        h5.attrs['Count'] = total
        h5.attrs['Datasets'] = np.array([str(d) for d in datasets], dtype=h5py.string_dtype())

    dt = time.time() - t0
    size_mb = os.path.getsize(out_path) / 1e6
    print(f"\nDone: {total} spectra ({skipped} skipped) -> {out_path} "
          f"({size_mb:.1f} MB) in {dt:.1f}s")
    return total
