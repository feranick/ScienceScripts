"""Shared HDF5 reference-library helpers and atomic I/O utilities for ScienceScripts."""

import os
import re
import numpy as np

try:
    import h5py
    H5_AVAILABLE = True
except ImportError:
    h5py = None
    H5_AVAILABLE = False


def decode_attr(val):
    """Normalize an HDF5 attribute (bytes / numpy bytes / array) to a clean UTF-8 str."""
    if isinstance(val, (bytes, np.bytes_)):
        return bytes(val).decode('utf-8', errors='replace').rstrip('\x00').strip()
    if isinstance(val, np.ndarray):
        return decode_attr(val.tolist())
    if isinstance(val, (list, tuple)) and val:
        return decode_attr(val[0])
    return str(val).strip()


def h5_create_dataset(group, name, data, gzip_min=1024):
    """Write a 1-D dataset, compressing only when large enough to beat HDF5 chunk overhead."""
    arr = np.asarray(data)
    if arr.size >= gzip_min:
        return group.create_dataset(name, data=arr, compression='gzip')
    return group.create_dataset(name, data=arr)


def atomic_write_bytes(path, data):
    """Write bytes atomically via a sibling .tmp file and os.replace()."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as fh:
        fh.write(data)
    os.replace(tmp, path)


def atomic_write_text(path, text, encoding='utf-8'):
    """Write UTF-8 text atomically via a sibling .tmp file and os.replace()."""
    atomic_write_bytes(path, text.encode(encoding))


def rruff_url(name, rid, stored_url=None):
    """Link to the RRUFF page for a sample (stored URL, or by ID / mineral name)."""
    if stored_url:
        return stored_url
    if rid and re.match(r'^R\d+', str(rid)):
        return f"https://rruff.info/{rid}"
    if name:
        return "https://rruff.info/" + str(name).strip().lower()
    return None


def flat_is_flat(f):
    """True when an open h5py.File uses the consolidated flat layout."""
    if 'peaks_all' in f and 'offsets' in f:
        return True
    schema = f.attrs.get('schema', '')
    if isinstance(schema, (bytes, np.bytes_)):
        schema = bytes(schema).decode('utf-8', errors='replace')
    return str(schema) == 'flat'


def flat_string_col(f, name, count, decode=decode_attr):
    """One metadata column as a list of str, or None when absent."""
    if name not in f:
        return None
    raw = f[name][:]
    out = [decode(v) for v in raw]
    if len(out) != count:
        return None
    return out


def flat_entries(f, file_source, decode=decode_attr, url_for=None, id_keys=('id',)):
    """Entry dicts matching group-per-entry loaders, with zero-copy float32 peak views."""
    peaks_all = np.asarray(f['peaks_all'][:], dtype=np.float32)
    inten_all = np.asarray(f['inten_all'][:], dtype=np.float32) if 'inten_all' in f else None
    empty_f32 = np.zeros(0, dtype=np.float32)
    offs = np.asarray(f['offsets'][:], dtype=np.int64)
    n = int(offs.size) - 1
    if n < 0:
        return []

    groups = flat_string_col(f, 'group', n, decode)
    names = flat_string_col(f, 'name', n, decode)
    forms = flat_string_col(f, 'formula', n, decode)
    ids = flat_string_col(f, 'id', n, decode)
    urls = flat_string_col(f, 'url', n, decode)
    sgs = flat_string_col(f, 'sg', n, decode)

    entries = []
    for i in range(n):
        lo, hi = int(offs[i]), int(offs[i + 1])
        ident = (ids[i] if ids else str(i)) or str(i)
        entries.append({
            'group': (groups[i] if groups else '') or ident,
            'name': (names[i] if names else '') or ident,
            'id': ident,
            'source': file_source,
            'formula': (forms[i] if forms else ''),
            'sg': (sgs[i] if sgs else ''),
            'url': (urls[i] if urls else '') or (url_for(ident) if url_for else ''),
            'peaks': peaks_all[lo:hi],
            'intensities': (inten_all[lo:hi] if inten_all is not None else empty_f32),
        })
    return entries


def entry_readable(grp, names=('peaks', 'intensities')):
    """True when the named datasets in this HDF5 group can actually be read."""
    for nm in names:
        if nm not in grp:
            continue
        try:
            grp[nm][:]
        except (OSError, ValueError, KeyError, TypeError):
            return False
    return True


def sniff_library_kind(path):
    """Identify an .h5 library schema -> 'flat' | 'rruff' | 'library' | None."""
    if not H5_AVAILABLE:
        return None
    try:
        with h5py.File(path, 'r') as f:
            if 'peaks_all' in f and 'offsets' in f:
                return 'flat'
            if 'spectra' not in f:
                return None
            fmt = f.attrs.get('Format', f.attrs.get('format', ''))
            if isinstance(fmt, (bytes, np.bytes_)):
                fmt = bytes(fmt).decode('utf-8', errors='replace')
            if 'rruff' in str(fmt).lower():
                return 'rruff'
            for nm in list(f['spectra'].keys())[:8]:
                g = f['spectra'][nm]
                if 'peaks' in g:
                    return 'library'
                if 'peaks' in g.attrs and 'x' in g:
                    return 'rruff'
            return 'library'
    except (OSError, ValueError, KeyError):
        return None


def load_rruff_library(path, include_quality=True):
    """Read a consolidated RRUFF .h5 library (Raman, IR, or Powder)."""
    if not H5_AVAILABLE:
        raise ImportError("Reading .h5 libraries requires 'h5py' (pip install h5py).")
    entries = []
    damaged = 0
    with h5py.File(path, 'r') as f:
        if 'spectra' not in f:
            raise ValueError("Not a RRUFF library file ('spectra' group missing).")
        sp = f['spectra']
        for gname in sp:
            grp = sp[gname]
            if not entry_readable(grp):
                damaged += 1
                continue
            a = grp.attrs
            try:
                if 'peaks' in grp:
                    peaks = np.asarray(grp['peaks'][:], dtype=np.float32)
                elif 'peaks' in a:
                    peaks = np.asarray(a['peaks'], dtype=np.float32)
                else:
                    peaks = np.zeros(0, dtype=np.float32)
                if 'intensities' in grp:
                    inten = np.asarray(grp['intensities'][:], dtype=np.float32)
                elif 'intensities' in a:
                    inten = np.asarray(a['intensities'], dtype=np.float32)
                else:
                    inten = np.zeros(0, dtype=np.float32)
            except (OSError, ValueError, KeyError):
                damaged += 1
                continue
            rec = {
                'group': gname,
                'name': decode_attr(a.get('name', gname)),
                'id': decode_attr(a.get('rruff_id', '')),
                'url': decode_attr(a.get('url', '')),
                'peaks': peaks,
                'intensities': inten,
            }
            if include_quality:
                rec['quality'] = decode_attr(a.get('quality', ''))
            entries.append(rec)
    if not entries:
        raise ValueError("Library contains no spectra.")
    return {'path': path, 'entries': entries, 'damaged': damaged}


def load_generic_library(path, default_source='Library', id_attrs=('id', 'rruff_id', 'rod_id', 'cod_id'),
                         url_for=None, fallback_url=None, extra_fields=()):
    """Read any baked reference .h5 (COD, ROD, OpenSpecy, flat, or group-per-entry)."""
    if not H5_AVAILABLE:
        raise ImportError("Reading .h5 libraries requires 'h5py' (pip install h5py).")
    entries = []
    damaged = 0
    with h5py.File(path, 'r') as f:
        if 'spectra' not in f:
            if flat_is_flat(f):
                fs = decode_attr(f.attrs.get('source', '')) or default_source
                entries = flat_entries(f, fs, decode_attr, url_for)
                if not entries:
                    raise ValueError("Flat library contains no entries.")
                return {'path': path, 'source': fs, 'entries': entries, 'damaged': 0}
            raise ValueError("Not a reference library file ('spectra' group missing).")
        file_source = decode_attr(f.attrs.get('source', '')) or default_source
        technique = decode_attr(f.attrs.get('technique', ''))
        sp = f['spectra']
        for gname in sp:
            grp = sp[gname]
            a = grp.attrs
            try:
                if 'peaks' in grp:
                    peaks = np.asarray(grp['peaks'][:], dtype=np.float32)
                elif 'peaks' in a:
                    peaks = np.asarray(a['peaks'], dtype=np.float32)
                else:
                    peaks = np.zeros(0, dtype=np.float32)
                if 'intensities' in grp:
                    inten = np.asarray(grp['intensities'][:], dtype=np.float32)
                elif 'intensities' in a:
                    inten = np.asarray(a['intensities'], dtype=np.float32)
                else:
                    inten = np.zeros(0, dtype=np.float32)
            except (OSError, ValueError, KeyError):
                damaged += 1
                continue

            ident = ''
            for k in id_attrs:
                v = decode_attr(a.get(k, ''))
                if v:
                    ident = v
                    break
            if not ident:
                ident = gname

            src = decode_attr(a.get('source', '')) or file_source
            url = decode_attr(a.get('url', ''))
            if not url:
                if url_for is not None and (default_source == 'COD' or src == default_source):
                    url = url_for(ident) or ''
                elif fallback_url:
                    url = fallback_url

            rec = {
                'group': gname,
                'name': decode_attr(a.get('name', gname)) or gname,
                'id': ident,
                'source': src,
                'url': url,
                'formula': decode_attr(a.get('formula', '')),
                'peaks': peaks,
                'intensities': inten,
            }
            for dst_key, attr_key in extra_fields:
                rec[dst_key] = decode_attr(a.get(attr_key, ''))
            entries.append(rec)
    if not entries:
        raise ValueError("Library contains no entries.")
    out = {'path': path, 'source': file_source, 'entries': entries, 'damaged': damaged}
    if technique:
        out['technique'] = technique
    return out
