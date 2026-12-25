"""Shared numerical, peak-detection, indexing, and matching kernels for ScienceScripts."""

import numpy as np

try:
    from scipy.signal import find_peaks as _scipy_find_peaks
except ImportError:
    _scipy_find_peaks = None


def gaussian_profile(x, amp, cent, wid):
    """Single Gaussian peak evaluated on x."""
    return amp * np.exp(-((x - cent) / wid) ** 2)


def multi_gaussian_composite(x, *params):
    """Sum of N Gaussians packed as (amp0, cent0, wid0, amp1, ...)."""
    y = np.zeros_like(x, dtype=float)
    for i in range(0, len(params), 3):
        y += gaussian_profile(x, params[i], params[i + 1], params[i + 2])
    return y


def snip_background(y, iterations=40):
    """Estimates a smooth baseline using the double-buffered SNIP algorithm."""
    bg = np.array(y, dtype=float)
    n = len(bg)
    max_iter = min(iterations, int(n / 2) - 1)
    if max_iter < 1:
        return np.zeros_like(bg)
    buf = bg.copy()
    for p in range(1, max_iter + 1):
        buf[:p] = bg[:p]
        buf[-p:] = bg[-p:]
        np.minimum(bg[p:-p], (bg[:-2 * p] + bg[2 * p:]) * 0.5, out=buf[p:-p])
        bg, buf = buf, bg
    return bg


def detect_reference_peaks(x, y, max_peaks=40, min_prominence=0.04, distance=3):
    """Detects prominent peak positions in a continuous spectrum (min-max scale-free)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(y) < 5:
        return np.array([], dtype=float)
    rng = np.ptp(y)
    if rng <= 0:
        return np.array([], dtype=float)
    yn = (y - y.min()) / rng
    if _scipy_find_peaks is not None:
        peaks, props = _scipy_find_peaks(yn, prominence=min_prominence, distance=distance)
        if len(peaks) == 0:
            return np.array([], dtype=float)
        proms = props.get('prominences', np.ones(len(peaks)))
        order = np.argsort(proms)[::-1][:max_peaks]
        return np.sort(x[peaks[order]])

    # Pure-NumPy O(N) monotonic-stack fallback when scipy is absent.
    n = yn.size
    left_min = np.empty(n, dtype=float)
    right_min = np.empty(n, dtype=float)
    s_val = np.empty(n, dtype=float)
    s_min = np.empty(n, dtype=float)
    sp = 0
    for i in range(n):
        v = yn[i]
        cm = v
        while sp > 0 and s_val[sp - 1] < v:
            sp -= 1
            if s_min[sp] < cm:
                cm = s_min[sp]
        left_min[i] = cm
        s_val[sp] = v
        s_min[sp] = cm
        sp += 1
    sp = 0
    for i in range(n - 1, -1, -1):
        v = yn[i]
        cm = v
        while sp > 0 and s_val[sp - 1] < v:
            sp -= 1
            if s_min[sp] < cm:
                cm = s_min[sp]
        right_min[i] = cm
        s_val[sp] = v
        s_min[sp] = cm
        sp += 1
    cands = []
    for i in range(1, n - 1):
        if yn[i] > yn[i - 1] and yn[i] >= yn[i + 1]:
            prom = yn[i] - max(left_min[i], right_min[i])
            if prom >= min_prominence:
                cands.append((prom, i))
    if not cands:
        return np.array([], dtype=float)
    cands.sort(key=lambda t: -t[0])
    kept = []
    for _, idx in cands:
        if all(abs(idx - k) >= distance for k in kept):
            kept.append(idx)
            if len(kept) >= max_peaks:
                break
    return np.sort(x[np.array(kept, dtype=int)])


def broaden_peaks(peaks_x, peaks_y, xmin, xmax, step, sigma):
    """Gaussian-broaden sticks onto [xmin, xmax] using ±6σ local windowing, normalized to 100."""
    x = np.arange(xmin, xmax + step, step, dtype=float)
    y = np.zeros_like(x)
    pad = 6.0 * sigma
    n = x.size
    for c, h in zip(peaks_x, peaks_y):
        i0 = max(0, int(np.floor((c - pad - xmin) / step)))
        i1 = min(n, int(np.ceil((c + pad - xmin) / step)) + 1)
        if i1 > i0:
            y[i0:i1] += h * np.exp(-((x[i0:i1] - c) / sigma) ** 2)
    if y.size and y.max() > 0:
        y = y / y.max() * 100.0
    return x, y


def synthesize_spectral_profile(peaks, intensities=None, sigma=8.0, step=1.0, pad_margin=80.0):
    """Synthesize a Raman/FTIR overlay curve from stored peaks + optional intensities."""
    pk = np.asarray(peaks if peaks is not None else [], dtype=float)
    if pk.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float)
    inten = np.asarray(intensities if intensities is not None else [], dtype=float)
    if inten.size != pk.size:
        inten = np.ones_like(pk)
    xmin = max(0.0, float(np.min(pk)) - pad_margin)
    xmax = float(np.max(pk)) + pad_margin
    return broaden_peaks(pk, inten, xmin, xmax, step, sigma)


def peak_match_score(reference_peaks, experimental_peaks, tolerance):
    """Vectorized FOM for how well a reference's peaks explain the marked peaks.
    Returns (score_percent, average_closeness, matched_count)."""
    ref = np.asarray(reference_peaks, dtype=float)
    exp = np.asarray(experimental_peaks, dtype=float)
    if exp.size == 0 or ref.size == 0:
        return 0.0, float(tolerance), 0
    deltas = np.min(np.abs(ref[None, :] - exp[:, None]), axis=1)
    hits = deltas <= tolerance
    matched = int(np.count_nonzero(hits))
    cumulative = float(np.sum(np.where(hits, deltas, tolerance)))
    return (matched / exp.size) * 100.0, cumulative / exp.size, matched


def peak_match_exclusive(reference_peaks, reference_intensities, experimental_peaks,
                         tolerance, xmin=None, xmax=None, floor_frac=0.05):
    """Vectorized exclusive match (F1 of recall and observable precision).

    Returns (score, avg, matched, recall, precision, extra, considered, have_int).
    """
    ref = np.asarray(reference_peaks, dtype=float)
    exp = np.asarray(experimental_peaks, dtype=float)

    inten = None
    if reference_intensities is not None:
        inten = np.asarray(reference_intensities, dtype=float)
        if inten.size != ref.size:
            inten = None
    have_int = inten is not None

    if ref.size == 0:
        return (0.0, float(tolerance), 0, 0.0, 0.0, 0, 0, have_int)

    obs = np.ones(ref.size, dtype=bool)
    if xmin is not None:
        obs &= (ref >= xmin) & (ref <= xmax)
    if have_int and inten.size:
        obs &= (inten >= float(np.max(inten)) * floor_frac)
    considered = int(np.count_nonzero(obs))

    if exp.size == 0:
        return (0.0, float(tolerance), 0, 0.0, 0.0, considered, considered, have_int)

    diff = np.abs(ref[:, None] - exp[None, :])
    exp_deltas = np.min(diff, axis=0)
    exp_hits = exp_deltas <= tolerance
    matched = int(np.count_nonzero(exp_hits))
    avg = float(np.sum(np.where(exp_hits, exp_deltas, tolerance))) / exp.size
    recall = matched / exp.size

    if considered:
        ref_deltas = np.min(diff[obs], axis=1)
        explained = int(np.count_nonzero(ref_deltas <= tolerance))
        precision = explained / considered
    else:
        explained = 0
        precision = 0.0

    f1 = (2 * recall * precision / (recall + precision)) if (recall + precision) else 0.0
    return (f1 * 100.0, avg, matched, recall * 100.0, precision * 100.0,
            considered - explained, considered, have_int)


def peak_index_build(sources, skip_kinds=('online',)):
    """Flatten every reference peak into one sorted float32/int32 inverted index."""
    entries, pos_parts, counts = [], [], []
    for s in sources:
        if s.get('kind') in skip_kinds:
            continue
        skind = s.get('kind', '')
        slabel = s.get('label', '')
        skey = s.get('key', '')
        for e in (s.get('entries') or []):
            raw = e.get('peaks')
            if raw is None:
                continue
            p = np.asarray(raw, dtype=np.float32)
            if p.size and not np.all(np.isfinite(p)):
                p = p[np.isfinite(p)]
            if not p.size:
                continue
            entries.append({'rec': e, 'label': slabel, 'key': skey, 'kind': skind})
            pos_parts.append(p)
            counts.append(p.size)
    if not entries:
        return None
    pos = np.concatenate(pos_parts)
    ent = np.repeat(np.arange(len(entries), dtype=np.int32), counts)
    order = np.argsort(pos, kind='quicksort')
    pos_sorted = pos[order]
    return {'pos': pos_sorted, 'ent': ent[order], 'entries': entries,
            'n_peaks': int(pos_sorted.size),
            'xlo': float(pos_sorted[0]), 'xhi': float(pos_sorted[-1])}


def peak_index_at(idx, x, tol):
    """Entry indices with at least one band within tol of x (sorted, unique)."""
    if not idx:
        return np.empty(0, dtype=np.int32)
    lo = int(np.searchsorted(idx['pos'], x - tol, side='left'))
    hi = int(np.searchsorted(idx['pos'], x + tol, side='right'))
    if hi <= lo:
        return np.empty(0, dtype=np.int32)
    return np.unique(idx['ent'][lo:hi])


def peak_match_candidates(idx, exp_peaks, tolerance):
    """Union of entry indices matching at least one experimental peak within tolerance."""
    if not idx or not exp_peaks:
        return np.empty(0, dtype=np.int32)
    tol_pad = float(tolerance) + 1e-4
    parts = [peak_index_at(idx, float(ex), tol_pad) for ex in exp_peaks]
    non_empty = [p for p in parts if p.size]
    if not non_empty:
        return np.empty(0, dtype=np.int32)
    if len(non_empty) == 1:
        return non_empty[0]
    return np.unique(np.concatenate(non_empty))


def peak_index_narrow(idx, marked, tol):
    """References still consistent with every peak marked so far."""
    if not idx:
        return np.empty(0, dtype=np.int32)
    keep = None
    for mx in marked:
        hits = peak_index_at(idx, mx, tol)
        keep = hits if keep is None else np.intersect1d(keep, hits, assume_unique=True)
        if keep.size == 0:
            break
    if keep is None:
        keep = np.arange(len(idx['entries']), dtype=np.int32)
    return keep


def peak_index_rank(idx, ids, query, tol):
    """Rank a small candidate set by match count and mean relative band height."""
    out = []
    for ei in ids:
        e = idx['entries'][int(ei)]['rec']
        raw = e.get('peaks')
        p = np.asarray(raw if raw is not None else [], dtype=float)
        it = e.get('intensities')
        it = np.asarray(it, dtype=float) if it is not None and len(it) == p.size else None
        mx = float(np.nanmax(it)) if it is not None and it.size else 0.0
        matched, strength = 0, 0.0
        for q in query:
            if not p.size:
                continue
            k = int(np.argmin(np.abs(p - q)))
            if abs(p[k] - q) <= tol:
                matched += 1
                strength += (it[k] / mx) if (it is not None and mx > 0 and np.isfinite(it[k])) else 1.0
        out.append({'ei': int(ei), 'matched': matched,
                    'strength': (strength / matched) if matched else 0.0,
                    'name': e.get('name') or '(unnamed)', 'id': e.get('id') or '',
                    'formula': e.get('formula') or '',
                    'source': e.get('source') or idx['entries'][int(ei)]['label'] or ''})
    out.sort(key=lambda r: (-r['matched'], -r['strength'], r['name']))
    seen, collapsed = {}, []
    for r in out:
        k = '%s\x00%s' % (r['name'], r['formula'])
        if k not in seen:
            r['count'] = 1
            seen[k] = len(collapsed)
            collapsed.append(r)
        else:
            collapsed[seen[k]]['count'] += 1
    return collapsed


def peak_id_summary(idx, base, marked, x, tol, name_cap=200):
    """Readout for one hovered position against the already-narrowed base set."""
    if not idx:
        return None
    total = len(idx['entries'])
    hits = peak_index_at(idx, x, tol)
    already = any(abs(m - x) <= tol for m in marked)
    if base is None:
        base = np.arange(total, dtype=np.int32)
    inter = np.intersect1d(base, hits, assume_unique=True)
    after = int(inter.size)
    query = list(marked) if already else list(marked) + [x]
    top = peak_index_rank(idx, inter[:name_cap], query, tol) if 0 < after <= name_cap else []
    return {'x': float(x), 'before': int(base.size), 'after': after, 'total': total,
            'already': already, 'at_all': int(hits.size),
            'common_frac': (hits.size / total) if total else 0.0,
            'top': top, 'capped': after > name_cap, 'name_cap': name_cap}
