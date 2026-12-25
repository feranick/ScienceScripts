const VERSION_TAG = "v2026.07.29.2";
const HOST_LIBRARY_URL = "rruff_powder_library.h5";
const IDB_NAME = "xrdPlotter", IDB_STORE = "rruff", IDB_KEY = "powder_library_h5";
const PEAKID_BIN_W = 0.05;
const PEAKID_UNIT = '°';
const PEAKID_DEF_TOL = 0.2;

const APP_CONFIG = {
    fileInputId: 'xrd-files',
    hasAdjust: false,
    checkboxTogglesVisibility: false,
    codFallbackUrl: true,
    defaultLibSource: 'COD',
    libHostUrl: 'cod_powder_library.h5',
    libIdbIndexKey: 'cod_lib_index',
    libKeyPrefix: 'cod_lib_',
    libServerPrefix: 'cod_lib_server_',
    urlParam: 'codlib',
    countNoun: 'patterns',
    peakWord: 'reflection',
    peakAxis: '2θ',
    matchUnit: '° 2θ',
    noLayersText: 'No Scans Loaded',
    statusPrefix: 'Active profiles loaded',
    chartTitle: 'XRD Diffraction Multi-Pattern Overlays',
    xAxisTitle: '2θ Angle (degrees)',
    yAxisTitle: 'Intensity (Normalized or Counts)',
    placeholderYTitle: 'Intensity (counts)',
    placeholderXRange: [5, 90],
    placeholderYRange: [0, 3000],
    placeholderText: 'No active scans loaded. Use the control panel to browse files.',
    reverseX: false,
    hoverTemplate: '%{y:.1f} counts<extra></extra>',
    cursorInit: 'Cursor Position: 2θ = --',
    cursorDecimals: 4,
    cursorUnit: '°',
    normDefault: 0.3,
    fitInitWidth: 0.07,
    fitMinWidth: 0.002,
    fitDecimals: 4,
    fitUnitSuffix: '°',
    csvHeader: 'Angle,Intensity',
    csvPrefix: 'clean',
};

const FILE_PICKER_TYPES = [
    { description: "XRD Datasets (.csv, .xrdml)", accept: { "application/octet-stream": [".csv", ".xrdml"] } },
    { description: "Spreadsheets (.csv)", accept: { "text/csv": [".csv"] } },
    { description: "XML Readouts (.xrdml)", accept: { "application/xml": [".xrdml"] } }
];

const DB_CANDIDATE_LIBRARIES = [
    "cod_powder_library.h5", "cod_inorganic.h5",
    "cod_minerals.h5", "cod_organic.h5",
    "cod_library.h5", "xrd_library.h5",
    "cod_inorganic_web.h5", "cod_minerals_web.h5"
];

const SYNTH_MIN = 5.0, SYNTH_MAX = 90.0, SYNTH_STEP = 0.02, SYNTH_SIGMA = 0.10;
const COD_SYNTH_MIN = 5.0, COD_SYNTH_MAX = 90.0, COD_SYNTH_STEP = 0.02, COD_SYNTH_SIGMA = 0.10;
const REF_DATA_ROW = /^\d+\.\d+(?:\s+-?\d+){3,4}$/;
const _codSynthCache = new Map();

function applyTwoThetaShift() { applyShift(); }

function codUrl(id) {
    if (id === undefined || id === null || id === "" || id === "\\N") return null;
    return "https://www.crystallography.net/cod/" + id + ".html";
}

function linspace(start, end, num) {
    if (num === 1) return [start];
    const arr = new Array(num);
    const step = (end - start) / (num - 1);
    for (let i = 0; i < num; i++) arr[i] = start + i * step;
    return arr;
}

function _synthProfile(tth, inten, xmin = SYNTH_MIN, xmax = SYNTH_MAX, step = SYNTH_STEP, sigma = SYNTH_SIGMA) {
    const n = Math.max(2, Math.floor((xmax - xmin) / step + 1e-9) + 1);
    const x = new Array(n);
    const y = new Float64Array(n);
    for (let i = 0; i < n; i++) x[i] = +(xmin + i * step).toFixed(3);
    const pad = 6 * sigma, invS2 = 1 / (sigma * sigma);
    for (let k = 0; k < tth.length; k++) {
        const c = tth[k], h = inten[k];
        const lo = Math.max(0, Math.floor((c - pad - xmin) / step));
        const hi = Math.min(n - 1, Math.ceil((c + pad - xmin) / step));
        for (let i = lo; i <= hi; i++) {
            const dx = x[i] - c;
            y[i] += h * Math.exp(-(dx * dx) * invS2);
        }
    }
    let mx = 0;
    for (let i = 0; i < n; i++) if (y[i] > mx) mx = y[i];
    const yy = new Array(n);
    if (mx > 0) { for (let i = 0; i < n; i++) yy[i] = (y[i] / mx) * 100; }
    else { for (let i = 0; i < n; i++) yy[i] = 0; }
    return { x, y: yy };
}

function codEntryXY(e) {
    if (e.x && e.x.length) return { x: Array.from(e.x), y: Array.from(e.y) };
    const cached = _codSynthCache.get(e);
    if (cached) {
        _codSynthCache.delete(e);
        _codSynthCache.set(e, cached);
        return cached;
    }
    const peaks = e.peaks || [];
    if (!peaks.length) return { x: [], y: [] };
    const inten = (e.intensities && e.intensities.length === peaks.length)
        ? e.intensities : Float32Array.from(peaks, () => 1);
    const res = _synthProfile(peaks, inten, COD_SYNTH_MIN, COD_SYNTH_MAX, COD_SYNTH_STEP, COD_SYNTH_SIGMA);
    if (_codSynthCache.size >= 32) _codSynthCache.delete(_codSynthCache.keys().next().value);
    _codSynthCache.set(e, res);
    return res;
}

function parseRruffPowder(text) {
    const lines = text.split(/\r?\n/);
    const meta = {};
    for (const raw of lines) {
        const line = raw.trim();
        const m = line.match(/^#+\s*([A-Za-z ]+)\s*=\s*(.*)$/);
        if (m) meta[m[1].trim().toUpperCase()] = m[2].trim();
        const mw = line.match(/X-?RAY WAVELENGTH\s*(?:#\d+\s*)?[:=]?\s*([\d.]+)/i);
        if (mw && !meta.WAVELENGTH) meta.WAVELENGTH = mw[1];
    }
    const upper = text.toUpperCase();
    const clamp = a => a >= 1.0 && a <= 170.0;

    if (upper.includes('INTENSITY') && /2-?\s*THETA/.test(upper)) {
        let start = 0;
        for (let i = 0; i < lines.length; i++) {
            if (/2-?\s*THETA/i.test(lines[i]) && /INTENSITY/i.test(lines[i])) { start = i + 1; break; }
        }
        const tth = [], inten = [];
        for (let i = start; i < lines.length; i++) {
            const s = lines[i].trim();
            if (!s || /^=+$/.test(s)) { if (tth.length) break; else continue; }
            const p = s.split(/\s+/);
            const a = parseFloat(p[0]), b = parseFloat(p[1]);
            if (isNaN(a) || isNaN(b)) { if (tth.length) break; else continue; }
            if (clamp(a)) { tth.push(a); inten.push(b); }
        }
        if (tth.length) { const s = _synthProfile(tth, inten); return { angles: s.x, intensities: s.y, peaks: tth, meta }; }
    }
    if (upper.includes('PROGRAM REFINE') || (upper.includes('OBSERVED') && upper.includes('CALCULATED'))) {
        const tth = [];
        for (const raw of lines) {
            const p = raw.trim().split(/\s+/);
            if (p.length < 6) continue;
            const a = Number(p[0]);
            if (!isNaN(a) && clamp(a)) tth.push(a);
        }
        if (tth.length) { const s = _synthProfile(tth, tth.map(() => 100)); return { angles: s.x, intensities: s.y, peaks: tth, meta }; }
    }
    const refRows = lines.map(l => l.trim()).filter(l => REF_DATA_ROW.test(l));
    if (refRows.length >= 3) {
        const tth = refRows.map(r => parseFloat(r.split(/\s+/)[0])).filter(clamp);
        if (tth.length) { const s = _synthProfile(tth, tth.map(() => 100)); return { angles: s.x, intensities: s.y, peaks: tth, meta }; }
    }
    const xs = [], ys = [];
    for (const raw of lines) {
        const s = raw.trim();
        if (!s || s.startsWith('#')) continue;
        const p = s.includes(',') ? s.split(',') : s.includes('\t') ? s.split('\t') : s.includes(';') ? s.split(';') : s.split(/\s+/);
        if (p.length < 2) continue;
        const a = parseFloat(p[0]), b = parseFloat(p[1]);
        if (!isNaN(a) && !isNaN(b)) { xs.push(a); ys.push(b); }
    }
    return { angles: xs, intensities: ys, peaks: null, meta };
}

async function recordToParsed(rec) {
    let parsed;
    if (rec.x && rec.y && rec.x.length) {
        parsed = { angles: Array.from(rec.x), intensities: Array.from(rec.y),
                   label: `RRUFF: ${rec.name}${rec.id ? ' (' + rec.id + ')' : ''}` };
    } else if (rec.file) {
        const p = parseRruffPowder(await rec.file.text());
        parsed = { angles: p.angles, intensities: p.intensities,
                   label: `RRUFF: ${rec.name}${rec.id ? ' (' + rec.id + ')' : ''}` };
    } else {
        const xy = codEntryXY(rec);
        parsed = { angles: xy.x, intensities: xy.y,
                   label: `RRUFF: ${rec.name}${rec.id ? ' (' + rec.id + ')' : ''}` };
    }
    parsed.rruffName = rec.name;
    parsed.rruffId = rec.id;
    parsed.rruffUrl = rec.url || rruffUrl(rec.name, rec.id);
    return parsed;
}

function genericRecordToParsed(rec) {
    const xy = codEntryXY(rec);
    const src = rec.source || 'COD';
    return {
        angles: xy.x, intensities: xy.y,
        label: `${src}: ${rec.name}` + (rec.id ? ` (${rec.id})` : ''),
        rruffName: rec.name, rruffId: rec.id,
        rruffUrl: rec.url || (src.toUpperCase() === 'COD' ? codUrl(rec.id) : (src.toUpperCase() === 'RRUFF' ? rruffUrl(rec.name, rec.id) : null))
    };
}

function handleFileSelections(event) {
    const files = event.target.files; if (!files.length) return;
    let itemsProcessed = 0;
    let historySaved = false;
    for (let i = 0; i < files.length; i++) {
        const file = files[i];
        if (persistentDatasets[file.name]) { itemsProcessed++; continue; }
        const reader = new FileReader();
        const extension = file.name.split('.').pop().toLowerCase();
        reader.onload = function (e) {
            try {
                let parsedData;
                if (extension === 'csv') parsedData = parseCSV(e.target.result, file.name);
                else if (extension === 'xrdml') parsedData = parseXRDML(e.target.result, file.name);
                if (parsedData) {
                    if (!historySaved) { saveToHistory(); historySaved = true; }
                    persistentDatasets[file.name] = parsedData;
                }
            } catch (err) { alert(`Parsing structural error: ${file.name}\nReason: ${err.message}`); }
            itemsProcessed++;
            if (itemsProcessed === files.length) { refreshCheckboxTargetsPanel(); updateChartCanvas(); event.target.value = ''; }
        };
        reader.readAsText(file);
    }
}

function parseCSV(text, filename) {
    const lines = text.split(/\r?\n/);
    let sampleId = filename.replace(/\.[^.]+$/, '') || filename;
    let dataStartIndex = -1, headerRowIndex = -1, isInstrumentFormat = false;

    for (let i = 0; i < lines.length; i++) {
        const line = lines[i];
        if (line.includes('Sample identification')) {
            const parts = line.split(',');
            if (parts[1] && parts[1].trim()) sampleId = parts[1].trim();
        }
        if (line.includes('[Scan points]')) {
            headerRowIndex = i + 1;
            dataStartIndex = i + 2;
            isInstrumentFormat = true;
            break;
        }
    }

    const angles = [], intensities = [];
    if (isInstrumentFormat) {
        let angleIdx = 0, intensityIdx = -1;
        if (headerRowIndex < lines.length) {
            const hParts = lines[headerRowIndex].split(',');
            hParts.forEach((part, idx) => {
                const p = part.toLowerCase().trim();
                if (p.includes('angle') || p.includes('2theta') || p.includes('2θ')) angleIdx = idx;
                if (p.includes('intensity') || p.includes('count')) intensityIdx = idx;
            });
            if (intensityIdx < 0) intensityIdx = hParts.length >= 3 ? 2 : 1;
        } else {
            intensityIdx = 1;
        }
        for (let i = dataStartIndex; i < lines.length; i++) {
            const line = lines[i].trim(); if (!line) continue;
            const parts = line.split(',');
            if (parts.length > Math.max(angleIdx, intensityIdx)) {
                const a = parseFloat(parts[angleIdx]), b = parseFloat(parts[intensityIdx]);
                if (!isNaN(a) && !isNaN(b)) { angles.push(a); intensities.push(b); }
            }
        }
    } else {
        let headerFound = false, angleIdx = 0, intensityIdx = 1;
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i].trim(); if (!line) continue;
            const parts = line.split(',');
            if (!headerFound) {
                const lowLine = line.toLowerCase();
                if (lowLine.includes('angle') || lowLine.includes('intensity') || lowLine.includes('2theta') || lowLine.includes('count')) {
                    headerFound = true;
                    parts.forEach((part, idx) => {
                        const p = part.toLowerCase().trim();
                        if (p.includes('angle') || p.includes('2theta') || p.includes('2θ')) angleIdx = idx;
                        if (p.includes('intensity') || p.includes('count')) intensityIdx = idx;
                    });
                    continue;
                }
                headerFound = true;
            }
            if (parts.length >= 2) {
                const a = parseFloat(parts[angleIdx]), b = parseFloat(parts[intensityIdx]);
                if (!isNaN(a) && !isNaN(b)) { angles.push(a); intensities.push(b); }
            }
        }
    }
    if (angles.length === 0) throw new Error("Could not parse valid Angle and Intensity data rows from this CSV file.");
    return { angles, intensities, label: sampleId };
}

function parseXRDML(xmlText, filename) {
    const parser = new DOMParser();
    const xmlDoc = parser.parseFromString(xmlText, "text/xml");
    let sampleId = filename.replace(/\.[^.]+$/, '') || filename;
    const sampleIdEl = xmlDoc.getElementsByTagName("id")[0];
    if (sampleIdEl && sampleIdEl.textContent) sampleId = sampleIdEl.textContent.trim();
    const countsEl = xmlDoc.getElementsByTagName("counts")[0];
    if (!countsEl || !countsEl.textContent) throw new Error("Intensity tracking counts missing.");
    const intensities = countsEl.textContent.trim().split(/\s+/).map(Number);
    const positionsEl = xmlDoc.getElementsByTagName("positions");
    let angles = [];
    for (let i = 0; i < positionsEl.length; i++) {
        const node = positionsEl[i];
        if (node.getAttribute("axis") === "2Theta") {
            const listPositionEl = node.getElementsByTagName("listPosition")[0];
            if (listPositionEl && listPositionEl.textContent) {
                angles = listPositionEl.textContent.trim().split(/\s+/).map(Number);
            } else {
                const startEl = node.getElementsByTagName("startPosition")[0];
                const endEl = node.getElementsByTagName("endPosition")[0];
                if (startEl && endEl) angles = linspace(parseFloat(startEl.textContent), parseFloat(endEl.textContent), intensities.length);
            }
            break;
        }
    }
    if (angles.length !== intensities.length) throw new Error("Vector array bounds mismatch.");
    return { angles, intensities, label: sampleId };
}
