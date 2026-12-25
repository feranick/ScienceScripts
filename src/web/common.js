function escapeHtml(s) {
    return String(s == null ? '' : s)
        .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

let persistentDatasets = {};
let fittingModeActive = false;
let normalizationModeActive = false;
let peakGuessesX = [];
let currentMouseHoverX = null;
let historyStack = [];
let adjustMode = null;       // null | 'offset' | 'scale'
let adjustArmed = false;     // one history snapshot per wheel session
let traceIndexByKey = {};    // dataset key -> Plotly trace index

window.onload = function () {
    document.getElementById('app-version-container').innerText = VERSION_TAG;
    const qEl = document.getElementById('db-query');
    if (qEl) qEl.addEventListener('keydown', function (e) { if (e.key === 'Enter') dbSearch(); });

    // Auto-load / discover libraries independently of Plotly CDN readiness.
    dbInit().catch(function () {});

    const startChart = function () {
        renderPlaceholderCanvas();
        const chartDiv = document.getElementById('chart-container');
        chartDiv.addEventListener('contextmenu', function (e) {
            if (fittingModeActive && currentMouseHoverX !== null) {
                e.preventDefault();
                saveToHistory();
                peakGuessesX.push(currentMouseHoverX);
                updateChartCanvas();
            }
        });
        if (APP_CONFIG.hasAdjust && typeof applyAdjust === 'function') {
            chartDiv.addEventListener('wheel', function (e) {
                if (!adjustMode) return;
                const sel = document.getElementById('adjust-target');
                if (!sel || !sel.value || !persistentDatasets[sel.value]) return;
                e.preventDefault();
                e.stopPropagation();
                applyAdjust(e.deltaY < 0 ? 1 : -1);
            }, { passive: false, capture: true });
        }
    };

    const readyPromise = window.__plotlyReady || Promise.resolve();
    readyPromise.then(startChart).catch(function () {
        document.getElementById('chart-container').innerHTML =
            '<div style="padding:40px; text-align:center; color:#dc3545; font-size:0.95rem;">' +
            'Could not load the Plotly charting library (network blocked?).<br>' +
            'Check your internet connection or network/firewall settings and reload.</div>';
    });
};

function saveToHistory() {
    if (historyStack.length >= 25) historyStack.shift();
    const datasetsCacheCopy = {};
    for (const key in persistentDatasets) {
        const src = persistentDatasets[key];
        const copy = {
            angles: [...src.angles],
            intensities: [...src.intensities],
            label: src.label
        };
        if (src.rruffName !== undefined) copy.rruffName = src.rruffName;
        if (src.rruffId !== undefined) copy.rruffId = src.rruffId;
        if (src.rruffUrl !== undefined) copy.rruffUrl = src.rruffUrl;
        datasetsCacheCopy[key] = copy;
    }
    const resultsTableCacheCopy = [];
    document.querySelectorAll("#results-matrix-sheet tbody tr").forEach(tr => {
        const tds = tr.querySelectorAll("td");
        if (tds.length === 5) {
            resultsTableCacheCopy.push([tds[0].innerText, tds[1].innerText, tds[2].innerText, tds[3].innerText, tds[4].innerText]);
        }
    });
    historyStack.push({
        persistentDatasets: datasetsCacheCopy,
        peakGuessesX: [...peakGuessesX],
        tableData: resultsTableCacheCopy,
        dashboardDisplay: document.getElementById('results-dashboard').style.display
    });
    document.getElementById('btn-undo').disabled = false;
}

function undoLastAction() {
    if (historyStack.length === 0) return;
    const snapshot = historyStack.pop();
    persistentDatasets = snapshot.persistentDatasets;
    peakGuessesX = snapshot.peakGuessesX;

    const tableBody = document.querySelector("#results-matrix-sheet tbody");
    tableBody.innerHTML = "";
    snapshot.tableData.forEach(rowData => {
        const tr = document.createElement('tr');
        rowData.forEach(textCell => {
            const td = document.createElement('td'); td.innerText = textCell; tr.appendChild(td);
        });
        tableBody.appendChild(tr);
    });
    document.getElementById('results-dashboard').style.display = snapshot.dashboardDisplay;
    if (historyStack.length === 0) document.getElementById('btn-undo').disabled = true;

    refreshCheckboxTargetsPanel();
    updateChartCanvas();
}

function interpolateArray(targetX, blankX, blankY) {
    const n = blankX.length;
    if (n === 0) return targetX.map(() => 0);
    if (n === 1) return targetX.map(() => blankY[0]);
    let bx = blankX, by = blankY;
    if (bx[n - 1] < bx[0]) { bx = bx.slice().reverse(); by = by.slice().reverse(); }
    const resultY = new Array(targetX.length);
    let idx = 0, prevTx = -Infinity;
    for (let i = 0; i < targetX.length; i++) {
        const tx = targetX[i];
        if (tx <= bx[0]) {
            resultY[i] = by[0];
        } else if (tx >= bx[n - 1]) {
            resultY[i] = by[n - 1];
        } else {
            if (tx < prevTx) {
                let lo = 0, hi = n - 2;
                while (lo < hi) {
                    const mid = (lo + hi + 1) >> 1;
                    if (bx[mid] <= tx) lo = mid; else hi = mid - 1;
                }
                idx = lo;
            } else {
                while (idx < n - 2 && bx[idx + 1] < tx) idx++;
            }
            const x0 = bx[idx], x1 = bx[idx + 1];
            const y0 = by[idx], y1 = by[idx + 1];
            resultY[i] = x1 !== x0 ? y0 + (tx - x0) * (y1 - y0) / (x1 - x0) : y0;
        }
        prevTx = tx;
    }
    return resultY;
}

function openSubtractionModal() {
    const datasetKeys = Object.keys(persistentDatasets).filter(k => !k.startsWith("__fit_") && !k.startsWith("__ref_"));
    if (datasetKeys.length < 2) {
        alert("You must have at least two scans loaded to execute subtraction.");
        return;
    }
    const selectEl = document.getElementById('modal-blank-select');
    selectEl.innerHTML = "";
    datasetKeys.forEach(key => {
        const opt = document.createElement('option'); opt.value = key; opt.innerText = persistentDatasets[key].label; selectEl.appendChild(opt);
    });
    const containerEl = document.getElementById('modal-targets-container');
    containerEl.innerHTML = "";
    datasetKeys.forEach((key, idx) => {
        const div = document.createElement('div'); div.className = 'checkbox-container'; div.style.margin = '4px 0';
        const cb = document.createElement('input'); cb.type = 'checkbox'; cb.className = 'modal-target-cb'; cb.id = `modal-target-${key}`; cb.value = key; cb.checked = idx > 0;
        const lbl = document.createElement('label'); lbl.htmlFor = cb.id; lbl.innerText = persistentDatasets[key].label; lbl.style.fontSize = '0.85rem'; lbl.style.cursor = 'pointer';
        div.appendChild(cb); div.appendChild(lbl); containerEl.appendChild(div);
    });
    document.getElementById('subtraction-modal').style.display = 'flex';
}

function closeSubtractionModal() { document.getElementById('subtraction-modal').style.display = 'none'; }

function runReferenceSubtraction() {
    const blankKey = document.getElementById('modal-blank-select').value;
    const checkedBoxes = document.querySelectorAll('.modal-target-cb:checked');
    if (checkedBoxes.length === 0) { alert("Please pick at least one target scan to clean."); return; }
    saveToHistory(); clearFittedModelsCache();

    const blankX = persistentDatasets[blankKey].angles;
    const blankY = persistentDatasets[blankKey].intensities;
    checkedBoxes.forEach(cb => {
        const targetKey = cb.value; if (targetKey === blankKey) return;
        const targetX = persistentDatasets[targetKey].angles;
        const targetY = persistentDatasets[targetKey].intensities;
        const interpolatedBlankY = interpolateArray(targetX, blankX, blankY);
        for (let i = 0; i < targetY.length; i++) persistentDatasets[targetKey].intensities[i] = targetY[i] - interpolatedBlankY[i];
    });
    closeSubtractionModal(); refreshCheckboxTargetsPanel(); updateChartCanvas();
}

function smoothNoise() {
    let winSize = parseInt(document.getElementById('smooth-window-input').value, 10);
    if (isNaN(winSize) || winSize < 5) {
        winSize = (isNaN(winSize) || winSize < 3) ? 11 : 5;
        document.getElementById('smooth-window-input').value = String(winSize);
    }
    if (winSize % 2 === 0) winSize++;

    const datasetKeys = Object.keys(persistentDatasets).filter(k => !k.startsWith("__fit_") && !k.startsWith("__ref_"));
    if (datasetKeys.length === 0) return;

    saveToHistory(); clearFittedModelsCache();

    // Exact quadratic (polyorder=2) Savitzky-Golay convolution weights
    const half = Math.floor(winSize / 2);
    const denom = (2 * half - 1) * (2 * half + 1) * (2 * half + 3);
    const c0 = 3 * half * half + 3 * half - 1;
    const kernel = new Float64Array(winSize);
    for (let k = -half; k <= half; k++) kernel[k + half] = (3 * (c0 - 5 * k * k)) / denom;

    datasetKeys.forEach(key => {
        const intensities = persistentDatasets[key].intensities;
        const n = intensities.length;
        if (n <= winSize) return;
        const smoothed = new Array(n);
        for (let i = 0; i < n; i++) {
            let kSum = 0;
            for (let w = -half; w <= half; w++) {
                let idx = i + w; if (idx < 0) idx = 0; else if (idx >= n) idx = n - 1;
                kSum += intensities[idx] * kernel[w + half];
            }
            smoothed[i] = kSum;
        }
        persistentDatasets[key].intensities = smoothed;
    });
    refreshCheckboxTargetsPanel(); updateChartCanvas();
}

function applyShift() {
    const shiftVal = parseFloat(document.getElementById('shift-window-input').value);
    if (isNaN(shiftVal) || shiftVal === 0.0) return;
    const datasetKeys = Object.keys(persistentDatasets).filter(k => !k.startsWith("__fit_") && !k.startsWith("__ref_"));
    if (datasetKeys.length === 0) return;
    saveToHistory(); clearFittedModelsCache();
    datasetKeys.forEach(key => {
        for (let i = 0; i < persistentDatasets[key].angles.length; i++) persistentDatasets[key].angles[i] += shiftVal;
    });
    refreshCheckboxTargetsPanel(); updateChartCanvas();
}

function refreshCheckboxTargetsPanel() {
    const panel = document.getElementById('fit-targets-panel');
    const datasetKeys = Object.keys(persistentDatasets);
    const historicalCheckedStates = {};
    panel.querySelectorAll('input[type="checkbox"]').forEach(cb => { historicalCheckedStates[cb.value] = cb.checked; });

    panel.innerHTML = "";
    if (datasetKeys.length === 0) {
        panel.innerHTML = `<div style="color: #888888; font-size: 0.85rem; font-style: italic;">${escapeHtml(APP_CONFIG.noLayersText)}</div>`;
        if (APP_CONFIG.hasAdjust && typeof refreshAdjustTargets === 'function') refreshAdjustTargets();
        return;
    }

    datasetKeys.forEach(key => {
        const wrapper = document.createElement('div');
        wrapper.style.display = 'flex'; wrapper.style.alignItems = 'center'; wrapper.style.justifyContent = 'space-between'; wrapper.style.width = '100%'; wrapper.style.margin = '4px 0';
        const leftDiv = document.createElement('div');
        leftDiv.className = 'checkbox-container'; leftDiv.style.margin = '0';

        const isFitOrRef = key.startsWith("__fit_") || key.startsWith("__ref_");
        if (!isFitOrRef) {
            const cb = document.createElement('input');
            cb.type = 'checkbox'; cb.id = `fit-check-${key}`; cb.value = key;
            cb.checked = historicalCheckedStates[key] !== undefined ? historicalCheckedStates[key] : true;
            if (APP_CONFIG.checkboxTogglesVisibility) cb.onchange = updateChartCanvas;
            const label = document.createElement('label');
            label.htmlFor = cb.id; label.innerText = persistentDatasets[key].label; label.style.fontSize = '0.85rem'; label.style.cursor = 'pointer';
            leftDiv.appendChild(cb); leftDiv.appendChild(label);
        } else {
            const data = persistentDatasets[key];
            let url = null;
            if (key.startsWith("__ref_")) {
                url = data.rruffUrl || null;
                if (!url && (key.startsWith("__ref_rruff_") || !APP_CONFIG.codFallbackUrl)) {
                    url = rruffUrl(data.rruffName, data.rruffId);
                } else if (!url && typeof codUrl === 'function' && (key.startsWith("__ref_cod_") || key.startsWith("__ref_lib_"))) {
                    url = codUrl(data.rruffId);
                }
            }
            let el;
            if (url) {
                el = document.createElement('a');
                el.href = url; el.target = '_blank'; el.rel = 'noopener';
                el.title = 'Open reference page';
                el.style.color = '#0d6efd'; el.style.textDecoration = 'underline';
            } else {
                el = document.createElement('span');
                el.style.fontStyle = 'italic'; el.style.color = '#555555';
            }
            el.innerText = data.label;
            el.style.fontSize = '0.85rem';
            leftDiv.appendChild(el);
        }
        const delSpan = document.createElement('span');
        delSpan.innerText = "❌"; delSpan.title = "Remove this layer"; delSpan.style.cursor = "pointer"; delSpan.style.fontSize = "0.82rem"; delSpan.style.marginLeft = "8px";
        delSpan.onclick = function () { removeSpecificDataset(key); };
        wrapper.appendChild(leftDiv); wrapper.appendChild(delSpan); panel.appendChild(wrapper);
    });
    if (APP_CONFIG.hasAdjust && typeof refreshAdjustTargets === 'function') refreshAdjustTargets();
}

function removeSpecificDataset(key) {
    saveToHistory();
    if (persistentDatasets[key]) delete persistentDatasets[key];
    Object.keys(persistentDatasets).forEach(k => { if (k.startsWith("__fit_") && k.endsWith('_' + key)) delete persistentDatasets[k]; });
    if (Object.keys(persistentDatasets).filter(k => !k.startsWith("__fit_")).length === 0) {
        document.querySelector("#results-matrix-sheet tbody").innerHTML = "";
        document.getElementById('results-dashboard').style.display = "none";
        peakGuessesX = [];
    }
    refreshCheckboxTargetsPanel(); updateChartCanvas();
}

function toggleNormalizationMode() {
    if (Object.keys(persistentDatasets).length === 0) { alert("Load data first."); return; }
    normalizationModeActive = !normalizationModeActive;
    const btn = document.getElementById('btn-normalize-toggle');
    if (normalizationModeActive) {
        if (fittingModeActive) toggleFittingMode();
        btn.innerText = "⚖️ Mode: SELECT PEAK"; btn.classList.add('active');
    } else {
        btn.innerText = "⚖️ Normalize to Peak"; btn.classList.remove('active');
    }
}

function toggleFittingMode() {
    if (Object.keys(persistentDatasets).length === 0) { alert("Load data first."); return; }
    fittingModeActive = !fittingModeActive;
    const btn = document.getElementById('btn-fit-toggle');
    const runBtn = document.getElementById('btn-run-fit');
    if (fittingModeActive) {
        if (normalizationModeActive) toggleNormalizationMode();
        btn.innerText = "🎯 Peak Selection: ACTIVE"; btn.classList.add('active'); runBtn.style.display = "block";
    } else {
        btn.innerText = "🎯 Peak Selection: OFF"; btn.classList.remove('active'); runBtn.style.display = "none";
    }
}

function subtractBackgroundFromPlotted() {
    const dataKeys = Object.keys(persistentDatasets).filter(k => !k.startsWith("__fit_") && !k.startsWith("__ref_"));
    if (dataKeys.length === 0) { alert("No active profiles loaded to baseline-correct."); return; }
    saveToHistory(); clearFittedModelsCache();
    dataKeys.forEach(key => {
        const dataset = persistentDatasets[key];
        const intensities = dataset.intensities;
        if (intensities.length < 3) return;
        const bg = snipBackground(intensities, 40);
        for (let i = 0; i < intensities.length; i++) dataset.intensities[i] = intensities[i] - bg[i];
    });
    updateChartCanvas();
}

function executePeakOptimization() {
    if (peakGuessesX.length === 0) { alert("Right-click on the plot to specify initial peak centers."); return; }
    const panel = document.getElementById('fit-targets-panel');
    const keysToFit = [];
    panel.querySelectorAll('input[type="checkbox"]:checked').forEach(cb => { keysToFit.push(cb.value); });
    if (keysToFit.length === 0) { alert("Please select at least one target checkbox in the panel list."); return; }

    saveToHistory();
    Object.keys(persistentDatasets).forEach(k => { if (k.startsWith("__fit_")) delete persistentDatasets[k]; });
    const tableBody = document.querySelector("#results-matrix-sheet tbody");
    tableBody.innerHTML = "";

    const initWid = APP_CONFIG.fitInitWidth;
    const minWid = APP_CONFIG.fitMinWidth;
    const dec = APP_CONFIG.fitDecimals;
    const unitSuffix = APP_CONFIG.fitUnitSuffix;

    keysToFit.forEach(key => {
        const rawX = persistentDatasets[key].angles;
        const rawY = persistentDatasets[key].intensities;
        const labelBase = persistentDatasets[key].label;
        let xFit = [...rawX], yFit = [...rawY];
        if (xFit.length > 1200) {
            const stride = Math.ceil(xFit.length / 1200);
            xFit = xFit.filter((_, i) => i % stride === 0);
            yFit = yFit.filter((_, i) => i % stride === 0);
        }
        const initialGuess = [];
        peakGuessesX.forEach(g_x => {
            let closestIdx = 0, minDiff = Infinity;
            for (let i = 0; i < xFit.length; i++) {
                const diff = Math.abs(xFit[i] - g_x);
                if (diff < minDiff) { minDiff = diff; closestIdx = i; }
            }
            initialGuess.push(yFit[closestIdx], g_x, initWid);
        });
        function sumOfSquaredErrors(params) {
            let sse = 0;
            for (let i = 0; i < xFit.length; i++) {
                const x = xFit[i]; let modelY = 0;
                for (let p = 0; p < params.length; p += 3) {
                    const amp = params[p], cent = params[p + 1], wid = params[p + 2];
                    if (amp < 0 || wid < minWid) return Infinity;
                    modelY += amp * Math.exp(-Math.pow((x - cent) / wid, 2));
                }
                const err = yFit[i] - modelY;
                sse += err * err;
            }
            return sse;
        }
        const pOpt = nelderMeadOptimization(sumOfSquaredErrors, initialGuess);
        const yFitTotal = new Array(rawX.length).fill(0);
        let peakCounter = 1;
        for (let p = 0; p < pOpt.length; p += 3) {
            const amp = pOpt[p], cent = pOpt[p + 1], wid = pOpt[p + 2];
            const yPeak = new Array(rawX.length);
            for (let i = 0; i < rawX.length; i++) {
                const val = amp * Math.exp(-Math.pow((rawX[i] - cent) / wid, 2));
                yPeak[i] = val; yFitTotal[i] += val;
            }
            persistentDatasets[`__fit_peak_${peakCounter}_${key}`] = { angles: rawX, intensities: yPeak, label: `${labelBase} Pk ${peakCounter} Fit` };
            const fwhm = 2.0 * Math.sqrt(Math.LN2) * wid;
            const tr = document.createElement('tr');
            tr.innerHTML = `<td>${escapeHtml(labelBase)}</td><td>Peak ${peakCounter}</td><td>${cent.toFixed(dec)}${unitSuffix}</td><td>${amp.toFixed(1)}</td><td>${fwhm.toFixed(dec)}${unitSuffix}</td>`;
            tableBody.appendChild(tr);
            peakCounter++;
        }
        persistentDatasets[`__fit_composite_${key}`] = { angles: rawX, intensities: yFitTotal, label: `${labelBase} Total Fit` };
    });
    document.getElementById('results-dashboard').style.display = "block";
    refreshCheckboxTargetsPanel(); updateChartCanvas();
}

async function pickFiles() {
    if (window.showOpenFilePicker) {
        try {
            const handles = await window.showOpenFilePicker({ multiple: true, excludeAcceptAllOption: false, types: FILE_PICKER_TYPES });
            const files = [];
            for (const h of handles) files.push(await h.getFile());
            if (files.length) handleFileSelections({ target: { files: files, value: '' } });
            return;
        } catch (e) {
            if (e && e.name === 'AbortError') return;
        }
    }
    document.getElementById(APP_CONFIG.fileInputId).click();
}

// ---- HDF5 attribute & flat-layout helpers ----
function attrRaw(a) { return (a && a.value !== undefined) ? a.value : a; }

function attrToString(a) {
    let v = attrRaw(a);
    if (v == null) return "";
    if (Array.isArray(v)) v = v[0];
    if (v instanceof Uint8Array) return new TextDecoder("utf-8").decode(v).replace(/\0+$/, "").trim();
    return String(v).replace(/\0+$/, "").trim();
}

function attrToArray(a) {
    const v = attrRaw(a);
    if (v == null) return [];
    if (ArrayBuffer.isView(v)) return v;
    if (Array.isArray(v)) return v;
    return [v];
}

function flatStringCol(f, name, count) {
    const d = f.get(name);
    if (!d) return null;
    let v;
    try { v = d.value; } catch (e) { return null; }
    if (v == null) return null;
    if (typeof v === "string") return [v];
    if (Array.isArray(v) || typeof v[0] === "string") {
        return Array.from(v, s => (typeof s === "string" ? s : String(s)));
    }
    if (v instanceof Uint8Array && count > 0 && v.length % count === 0) {
        const w = v.length / count, dec = new TextDecoder();
        const out = new Array(count);
        for (let i = 0; i < count; i++) {
            let end = (i + 1) * w;
            while (end > i * w && v[end - 1] === 0) end--;
            out[i] = dec.decode(v.subarray(i * w, end));
        }
        return out;
    }
    return null;
}

function flatEntries(f, fileSource, urlFor) {
    const pa = f.get("peaks_all"), of = f.get("offsets");
    if (!pa || !of) return null;
    const ia = f.get("inten_all");
    const asF32 = v => (v instanceof Float32Array ? v : Float32Array.from(v));
    const peaksAll = asF32(pa.value);
    const intenAll = ia ? asF32(ia.value) : null;
    const offs = of.value;
    if (!offs || offs.length < 2) return null;
    const n = offs.length - 1;

    const groups = flatStringCol(f, "group", n);
    const names = flatStringCol(f, "name", n);
    const forms = flatStringCol(f, "formula", n);
    const ids = flatStringCol(f, "id", n);
    const urls = flatStringCol(f, "url", n);
    const sgs = flatStringCol(f, "sg", n);

    const out = new Array(n);
    for (let i = 0; i < n; i++) {
        const lo = Number(offs[i]), hi = Number(offs[i + 1]);
        const id = (ids && ids[i]) || String(i);
        out[i] = {
            name: (names && names[i]) || id,
            id: id,
            group: (groups && groups[i]) || id,
            source: fileSource,
            formula: (forms && forms[i]) || "",
            sg: (sgs && sgs[i]) || "",
            url: (urls && urls[i]) || (urlFor ? urlFor(id) : ""),
            peaks: peaksAll.subarray(lo, hi),
            intensities: intenAll ? intenAll.subarray(lo, hi) : new Float32Array(0),
            x: new Float32Array(0),
            y: new Float32Array(0)
        };
    }
    return out;
}

// ---- Reference Databases: RRUFF + Multi-Library (.h5) Manager ----
const LIB_MAX_LIBRARY_BYTES = 1.2e9;
const LIB_CURVES_MAX_BYTES = 1.5e8;
const LIB_IDB_MAX_BYTES = 3.0e8;
const HDF5_MAGIC = [0x89, 0x48, 0x44, 0x46, 0x0d, 0x0a, 0x1a, 0x0a];

let rruffLibrary = [];
let rruffServerOffer = null;
let loadedLibraries = [];   // [{name, file, key, entries, active}]
let serverOffers = [];
let dbHits = [];
let dbSelected = -1;
let dbMatchRecords = [];
const dbDisabled = new Set();
const _discoverCache = new Map();
const _headSizeCache = new Map();

function showInitBanner(msg, frac) {
    const b = document.getElementById('init-banner');
    if (!b) return;
    const m = document.getElementById('init-banner-msg');
    const track = document.getElementById('init-banner-track');
    const fill = document.getElementById('init-banner-fill');
    if (m) m.innerText = msg;
    if (track && fill) {
        if (typeof frac === 'number' && isFinite(frac)) {
            track.style.display = 'block';
            fill.style.width = Math.max(0, Math.min(100, frac * 100)).toFixed(1) + '%';
        } else {
            track.style.display = 'none';
        }
    }
    b.style.display = 'block';
}

function hideInitBanner() {
    const b = document.getElementById('init-banner');
    if (b) b.style.display = 'none';
}

function idbOpen() {
    return new Promise((res, rej) => {
        const r = indexedDB.open(IDB_NAME, 1);
        r.onupgradeneeded = () => r.result.createObjectStore(IDB_STORE);
        r.onsuccess = () => res(r.result);
        r.onerror = () => rej(r.error);
    });
}
async function idbSaveKey(key, buf) {
    const db = await idbOpen();
    return new Promise((res, rej) => {
        const tx = db.transaction(IDB_STORE, "readwrite");
        tx.objectStore(IDB_STORE).put(buf, key);
        tx.oncomplete = () => { db.close(); res(); };
        tx.onerror = () => rej(tx.error);
    });
}
async function idbLoadKey(key) {
    const db = await idbOpen();
    return new Promise((res, rej) => {
        const tx = db.transaction(IDB_STORE, "readonly");
        const g = tx.objectStore(IDB_STORE).get(key);
        g.onsuccess = () => { db.close(); res(g.result || null); };
        g.onerror = () => rej(g.error);
    });
}
async function idbClearKey(key) {
    const db = await idbOpen();
    return new Promise((res, rej) => {
        const tx = db.transaction(IDB_STORE, "readwrite");
        tx.objectStore(IDB_STORE).delete(key);
        tx.oncomplete = () => { db.close(); res(); };
        tx.onerror = () => rej(tx.error);
    });
}
async function idbSaveLibrary(buf) { return idbSaveKey(IDB_KEY, buf); }
async function idbLoadLibrary() { return idbLoadKey(IDB_KEY); }

async function forgetSavedLibrary() {
    try {
        const db = await idbOpen();
        await new Promise((res, rej) => {
            const tx = db.transaction(IDB_STORE, "readwrite");
            tx.objectStore(IDB_STORE).clear();
            tx.oncomplete = () => { db.close(); res(); };
            tx.onerror = () => rej(tx.error);
        });
    } catch (e) { /* nothing cached or storage unavailable */ }
    rruffLibrary = [];
    loadedLibraries.length = 0;
    dbDisabled.clear();
    dbRefresh();
    dbUpdateStatus("Saved libraries cleared. Add one with \u{1F4DA} Add .h5 librar(ies).");
}

function isHdf5(buffer) {
    const sig = new Uint8Array(buffer.slice(0, 4));
    return sig[0] === 0x89 && sig[1] === 0x48 && sig[2] === 0x44 && sig[3] === 0x46;
}

function fmtBytes(n) {
    if (!n || n < 0) return '';
    return n >= 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1e3))} KB`;
}

async function fetchArrayBufferWithProgress(url, onProgress, timeoutMs) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs);
    try {
        const resp = await fetch(url, { signal: ctrl.signal });
        if (!resp.ok) return { ok: false };
        const len = +(resp.headers.get('content-length') || 0);
        if (resp.body && resp.body.getReader && len > 0) {
            const reader = resp.body.getReader();
            const chunks = []; let received = 0;
            while (true) {
                const { done, value } = await reader.read();
                if (done) break;
                chunks.push(value); received += value.length;
                if (onProgress) onProgress(received, len);
            }
            const out = new Uint8Array(received);
            let off = 0;
            for (const c of chunks) { out.set(c, off); off += c.length; }
            return { ok: true, buffer: out.buffer };
        }
        return { ok: true, buffer: await resp.arrayBuffer() };
    } finally {
        clearTimeout(timer);
    }
}

async function rangeProbe(url) {
    const ctrl = new AbortController();
    try {
        const r = await fetch(url, { headers: { Range: 'bytes=0-7' }, signal: ctrl.signal });
        if (!r.ok) { ctrl.abort(); return null; }
        let buf;
        if (r.status === 206) {
            buf = new Uint8Array(await r.arrayBuffer());
        } else if (r.body && r.body.getReader) {
            const reader = r.body.getReader();
            const acc = new Uint8Array(8);
            let got = 0;
            while (got < 8) {
                const { done, value } = await reader.read();
                if (done || !value) break;
                const take = Math.min(8 - got, value.length);
                acc.set(value.subarray(0, take), got);
                got += take;
            }
            try { await reader.cancel(); } catch (e) {}
            ctrl.abort();
            buf = acc.subarray(0, got);
        } else {
            ctrl.abort();
            return null;
        }
        if (buf.length < 8 || !HDF5_MAGIC.every((b, i) => buf[i] === b)) return null;
        const cr = r.headers.get('content-range');
        if (cr) {
            const total = parseInt(cr.split('/').pop(), 10);
            if (!isNaN(total)) return total;
        }
        const len = r.headers.get('content-length');
        return len && parseInt(len, 10) > 8 ? parseInt(len, 10) : 0;
    } catch (e) { return null; }
}

async function headSize(url) {
    if (_headSizeCache.has(url)) return _headSizeCache.get(url);
    let res = null;
    try {
        const r = await fetch(url, { method: 'HEAD' });
        if (r.ok) {
            const ct = (r.headers.get('content-type') || '').toLowerCase();
            if (!ct.includes('text/html')) {
                const len = r.headers.get('content-length');
                res = len ? parseInt(len, 10) : 0;
            }
            _headSizeCache.set(url, res);
            return res;
        }
    } catch (e) { /* HEAD unsupported or blocked */ }
    res = await rangeProbe(url);
    _headSizeCache.set(url, res);
    return res;
}

async function discoverLibraryUrls(paramName, manifestName, defaultName) {
    const params = new URLSearchParams(location.search);
    const explicit = params.get(paramName);
    if (explicit) return explicit.split(',').map(s => s.trim()).filter(Boolean).map(url => ({ url }));

    if (_discoverCache.has(manifestName)) return _discoverCache.get(manifestName);
    const p = (async () => {
        const found = [];
        try {
            const r = await fetch(manifestName, { cache: 'no-cache' });
            if (r.ok) {
                const list = await r.json();
                for (const item of (Array.isArray(list) ? list : (list.libraries || []))) {
                    if (typeof item === 'string') { found.push({ url: item }); continue; }
                    if (!item) continue;
                    const url = item.file || item.url || item.path || item.name;
                    if (!url) continue;
                    found.push({
                        url,
                        label: item.label || item.title || item.name || null,
                        note: item.note || item.description || item.desc || null,
                        panel: (item.panel || '').toLowerCase() || null
                    });
                }
            }
        } catch (e) { /* no manifest */ }
        if (found.length) return found;

        try {
            const r = await fetch('./', { cache: 'no-cache' });
            if (r.ok && (r.headers.get('content-type') || '').includes('html')) {
                const html = await r.text();
                const seen = new Set();
                for (const m of html.matchAll(/href="([^"?#]+\.(?:h5|hdf5))"/gi)) {
                    let href = m[1];
                    try { href = decodeURIComponent(href); } catch (e) {}
                    if (href.startsWith('http') && !href.startsWith(location.origin)) continue;
                    const name = href.split('/').pop();
                    if (name && !seen.has(name)) { seen.add(name); found.push({ url: name }); }
                }
            }
        } catch (e) { /* no index */ }
        if (found.length) return found;

        const base = [HOST_LIBRARY_URL, defaultName].concat(
            (typeof DB_CANDIDATE_LIBRARIES !== 'undefined') ? DB_CANDIDATE_LIBRARIES : []);
        const candidates = [], seen = new Set();
        for (const b of base) {
            if (!b) continue;
            for (const c of [b, b.replace(/\.(h5|hdf5)$/i, '_web.$1'), b.replace(/\.(h5|hdf5)$/i, '_flat.$1')]) {
                const k = c.toLowerCase();
                if (!seen.has(k)) { seen.add(k); candidates.push(c); }
            }
        }
        const sizes = await Promise.all(candidates.map(c => headSize(c)));
        const hits = [];
        for (let i = 0; i < candidates.length; i++) {
            if (sizes[i] !== null) hits.push({ url: candidates[i] });
        }
        return hits;
    })();
    _discoverCache.set(manifestName, p);
    return p;
}

function excludeOwnedByOtherPanels(entries) {
    const owned = HOST_LIBRARY_URL.split('/').pop().toLowerCase();
    return entries.filter(e => {
        const base = e.url.split('/').pop().toLowerCase();
        return e.panel !== 'rruff' && base !== owned && !base.includes('rruff');
    });
}

function rruffManifestEntry(entries) {
    return (entries || []).find(e => e.panel === 'rruff'
        || e.url.split('/').pop().toLowerCase().includes('rruff')) || null;
}

async function dbDiagnoseDiscovery() {
    const names = [HOST_LIBRARY_URL, ...DB_CANDIDATE_LIBRARIES];
    console.log('%cLibrary discovery diagnosis', 'font-weight:bold');
    try {
        const r = await fetch('libraries.json', { cache: 'no-cache' });
        console.log('libraries.json:', r.ok ? await r.text() : `not found (${r.status})`);
    } catch (e) { console.log('libraries.json: not found'); }
    try {
        const r = await fetch('./', { cache: 'no-cache' });
        const ct = r.headers.get('content-type') || '';
        const txt = r.ok && ct.includes('html') ? await r.text() : '';
        const hrefs = [...txt.matchAll(/href="([^"?#]+\.(?:h5|hdf5))"/gi)].map(m => m[1]);
        console.log('directory index:', r.ok ? `${ct} — .h5 links: ${hrefs.length ? hrefs.join(', ') : 'none'}` : `no (${r.status})`);
    } catch (e) { console.log('directory index: not available'); }
    for (const n of names) {
        let head = 'n/a', range = 'n/a';
        try {
            const r = await fetch(n, { method: 'HEAD' });
            head = `${r.status} ${r.headers.get('content-type') || ''} len=${r.headers.get('content-length') || '-'}`;
        } catch (e) { head = 'threw: ' + e.message; }
        try {
            const v = await rangeProbe(n);
            range = v === null ? 'rejected' : `${(v / 1e6).toFixed(0)} MB`;
        } catch (e) { range = 'threw'; }
        console.log(`  ${n}\n      HEAD: ${head}\n      range probe: ${range}`);
    }
    console.log('A library is offered when the range probe reports a size.');
}

function rruffUrl(name, id, stored) {
    if (stored) return stored;
    if (id && /^R\d+/.test(id)) return 'https://rruff.info/' + id;
    if (name) return 'https://rruff.info/' + encodeURIComponent(String(name).toLowerCase());
    return null;
}

async function ingestLibraryBytes(arrayBuffer, sourceLabel) {
    showInitBanner('⏳ Initializing RRUFF library…', 0);
    await new Promise(r => setTimeout(r, 0));
    try {
        const lib = await window.loadH5Wasm();
        const h5 = lib.h5, FS = lib.FS;
        const fsName = `rrufflib_${Date.now()}.h5`;
        FS.writeFile(fsName, new Uint8Array(arrayBuffer));
        arrayBuffer = null;
        let f, out = [];
        try {
            f = new h5.File(fsName, "r");
            const sp = f.get("spectra");
            if (!sp) throw new Error("Not a RRUFF library (no 'spectra' group).");
            const names = sp.keys();
            const f32 = v => (v == null ? new Float32Array(0)
                                        : (v instanceof Float32Array ? v : Float32Array.from(v)));
            for (let idx = 0; idx < names.length; idx++) {
                try {
                    const gname = names[idx];
                    const g = f.get("spectra/" + gname);
                    if (g && g.attrs) {
                        const name = attrToString(g.attrs["name"]) || gname;
                        const id = attrToString(g.attrs["rruff_id"]);
                        const url = attrToString(g.attrs["url"]);
                        const pkds = f.get("spectra/" + gname + "/peaks");
                        const inds = f.get("spectra/" + gname + "/intensities");
                        const peaks = f32(pkds ? pkds.value : attrToArray(g.attrs["peaks"]));
                        const intensities = f32(inds ? inds.value : attrToArray(g.attrs["intensities"]));
                        const xds = f.get("spectra/" + gname + "/x");
                        const yds = f.get("spectra/" + gname + "/y");
                        out.push({
                            name, id, url, peaks, intensities,
                            x: xds ? f32(xds.value) : new Float32Array(0),
                            y: yds ? f32(yds.value) : new Float32Array(0)
                        });
                    }
                } catch (e) { continue; }
                if (idx % 300 === 0) {
                    showInitBanner(`⏳ Initializing RRUFF library… (${idx}/${names.length})`, idx / Math.max(1, names.length));
                    await new Promise(r => setTimeout(r, 0));
                }
            }
        } finally {
            try { if (f) f.close(); } catch (e) {}
            try { FS.unlink(fsName); } catch (e) {}
        }
        rruffLibrary = out;
        dbUpdateStatus(`RRUFF library${sourceLabel ? ' (' + sourceLabel + ')' : ''}: ${out.length} ${APP_CONFIG.countNoun} (precomputed peaks). Search or Match.`);
        dbRefresh();
        return out.length;
    } finally {
        hideInitBanner();
    }
}

async function ingestGenericLibraryBytes(arrayBuffer) {
    const bytes = arrayBuffer.byteLength;
    const mb = (bytes / 1e6).toFixed(0);
    if (bytes > LIB_MAX_LIBRARY_BYTES) {
        throw new Error(
            `library is ${mb} MB — too large for a browser tab. Rebuild it ` +
            `with coarser storage (--peaks-only --flat). The full library still works in the desktop app.`);
    }
    const keepCurves = bytes <= LIB_CURVES_MAX_BYTES;
    showInitBanner('⏳ Initializing reference library…', 0);
    await new Promise(r => setTimeout(r, 0));
    try {
        const lib = await window.loadH5Wasm();
        const h5 = lib.h5, FS = lib.FS;
        const fsName = `speclib_${Date.now()}.h5`;
        FS.writeFile(fsName, new Uint8Array(arrayBuffer));
        arrayBuffer = null;
        let f, out = [];
        try {
            f = new h5.File(fsName, "r");
            const sp = f.get("spectra");
            const rawSrc = attrToString(f.attrs && f.attrs["source"]);
            const fmtHint = (attrToString(f.attrs && f.attrs["Format"]) + " " + attrToString(f.attrs && f.attrs["Source"])).toLowerCase();
            const fileSource = rawSrc || (fmtHint.includes("rruff") ? "RRUFF" : APP_CONFIG.defaultLibSource);
            if (!sp) {
                const flatUrlFn = fileSource === "RRUFF" ? (id => rruffUrl("", id))
                                : (fileSource === "COD" && typeof codUrl === "function") ? codUrl
                                : (fileSource === "ROD" && typeof rodUrl === "function") ? rodUrl
                                : null;
                const flat = flatEntries(f, fileSource, flatUrlFn);
                if (!flat) throw new Error("Not a reference library (no 'spectra' group).");
                out = flat;
            }
            const names = sp ? sp.keys() : [];
            const f32 = v => (v == null ? new Float32Array(0)
                                        : (v instanceof Float32Array ? v : Float32Array.from(v)));
            const tick = Math.max(1, Math.floor(names.length / 50));
            for (let idx = 0; idx < names.length; idx++) {
                try {
                    const gname = names[idx];
                    const g = f.get("spectra/" + gname);
                    if (!g || !g.attrs) continue;
                    const xds = f.get("spectra/" + gname + "/x");
                    const yds = f.get("spectra/" + gname + "/y");
                    const pkds = f.get("spectra/" + gname + "/peaks");
                    const inds = f.get("spectra/" + gname + "/intensities");
                    const source = attrToString(g.attrs["source"]) || fileSource;
                    const entryName = attrToString(g.attrs["name"]) || gname;
                    const entryId = attrToString(g.attrs["cod_id"]) || attrToString(g.attrs["rod_id"])
                                  || attrToString(g.attrs["rruff_id"]) || gname;
                    const fallbackUrl = (source === "COD" && typeof codUrl === "function") ? codUrl(entryId)
                                      : (source === "ROD" && typeof rodUrl === "function") ? rodUrl(entryId)
                                      : (source === "RRUFF") ? rruffUrl(entryName, entryId)
                                      : null;
                    out.push({
                        name: entryName,
                        id: entryId,
                        source: source,
                        codId: attrToString(g.attrs["cod_id"]),
                        formula: attrToString(g.attrs["formula"]),
                        sg: attrToString(g.attrs["sg"]),
                        mineral: attrToString(g.attrs["mineral"]),
                        collection: attrToString(g.attrs["collection"]),
                        laser: attrToString(g.attrs["laser_nm"]),
                        url: attrToString(g.attrs["url"]) || fallbackUrl || "",
                        codUrl: attrToString(g.attrs["cod_url"]),
                        peaks: f32(pkds ? pkds.value : attrToArray(g.attrs["peaks"])),
                        intensities: f32(inds ? inds.value : attrToArray(g.attrs["intensities"])),
                        x: (keepCurves && xds) ? f32(xds.value) : new Float32Array(0),
                        y: (keepCurves && yds) ? f32(yds.value) : new Float32Array(0)
                    });
                } catch (e) { continue; }
                if (idx % tick === 0) {
                    showInitBanner(`⏳ Initializing reference library… (${idx}/${names.length})`, idx / Math.max(1, names.length));
                    await new Promise(r => setTimeout(r, 0));
                }
            }
        } finally {
            try { if (f) f.close(); } catch (e) {}
            try { FS.unlink(fsName); } catch (e) {}
        }
        return out;
    } finally {
        hideInitBanner();
    }
}

async function saveLibraryIndex() {
    try {
        await idbSaveKey(APP_CONFIG.libIdbIndexKey, loadedLibraries.map(l => ({
            name: l.name, file: l.file || null, key: l.key, active: l.active
        })));
    } catch (e) {}
}

async function addDbLibrary(event) {
    const files = Array.from(event.target.files || []);
    event.target.value = '';
    for (const file of files) {
        dbUpdateStatus(`Loading ${file.name} …`);
        try {
            const buf = await file.arrayBuffer();
            const entries = await ingestGenericLibraryBytes(buf);
            const key = APP_CONFIG.libKeyPrefix + file.name;
            const existing = loadedLibraries.findIndex(l => l.key === key || l.file === file.name);
            if (existing >= 0) loadedLibraries.splice(existing, 1);
            loadedLibraries.push({ name: file.name, file: file.name, key, entries, active: true });
            dbDisabled.delete('lib:' + key);
            if (buf.byteLength <= LIB_IDB_MAX_BYTES) { try { await idbSaveKey(key, buf); } catch (e) {} }
        } catch (err) {
            dbUpdateStatus("Could not open " + file.name + ": " + err.message);
            if (/too large for a browser tab/.test(err.message)) alert(err.message);
        }
    }
    await saveLibraryIndex();
    dbRefresh();
}

function removeLoadedLibrary(idx) {
    const lib = loadedLibraries[idx]; if (!lib) return;
    dbDisabled.delete('lib:' + lib.key);
    idbClearKey(lib.key).catch(() => {});
    loadedLibraries.splice(idx, 1);
    saveLibraryIndex();
    dbRefresh();
}

function dbSyncOffersVisibility() {
    const host = document.getElementById('db-offers'); if (!host) return;
    host.style.display = host.children.length ? 'flex' : 'none';
}

function renderRruffOffer() {
    const host = document.getElementById('db-offers'); if (!host) return;
    Array.from(host.querySelectorAll('[data-rruff-offer]')).forEach(n => n.remove());
    if (!rruffServerOffer || rruffServerOffer.loaded) { dbSyncOffersVisibility(); return; }
    host.style.display = 'flex';
    const o = rruffServerOffer;
    const wrap = document.createElement('div');
    wrap.setAttribute('data-rruff-offer', '1');
    wrap.style.display = 'flex'; wrap.style.alignItems = 'center'; wrap.style.gap = '6px';
    const lbl = document.createElement('span');
    lbl.style.flex = '1'; lbl.style.fontSize = '0.78rem'; lbl.style.overflow = 'hidden';
    lbl.style.textOverflow = 'ellipsis'; lbl.style.whiteSpace = 'nowrap';
    lbl.title = o.url;
    lbl.innerText = `\uD83D\uDCE6 ${o.name}` + (o.size ? ` (${fmtBytes(o.size)})` : '');
    const btn = document.createElement('button');
    btn.className = 'btn-crop';
    btn.style.width = 'auto'; btn.style.padding = '3px 10px'; btn.style.fontSize = '0.75rem';
    btn.innerText = o.busy ? '\u2026' : 'Load';
    btn.disabled = !!o.busy;
    btn.onclick = loadRruffServerLibrary;
    wrap.appendChild(lbl); wrap.appendChild(btn); host.appendChild(wrap);
    dbSyncOffersVisibility();
}

async function loadRruffServerLibrary() {
    const o = rruffServerOffer;
    if (!o || o.loaded || o.busy) return;
    if (rruffLibrary && rruffLibrary.length) {
        o.loaded = true;
        dbRefresh();
        return;
    }
    o.busy = true; renderRruffOffer();
    showInitBanner('\u23F3 Downloading RRUFF library\u2026', 0);
    try {
        const res = await fetchArrayBufferWithProgress(o.url, function (recv, total) {
            if (total) showInitBanner(
                `\u23F3 Downloading RRUFF library\u2026 ${Math.round(recv / total * 100)}% ` +
                `(${(recv / 1e6).toFixed(1)}/${(total / 1e6).toFixed(1)} MB)`, recv / total);
        }, 120000);
        if (!res.ok || !isHdf5(res.buffer)) throw new Error("not an HDF5 library");
        await ingestLibraryBytes(res.buffer, 'from server');
        try { await idbSaveLibrary(res.buffer); } catch (e) {}
        o.loaded = true;
        dbRefresh();
    } catch (err) {
        dbUpdateStatus(`Could not load ${o.name}: ${err.message}`);
    } finally {
        hideInitBanner();
        o.busy = false; renderRruffOffer();
    }
}

function renderServerOffers() {
    const host = document.getElementById('db-offers'); if (!host) return;
    const pending = serverOffers.filter(o => !o.loaded);
    Array.from(host.querySelectorAll('[data-lib-offer]')).forEach(n => n.remove());
    if (!pending.length) { renderRruffOffer(); dbSyncOffersVisibility(); return; }
    host.style.display = 'flex';

    const hdr = document.createElement('div');
    hdr.setAttribute('data-lib-offer', '1');
    hdr.style.fontSize = '0.78rem'; hdr.style.fontWeight = 'bold'; hdr.style.color = '#084298';
    hdr.innerText = `📦 ${pending.length} librar${pending.length === 1 ? 'y' : 'ies'} available on the server`;
    host.appendChild(hdr);

    serverOffers.forEach((o, idx) => {
        if (o.loaded) return;
        const row = document.createElement('div');
        row.setAttribute('data-lib-offer', '1');
        row.style.display = 'flex'; row.style.alignItems = 'center'; row.style.gap = '6px';
        const lbl = document.createElement('div');
        lbl.style.flex = '1'; lbl.style.minWidth = '0'; lbl.title = o.url;
        const head = document.createElement('div');
        head.style.fontSize = '0.78rem'; head.style.overflow = 'hidden';
        head.style.textOverflow = 'ellipsis'; head.style.whiteSpace = 'nowrap';
        head.innerText = (o.label || o.name) + (o.size ? ` (${fmtBytes(o.size)})` : '');
        lbl.appendChild(head);
        if (o.note) {
            const sub = document.createElement('div');
            sub.style.fontSize = '0.7rem'; sub.style.color = '#6c757d';
            sub.style.overflow = 'hidden'; sub.style.textOverflow = 'ellipsis'; sub.style.whiteSpace = 'nowrap';
            sub.innerText = o.note;
            lbl.appendChild(sub);
        }
        const btn = document.createElement('button');
        btn.className = 'btn-crop';
        btn.style.width = 'auto'; btn.style.padding = '3px 10px'; btn.style.fontSize = '0.75rem';
        btn.innerText = o.busy ? '…' : 'Load';
        btn.disabled = !!o.busy;
        btn.onclick = () => loadServerLibrary(idx);
        row.appendChild(lbl); row.appendChild(btn);
        host.appendChild(row);
    });

    if (pending.length > 1) {
        const all = document.createElement('button');
        all.setAttribute('data-lib-offer', '1');
        all.className = 'btn-crop';
        all.style.padding = '4px'; all.style.fontSize = '0.75rem';
        all.innerText = `⬇ Load all (${fmtBytes(pending.reduce((s, o) => s + (o.size || 0), 0)) || 'unknown size'})`;
        all.onclick = async () => {
            for (let i = 0; i < serverOffers.length; i++) {
                if (!serverOffers[i].loaded) await loadServerLibrary(i);
            }
        };
        host.appendChild(all);
    }
    renderRruffOffer();
    dbSyncOffersVisibility();
}

async function loadServerLibrary(idx) {
    const o = serverOffers[idx];
    if (!o || o.loaded || o.busy) return;
    o.busy = true; renderServerOffers();
    showInitBanner(`\u23F3 Downloading ${o.name}\u2026`, 0);
    try {
        const res = await fetchArrayBufferWithProgress(o.url, function (recv, total) {
            if (total) showInitBanner(
                `\u23F3 Downloading ${o.name}\u2026 ${Math.round(recv / total * 100)}% ` +
                `(${(recv / 1e6).toFixed(1)}/${(total / 1e6).toFixed(1)} MB)`, recv / total);
        }, 120000);
        if (!res.ok || !isHdf5(res.buffer)) throw new Error("not an HDF5 library");
        const entries = await ingestGenericLibraryBytes(res.buffer);
        const key = APP_CONFIG.libServerPrefix + o.name;
        const existing = loadedLibraries.findIndex(l => l.key === key || l.file === o.name);
        if (existing >= 0) loadedLibraries.splice(existing, 1);
        loadedLibraries.push({ name: o.label || o.name, file: o.name, key, entries, active: true });
        if (res.buffer.byteLength <= LIB_IDB_MAX_BYTES) { try { await idbSaveKey(key, res.buffer); } catch (e) {} }
        await saveLibraryIndex();
        o.loaded = true;
        dbRefresh();
    } catch (err) {
        dbUpdateStatus(`Could not load ${o.name}: ${err.message}`);
    } finally {
        hideInitBanner();
        o.busy = false; renderServerOffers();
    }
}

async function tryAutoLoadLibrary() {
    try {
        const saved = await idbLoadLibrary();
        if (saved) { await ingestLibraryBytes(saved, 'restored'); return; }
    } catch (e) { /* no saved library */ }

    const params = new URLSearchParams(location.search);
    let url = params.get('lib'), label = null, note = null;
    if (!url) {
        try {
            const entry = rruffManifestEntry(await discoverLibraryUrls('__none__', 'libraries.json', HOST_LIBRARY_URL));
            if (entry) { url = entry.url; label = entry.label; note = entry.note; }
        } catch (e) {}
    }
    if (!url) url = HOST_LIBRARY_URL;
    const size = await headSize(url);
    if (size === null) return;
    rruffServerOffer = { url, name: label || url.split('/').pop(), size, note, loaded: false, busy: false };
    renderRruffOffer();
    dbUpdateStatus("A RRUFF library is available on the server \u2014 load it above, or open one below.");
}

async function tryAutoLoadGenericLibraries() {
    try {
        const index = await idbLoadKey(APP_CONFIG.libIdbIndexKey);
        if (index && index.length) {
            for (const meta of index) {
                try {
                    const buf = await idbLoadKey(meta.key);
                    if (!buf) continue;
                    const entries = await ingestGenericLibraryBytes(buf);
                    const isActive = meta.active !== false;
                    if (!isActive) dbDisabled.add('lib:' + meta.key);
                    loadedLibraries.push({ name: meta.name, file: meta.file || null, key: meta.key, entries, active: isActive });
                } catch (e) {}
            }
            dbRefresh();
        }
    } catch (e) {}

    let urls = [];
    try {
        urls = excludeOwnedByOtherPanels(
            await discoverLibraryUrls(APP_CONFIG.urlParam, 'libraries.json', APP_CONFIG.libHostUrl));
    } catch (e) { return; }

    serverOffers = [];
    for (const entry of urls) {
        const url = entry.url;
        const name = url.split('/').pop();
        const key = APP_CONFIG.libServerPrefix + name;
        if (loadedLibraries.some(l => l.key === key || l.file === name || l.name === name || l.name === "(server) " + name)) continue;
        const size = await headSize(url);
        if (size === null) continue;
        serverOffers.push({ url, name, size, loaded: false, busy: false, label: entry.label || null, note: entry.note || null });
    }
    renderServerOffers();
    if (serverOffers.length) {
        if (!loadedLibraries.length) dbUpdateStatus(`${serverOffers.length} librar(ies) available on the server — load one to search and match.`);
    } else if (!loadedLibraries.length && !rruffLibrary.length && !rruffServerOffer && location.protocol !== 'file:') {
        const dir = location.href.replace(/[^/]*$/, '');
        dbUpdateStatus(
            `No libraries found in ${dir} — put the .h5 files there, or list them in libraries.json, ` +
            `or pass ?${APP_CONFIG.urlParam}=<url>. Run dbDiagnoseDiscovery() in the console for detail.`);
    }
}

function dbSourceList() {
    const out = [];
    if (rruffLibrary && rruffLibrary.length) {
        out.push({ key: 'rruff-lib', label: 'RRUFF library', kind: 'rruff', count: rruffLibrary.length, entries: rruffLibrary });
    }
    loadedLibraries.forEach((lib, i) => {
        const src = (lib.entries[0] && lib.entries[0].source) || 'Library';
        out.push({ key: 'lib:' + lib.key, label: `${src} — ${lib.name}`, kind: 'lib',
                   count: lib.entries.length, entries: lib.entries, libIndex: i });
    });
    return out;
}

const dbEnabledSources = () => dbSourceList().filter(s => !dbDisabled.has(s.key));

function dbBadge(kind, entry) {
    if (kind === 'rruff') return 'RRUFF';
    const src = (entry && entry.source) || 'LIB';
    return src === 'OpenSpecy' ? 'SPECY' : src.toUpperCase().slice(0, 6);
}

function renderDbSources() {
    const host = document.getElementById('db-sources'); if (!host) return;
    const list = dbSourceList();
    host.innerHTML = "";
    if (!list.length) {
        host.innerHTML = '<div style="font-size:0.78rem; color:#6c757d; font-style:italic;">No sources loaded — add an .h5 library under Manage sources.</div>';
        return;
    }
    list.forEach(s => {
        const row = document.createElement('label');
        row.style.display = 'flex'; row.style.alignItems = 'center'; row.style.gap = '6px';
        row.style.fontSize = '0.8rem'; row.style.cursor = 'pointer';
        const cb = document.createElement('input');
        cb.type = 'checkbox'; cb.checked = !dbDisabled.has(s.key);
        cb.style.width = '13px'; cb.style.height = '13px';
        cb.onchange = () => {
            if (cb.checked) dbDisabled.delete(s.key); else dbDisabled.add(s.key);
            if (s.kind === 'lib' && loadedLibraries[s.libIndex]) {
                loadedLibraries[s.libIndex].active = cb.checked;
                saveLibraryIndex();
            }
            dbUpdateStatus();
        };
        const txt = document.createElement('span');
        txt.style.flex = '1'; txt.style.overflow = 'hidden';
        txt.style.textOverflow = 'ellipsis'; txt.style.whiteSpace = 'nowrap';
        txt.title = s.label;
        txt.innerHTML = `${escapeHtml(s.label)} <span style="color:#6c757d;">· ${s.count.toLocaleString()}</span>`;
        row.appendChild(cb); row.appendChild(txt);
        if (s.kind === 'lib') {
            const del = document.createElement('span');
            del.innerText = '❌'; del.title = 'Remove this library';
            del.style.cursor = 'pointer'; del.style.fontSize = '0.78rem';
            del.onclick = (e) => { e.preventDefault(); removeLoadedLibrary(s.libIndex); };
            row.appendChild(del);
        }
        host.appendChild(row);
    });
}

function dbUpdateStatus(msg) {
    const el = document.getElementById('db-status'); if (!el) return;
    if (msg) { el.innerText = msg; return; }
    const on = dbEnabledSources();
    const all = dbSourceList();
    if (!all.length) { el.innerText = "Add a library below, then search."; return; }
    const total = on.reduce((n, s) => n + s.count, 0);
    el.innerText = `${on.length}/${all.length} source(s) enabled · ${total.toLocaleString()} ${APP_CONFIG.countNoun}. Search, or mark peaks and Match.`;
}

function dbRefresh() { renderDbSources(); dbUpdateStatus(); }

function dbToggleManage() {
    const box = document.getElementById('db-manage');
    const btn = document.getElementById('db-manage-toggle');
    const open = box.style.display === 'flex';
    box.style.display = open ? 'none' : 'flex';
    btn.innerText = open ? '▾' : '▴';
}

function dbHaystack(kind, e) {
    if (kind === 'rruff') return `${e.name || ''} ${e.id || ''}`.toLowerCase();
    return `${e.name || ''} ${e.id || ''} ${e.formula || ''} ${e.sg || ''} ${e.mineral || ''} ${e.collection || ''} ${e.codId || ''}`.toLowerCase();
}

function dbSearch() {
    const q = document.getElementById('db-query').value.trim().toLowerCase();
    const resultsEl = document.getElementById('db-results');
    dbHits = []; dbSelected = -1;
    const sources = dbEnabledSources();
    if (!sources.length) { dbUpdateStatus("No sources enabled. Tick one above, or add a library under Manage sources."); return; }
    for (const s of sources) {
        for (const e of s.entries) {
            if (q && !dbHaystack(s.kind, e).includes(q)) continue;
            dbHits.push({ kind: s.kind, srcLabel: s.label, rec: e });
            if (dbHits.length >= 400) break;
        }
        if (dbHits.length >= 400) break;
    }
    resultsEl.innerHTML = "";
    if (!dbHits.length) {
        const total = sources.reduce((n, s) => n + s.entries.length, 0);
        resultsEl.style.display = 'flex';
        const msg = document.createElement('div');
        msg.style.padding = '8px'; msg.style.fontSize = '0.78rem';
        msg.style.color = '#842029'; msg.style.background = '#f8d7da';
        msg.innerText = q
            ? `No match for "${q}" in ${total.toLocaleString()} entries across ${sources.length} source(s). Clear the box to see everything — note this filter also applies to Match.`
            : "The enabled sources are empty.";
        resultsEl.appendChild(msg);
        dbUpdateStatus(q ? `No match for "${q}".` : "No entries.");
        return;
    }
    resultsEl.style.display = 'flex';
    dbHits.forEach((h, i) => {
        const e = h.rec;
        const row = document.createElement('div');
        row.style.display = 'flex'; row.style.alignItems = 'center'; row.style.gap = '6px';
        row.style.padding = '4px 6px'; row.style.cursor = 'pointer';
        row.style.borderBottom = '1px solid #f1f3f5'; row.style.fontSize = '0.78rem';
        row.dataset.idx = String(i);
        const badge = document.createElement('span');
        badge.innerText = dbBadge(h.kind, e);
        badge.style.fontSize = '0.66rem'; badge.style.padding = '1px 5px';
        badge.style.borderRadius = '4px'; badge.style.background = '#cfe2ff';
        badge.style.color = '#084298'; badge.style.flexShrink = '0';
        const name = document.createElement('span');
        name.style.flex = '1'; name.style.overflow = 'hidden';
        name.style.textOverflow = 'ellipsis'; name.style.whiteSpace = 'nowrap';
        const extra = e.formula || e.collection || e.sg || '';
        name.innerText = `${e.name}${e.id ? ' · ' + e.id : ''}${extra ? ' · ' + extra : ''}`;
        name.title = `${h.srcLabel}: ${name.innerText}`;
        row.appendChild(badge); row.appendChild(name);
        row.onclick = () => dbSelect(i);
        row.ondblclick = () => dbOverlaySelected();
        resultsEl.appendChild(row);
    });
    dbSelect(0);
    dbUpdateStatus(`${dbHits.length} match(es)${dbHits.length >= 400 ? ' (first 400)' : ''} across ${sources.length} source(s). Select and overlay.`);
}

function dbSelect(i) {
    dbSelected = i;
    const rows = document.getElementById('db-results').children;
    for (let k = 0; k < rows.length; k++) rows[k].style.background = (k === i) ? '#e7f1ff' : 'transparent';
}

async function dbOverlaySelected() {
    if (dbSelected < 0 || !dbHits[dbSelected]) { dbUpdateStatus("Select a search result first."); return; }
    const h = dbHits[dbSelected];
    try {
        const parsed = (h.kind === 'lib') ? genericRecordToParsed(h.rec) : await recordToParsed(h.rec);
        if (!parsed.angles || !parsed.angles.length) { dbUpdateStatus("That entry has no data."); return; }
        saveToHistory(); scaleRefToData(parsed);
        persistentDatasets[`__ref_${h.kind}_${h.rec.name}_${h.rec.id}`] = parsed;
        refreshCheckboxTargetsPanel(); updateChartCanvas();
        dbUpdateStatus(`Overlaid ${h.rec.name}${h.rec.id ? ' (' + h.rec.id + ')' : ''}.`);
    } catch (err) {
        dbUpdateStatus("Could not read that reference: " + err.message);
    }
}

function peakMatchScore(refPeaks, expPeaks, tol) {
    if (!expPeaks.length || !refPeaks.length) return { score: 0, avg: tol, matched: 0 };
    let matched = 0, cum = 0;
    for (const ex of expPeaks) {
        let d = Infinity;
        for (const r of refPeaks) { const dd = Math.abs(r - ex); if (dd < d) d = dd; }
        if (d <= tol) { matched++; cum += d; } else { cum += tol; }
    }
    return { score: matched / expPeaks.length * 100, avg: cum / expPeaks.length, matched };
}

function peakMatchExclusive(refPeaks, refInten, expPeaks, tol, xmin, xmax, floorFrac) {
    const base = peakMatchScore(refPeaks, expPeaks, tol);
    const haveInten = refInten && refInten.length === refPeaks.length;
    let strongest = 0;
    if (haveInten) for (const v of refInten) if (v > strongest) strongest = v;
    const floor = haveInten ? strongest * floorFrac : -Infinity;

    let considered = 0, explained = 0;
    for (let i = 0; i < refPeaks.length; i++) {
        const p = refPeaks[i];
        if (xmin != null && (p < xmin || p > xmax)) continue;
        if (haveInten && refInten[i] < floor) continue;
        considered++;
        for (const e of expPeaks) {
            if (Math.abs(p - e) <= tol) { explained++; break; }
        }
    }
    const recall = base.score / 100;
    const precision = considered ? explained / considered : 0;
    const f1 = (recall + precision) ? (2 * recall * precision) / (recall + precision) : 0;
    return {
        score: f1 * 100, recall: recall * 100, precision: precision * 100,
        matched: base.matched, avg: base.avg, considered,
        extra: considered - explained, haveInten: !!haveInten
    };
}

function dbDataRange() {
    let lo = null, hi = null;
    for (const k of Object.keys(persistentDatasets)) {
        if (k.startsWith('__fit_') || k.startsWith('__ref_')) continue;
        const a = persistentDatasets[k].angles;
        if (!a || !a.length) continue;
        for (const v of a) {
            if (lo === null || v < lo) lo = v;
            if (hi === null || v > hi) hi = v;
        }
    }
    return [lo, hi];
}

async function dbMatchByPeaks() {
    if (!peakGuessesX.length) {
        alert("Mark peaks first: turn on '🎯 Peak Selection', then right-click on the plot to mark the peaks to match.");
        return;
    }
    const sources = dbEnabledSources();
    if (!sources.length) { alert("Enable or add at least one source first."); return; }
    let tol = parseFloat(document.getElementById('db-match-tol').value);
    if (isNaN(tol)) tol = PEAKID_DEF_TOL;
    const q = document.getElementById('db-query').value.trim().toLowerCase();
    const exclusive = document.getElementById('db-exclusive').checked;
    let floorPct = parseFloat(document.getElementById('db-floor').value);
    if (isNaN(floorPct)) floorPct = 5;
    const [xlo, xhi] = exclusive ? dbDataRange() : [null, null];
    const exp = peakGuessesX.slice();
    const scored = [];
    let scanned = 0, noInten = 0;

    const idx = peakIdEnsureIndex();
    if (idx) {
        const seen = new Uint8Array(idx.entries.length);
        const candIds = [];
        const tolPad = tol + 1e-4;
        for (let k = 0; k < exp.length; k++) {
            const hits = peakIndexAt(idx, exp[k], tolPad);
            for (let j = 0; j < hits.length; j++) {
                const ei = hits[j];
                if (!seen[ei]) { seen[ei] = 1; candIds.push(ei); }
            }
        }
        if (q) {
            for (let i = 0; i < idx.entries.length; i++) {
                const item = idx.entries[i];
                if (dbHaystack(item.kind, item.rec).includes(q)) scanned++;
            }
        } else {
            scanned = idx.entries.length;
        }
        for (let j = 0; j < candIds.length; j++) {
            const item = idx.entries[candIds[j]];
            const e = item.rec;
            if (q && !dbHaystack(item.kind, e).includes(q)) continue;
            const peaks = e.peaks, inten = e.intensities;
            if (!peaks || !peaks.length) continue;
            const sc = exclusive
                ? peakMatchExclusive(peaks, inten, exp, tol, xlo, xhi, floorPct / 100)
                : peakMatchScore(peaks, exp, tol);
            if (exclusive && !sc.haveInten) noInten++;
            if (sc.matched > 0) scored.push({
                ...sc, name: e.name, id: e.id,
                source: dbBadge(item.kind, e), kind: item.kind, srcLabel: item.srcLabel,
                detail: e.formula || e.collection || e.sg || '', rec: e
            });
        }
    } else {
        for (const s of sources) {
            for (const e of s.entries) {
                if (q && !dbHaystack(s.kind, e).includes(q)) continue;
                const peaks = e.peaks, inten = e.intensities;
                if (!peaks || !peaks.length) continue;
                scanned++;
                const sc = exclusive
                    ? peakMatchExclusive(peaks, inten, exp, tol, xlo, xhi, floorPct / 100)
                    : peakMatchScore(peaks, exp, tol);
                if (exclusive && !sc.haveInten) noInten++;
                if (sc.matched > 0) scored.push({
                    ...sc, name: e.name, id: e.id,
                    source: dbBadge(s.kind, e), kind: s.kind, srcLabel: s.label,
                    detail: e.formula || e.collection || e.sg || '', rec: e
                });
            }
        }
    }
    scored.sort((a, b) => (b.score - a.score) || (a.avg - b.avg));
    if (!scanned && q) {
        const total = sources.reduce((n, s) => n + s.entries.length, 0);
        dbUpdateStatus(`Nothing to match: "${q}" excludes all ${total.toLocaleString()} entries.`);
        alert(`No reference matches the search box ("${q}"), so there was nothing to rank.\n\n` +
              `The search text filters Match as well as the result list. Clear the box to match against all ${total.toLocaleString()} entries.`);
        return;
    }
    const modeNote = exclusive
        ? ` · exclusive, floor ${floorPct}%` +
          (xlo === null ? '' : `, range ${xlo.toFixed(0)}–${xhi.toFixed(0)}`) +
          (noInten ? `, ${noInten} without intensities` : '')
        : '';
    dbUpdateStatus(`Matched ${scored.length}/${scanned} references across ${sources.length} source(s) (tol ±${tol} ${APP_CONFIG.matchUnit}${modeNote}).`);
    dbShowMatchResults(scored.slice(0, 100), exp.length, tol, exclusive);
}

function closeMatchModal() { document.getElementById('db-match-modal').style.display = 'none'; }

function dbShowMatchResults(scored, nExp, tol, exclusive) {
    const listEl = document.getElementById('db-match-list'); listEl.innerHTML = "";
    if (!scored.length) {
        alert(`None of the ${nExp} marked peak(s) fell within ±${tol} ${APP_CONFIG.matchUnit} of a reference ${APP_CONFIG.peakWord} in the scanned entries.\n\n` +
              `Try a larger tolerance, or check the search box is not filtering out the phases you expect.`);
        return;
    }
    dbMatchRecords = scored;
    document.getElementById('db-match-subtitle').innerText = exclusive
        ? `Exclusive: ranked by F1 of recall and precision — a reference with unexplained strong peaks inside your measured range scores lower even if it contains all ${nExp} of your marked peaks. Columns are score, r=recall/p=precision, +unexplained. (±${tol} ${APP_CONFIG.matchUnit}).`
        : `Ranked across every enabled source by alignment with your ${nExp} marked peak(s) (±${tol} ${APP_CONFIG.matchUnit}). Tick to overlay; ↗ opens the source page.`;
    scored.forEach((s, i) => {
        const row = document.createElement('div');
        row.style.display = 'flex'; row.style.alignItems = 'center'; row.style.gap = '6px'; row.style.padding = '2px 0';
        const cb = document.createElement('input');
        cb.type = 'checkbox'; cb.className = 'db-match-cb'; cb.value = String(i); cb.id = `dmatch-${i}`;
        const lbl = document.createElement('label');
        lbl.htmlFor = cb.id; lbl.style.flex = '1'; lbl.style.cursor = 'pointer';
        lbl.style.fontFamily = "'Consolas', monospace"; lbl.style.fontSize = '0.8rem';
        const parts = exclusive
            ? `${String(Math.round(s.score)).padStart(3, ' ')}%  r${Math.round(s.recall)}/p${Math.round(s.precision)}  +${s.extra}`
            : `${String(Math.round(s.score)).padStart(3, ' ')}%  ${s.matched}/${nExp}`;
        lbl.innerText = `${parts}  [${s.source}] ${s.name}${s.id ? ' · ' + s.id : ''}${s.detail ? '  ' + s.detail : ''}`;
        if (exclusive) {
            lbl.title = `recall ${Math.round(s.recall)}% (${s.matched}/${nExp} marked peaks found)\n` +
                        `precision ${Math.round(s.precision)}% (${s.considered - s.extra}/${s.considered} observable reference peaks marked)\n` +
                        `${s.extra} unexplained reference peak(s) in range` +
                        (s.haveInten ? '' : '\nno stored intensities: noise floor not applied');
        }
        row.appendChild(cb); row.appendChild(lbl);
        const url = (s.rec && s.rec.url) || (s.kind !== 'lib' ? rruffUrl(s.name, s.id) : (typeof codUrl === 'function' ? codUrl(s.id) : null));
        if (url) {
            const a = document.createElement('a');
            a.href = url; a.target = '_blank'; a.rel = 'noopener'; a.innerText = '↗'; a.title = 'Open source page';
            a.style.textDecoration = 'none'; a.style.fontSize = '1rem'; a.style.padding = '0 4px';
            row.appendChild(a);
        }
        listEl.appendChild(row);
    });
    document.getElementById('db-match-modal').style.display = 'flex';
}

async function dbOverlayMatches() {
    const chosen = Array.from(document.querySelectorAll('#db-match-list input.db-match-cb:checked')).map(cb => +cb.value);
    if (!chosen.length) { alert("Tick one or more matches to overlay."); return; }
    closeMatchModal(); saveToHistory(); let added = 0;
    for (const idx of chosen) {
        const s = dbMatchRecords[idx]; if (!s || !s.rec) continue;
        try {
            const parsed = (s.kind === 'lib') ? genericRecordToParsed(s.rec) : await recordToParsed(s.rec);
            if (!parsed.angles || !parsed.angles.length) continue;
            scaleRefToData(parsed);
            persistentDatasets[`__ref_match_${s.name}_${s.id}`] = parsed;
            added++;
        } catch (e) {}
    }
    if (added) {
        refreshCheckboxTargetsPanel(); updateChartCanvas();
        dbUpdateStatus(`Overlaid ${added} matched reference(s).`);
    }
}

async function dbInit() {
    try { await tryAutoLoadLibrary(); } catch (e) {}
    try { await tryAutoLoadGenericLibraries(); } catch (e) {}
    dbRefresh();
}

// ---- Peak detection (O(N) monotonic-stack prominence) & Hover Peak-ID ----
function detectReferencePeaks(x, y, maxPeaks = {{PEAK_DETECT_MAX}}, minProm = {{PEAK_DETECT_PROM}}) {
    const n = y.length;
    if (n < 5) return [];
    let ymin = Infinity, ymax = -Infinity;
    for (let i = 0; i < n; i++) { const v = y[i]; if (v < ymin) ymin = v; if (v > ymax) ymax = v; }
    const rng = ymax - ymin;
    if (rng <= 0) return [];
    const yn = new Float64Array(n);
    for (let i = 0; i < n; i++) yn[i] = (y[i] - ymin) / rng;
    const leftMin = new Float64Array(n), rightMin = new Float64Array(n);
    const sVal = new Float64Array(n), sMin = new Float64Array(n);
    let sp = 0;
    for (let i = 0; i < n; i++) {
        const v = yn[i]; let cm = v;
        while (sp > 0 && sVal[sp - 1] < v) { sp--; if (sMin[sp] < cm) cm = sMin[sp]; }
        leftMin[i] = cm; sVal[sp] = v; sMin[sp] = cm; sp++;
    }
    sp = 0;
    for (let i = n - 1; i >= 0; i--) {
        const v = yn[i]; let cm = v;
        while (sp > 0 && sVal[sp - 1] < v) { sp--; if (sMin[sp] < cm) cm = sMin[sp]; }
        rightMin[i] = cm; sVal[sp] = v; sMin[sp] = cm; sp++;
    }
    const peaks = [];
    for (let i = 1; i < n - 1; i++) {
        if (yn[i] > yn[i - 1] && yn[i] >= yn[i + 1]) {
            const prom = yn[i] - (leftMin[i] > rightMin[i] ? leftMin[i] : rightMin[i]);
            if (prom >= minProm) peaks.push({ i, prom });
        }
    }
    peaks.sort((a, b) => b.prom - a.prom);
    const kept = [];
    for (const pk of peaks) {
        if (kept.every(q => Math.abs(q.i - pk.i) >= {{PEAK_DETECT_DIST}})) kept.push(pk);
        if (kept.length >= maxPeaks) break;
    }
    return kept.map(pk => x[pk.i]).sort((a, b) => a - b);
}

function peakIndexBuild(sources, binW, skipKinds) {
    const skip = skipKinds || [];
    const entries = [];
    let lo = Infinity, hi = -Infinity, nPk = 0;
    for (const s of sources) {
        if (skip.indexOf(s.kind) >= 0) continue;
        for (const e of s.entries) {
            const p = e.peaks;
            if (!p || !p.length) continue;
            let good = 0;
            for (let k = 0; k < p.length; k++) {
                const v = p[k];
                if (!isFinite(v)) continue;
                if (v < lo) lo = v;
                if (v > hi) hi = v;
                good++;
            }
            if (!good) continue;
            entries.push({ rec: e, kind: s.kind, srcLabel: s.label, srcKey: s.key });
            nPk += good;
        }
    }
    if (!entries.length || !isFinite(lo)) return null;

    const x0 = Math.floor(lo / binW) * binW;
    const nBins = Math.max(1, Math.ceil((hi - x0) / binW) + 1);
    const binStart = new Int32Array(nBins + 1);
    for (const f of entries) {
        const p = f.rec.peaks;
        for (let k = 0; k < p.length; k++) {
            const v = p[k]; if (!isFinite(v)) continue;
            binStart[Math.floor((v - x0) / binW)]++;
        }
    }
    let run = 0;
    for (let b = 0; b <= nBins; b++) { const c = binStart[b]; binStart[b] = run; run += c; }

    const binEnt = new Int32Array(nPk);
    const binPos = new Float32Array(nPk);
    const cur = binStart.slice(0, nBins);
    for (let ei = 0; ei < entries.length; ei++) {
        const p = entries[ei].rec.peaks;
        for (let k = 0; k < p.length; k++) {
            const v = p[k]; if (!isFinite(v)) continue;
            const slot = cur[Math.floor((v - x0) / binW)]++;
            binEnt[slot] = ei;
            binPos[slot] = v;
        }
    }
    return {
        binW, x0, nBins, binStart, binEnt, binPos, entries,
        nPeaks: nPk,
        stamp: new Int32Array(entries.length), stampId: 0,
        xlo: lo, xhi: hi
    };
}

function peakIndexAt(idx, x, tol) {
    const out = [];
    if (!idx) return out;
    const b0 = Math.max(0, Math.floor((x - tol - idx.x0) / idx.binW));
    const b1 = Math.min(idx.nBins - 1, Math.floor((x + tol - idx.x0) / idx.binW));
    if (b1 < b0) return out;
    const sid = ++idx.stampId, st = idx.stamp;
    const bs = idx.binStart, be = idx.binEnt, bp = idx.binPos;
    for (let b = b0; b <= b1; b++) {
        const end = bs[b + 1];
        for (let k = bs[b]; k < end; k++) {
            if (Math.abs(bp[k] - x) > tol) continue;
            const ei = be[k];
            if (st[ei] === sid) continue;
            st[ei] = sid;
            out.push(ei);
        }
    }
    return out;
}

function peakIndexNarrow(idx, marked, tol) {
    if (!idx) return { mask: null, count: 0, total: 0 };
    const n = idx.entries.length;
    let mask = new Uint8Array(n).fill(1), count = n;
    for (const mx of marked) {
        const hits = peakIndexAt(idx, mx, tol);
        const next = new Uint8Array(n);
        let c = 0;
        for (const ei of hits) if (mask[ei]) { next[ei] = 1; c++; }
        mask = next; count = c;
        if (!c) break;
    }
    return { mask, count, total: n };
}

function peakIndexRank(idx, ids, query, tol) {
    const out = [];
    for (const ei of ids) {
        const e = idx.entries[ei].rec;
        const p = e.peaks, it = e.intensities;
        let mx = 0;
        if (it) for (let k = 0; k < it.length; k++) if (it[k] > mx) mx = it[k];
        let s = 0, nm = 0;
        for (const q of query) {
            let bd = Infinity, bi = -1;
            for (let k = 0; k < p.length; k++) {
                const d = Math.abs(p[k] - q);
                if (d < bd) { bd = d; bi = k; }
            }
            if (bd <= tol) { nm++; s += (it && mx > 0 && isFinite(it[bi])) ? it[bi] / mx : 1; }
        }
        out.push({
            ei, matched: nm, strength: nm ? s / nm : 0,
            name: e.name || '(unnamed)', id: e.id || '',
            formula: e.formula || '', source: e.source || idx.entries[ei].srcLabel || ''
        });
    }
    out.sort((a, b) => (b.matched - a.matched) || (b.strength - a.strength)
                       || (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
    const seen = new Map(), collapsed = [];
    for (const r of out) {
        const k = r.name + '\u0000' + r.formula;
        const at = seen.get(k);
        if (at === undefined) { r.count = 1; seen.set(k, collapsed.length); collapsed.push(r); }
        else collapsed[at].count++;
    }
    return collapsed;
}

function peakIdSummary(idx, base, marked, x, tol, nameCap) {
    if (!idx) return null;
    const cap = nameCap || 200;
    const total = idx.entries.length;
    const hits = peakIndexAt(idx, x, tol);
    const already = marked.some(m => Math.abs(m - x) <= tol);
    const keep = [];
    let after = 0;
    for (const ei of hits) {
        if (base.mask && !base.mask[ei]) continue;
        after++;
        if (keep.length < cap) keep.push(ei);
    }
    const before = base.mask ? base.count : total;
    const top = (after > 0 && after <= cap)
        ? peakIndexRank(idx, keep, already ? marked : marked.concat([x]), tol)
        : [];
    return {
        x, before, after, total, already,
        atAll: hits.length,
        commonFrac: total ? hits.length / total : 0,
        top, capped: after > cap, nameCap: cap
    };
}

const PEAKID_NAME_CAP = 200;
const PEAKID_TOP_SHOW = 6;
const PEAKID_MAX_POSITIONS = 24e6;

let peakIdOn = true, peakIdIndex = null, peakIdSig = "";
let peakIdBase = null, peakIdBaseSig = "";
let peakIdPinned = false, peakIdRaf = 0, peakIdPendX = null;
let peakIdPeakCache = {}, peakIdMouse = { x: 0, y: 0 }, peakIdLastSnap = null;

document.addEventListener('mousemove', e => { peakIdMouse.x = e.clientX; peakIdMouse.y = e.clientY; });

function peakIdTol() {
    const el = document.getElementById('db-match-tol');
    const t = el ? parseFloat(el.value) : NaN;
    return isNaN(t) ? PEAKID_DEF_TOL : t;
}

function peakIdSourceSig() {
    return dbEnabledSources().map(s => s.key + ':' + s.entries.length).join('|');
}

function peakIdEnsureIndex() {
    const sig = peakIdSourceSig();
    if (peakIdIndex && sig === peakIdSig) return peakIdIndex;
    const srcs = dbEnabledSources();
    let positions = 0;
    for (const s of srcs)
        for (const e of s.entries) positions += (e.peaks && e.peaks.length) || 0;
    if (positions > PEAKID_MAX_POSITIONS) {
        peakIdIndex = null; peakIdSig = sig;
        peakIdNote(`Too many reference ${APP_CONFIG.peakWord}s to index (${(positions / 1e6).toFixed(0)}M). Disable a library and try again.`, true);
        return null;
    }
    peakIdIndex = srcs.length ? peakIndexBuild(srcs, PEAKID_BIN_W) : null;
    peakIdSig = sig; peakIdBase = null; peakIdBaseSig = "";
    if (peakIdOn) peakIdReport();
    return peakIdIndex;
}

function peakIdReport() {
    if (!peakIdIndex) { peakIdNote('Nothing indexable in the enabled sources.', true); return; }
    peakIdNote(`Indexed ${peakIdIndex.nPeaks.toLocaleString()} ${APP_CONFIG.peakWord}s from ${peakIdIndex.entries.length.toLocaleString()} references. Hover a ${APP_CONFIG.peakWord}; click to pin.`);
}

function peakIdEnsureBase(tol) {
    const sig = peakGuessesX.join(',') + '@' + tol + '#' + peakIdSig;
    if (peakIdBase && sig === peakIdBaseSig) return peakIdBase;
    peakIdBase = peakIndexNarrow(peakIdIndex, peakGuessesX, tol);
    peakIdBaseSig = sig;
    return peakIdBase;
}

function peakIdSpectrumPeaks(key) {
    const d = persistentDatasets[key];
    if (!d || !d.angles || d.angles.length < 5) return [];
    const n = d.angles.length;
    const x0 = d.angles[0], xN = d.angles[n - 1], y0 = d.intensities[0], yN = d.intensities[n - 1];
    const c = peakIdPeakCache[key];
    if (c && c.n === n && c.x0 === x0 && c.xN === xN && c.y0 === y0 && c.yN === yN) return c.peaks;
    const peaks = detectReferencePeaks(d.angles, d.intensities, 80, 0.02);
    peakIdPeakCache[key] = { n, x0, xN, y0, yN, peaks };
    return peaks;
}

function peakIdSnap(x, tol) {
    let best = null, bd = Infinity;
    for (const key of Object.keys(persistentDatasets)) {
        if (key.startsWith('__fit_') || key.startsWith('__ref_')) continue;
        if (APP_CONFIG.checkboxTogglesVisibility) {
            const cb = document.getElementById('fit-check-' + key);
            if (cb && !cb.checked) continue;
        }
        for (const p of peakIdSpectrumPeaks(key)) {
            const d = Math.abs(p - x);
            if (d < bd) { bd = d; best = p; }
        }
    }
    return (best !== null && bd <= tol) ? best : null;
}

function peakIdNote(msg, warn) {
    const el = document.getElementById('peakid-note');
    if (el) { el.innerHTML = msg; el.style.color = warn ? '#b02a37' : '#6c757d'; }
}

function peakIdToggle() {
    const cb = document.getElementById('toggle-peakid');
    peakIdOn = !!(cb && cb.checked);
    if (!peakIdOn) { peakIdHide(true); peakIdNote(''); return; }
    if (!dbEnabledSources().length) { peakIdNote('Load or enable a reference library first.', true); return; }
    peakIdEnsureIndex();
    peakIdReport();
}

function peakIdHide(force) {
    if (peakIdPinned && !force) return;
    const tip = document.getElementById('peakid-tip');
    if (tip) tip.style.display = 'none';
    if (force) { peakIdPinned = false; peakIdLastSnap = null; }
}

function peakIdUnpin() { peakIdPinned = false; peakIdHide(true); }

function peakIdPin() {
    if (!peakIdOn || peakIdLastSnap === null) return;
    peakIdPinned = true;
    const tip = document.getElementById('peakid-tip');
    if (tip) tip.style.display = 'block';
    peakIdDraw(peakIdLastSnap);
}

function peakIdHover(x) {
    if (!peakIdOn || peakIdPinned) return;
    peakIdPendX = x;
    if (peakIdRaf) return;
    peakIdRaf = requestAnimationFrame(() => {
        peakIdRaf = 0;
        const xx = peakIdPendX;
        if (xx === null || xx === undefined) return;
        const tol = peakIdTol();
        const snap = peakIdSnap(xx, Math.max(tol, PEAKID_BIN_W * 4));
        if (snap === null) { peakIdLastSnap = null; peakIdHide(); return; }
        peakIdLastSnap = snap;
        peakIdDraw(snap);
    });
}

function peakIdFmt(v) { return PEAKID_UNIT === '°' ? v.toFixed(2) : v.toFixed(0); }

function peakIdDraw(snap) {
    const tip = document.getElementById('peakid-tip'); if (!tip) return;
    const idx = peakIdEnsureIndex(); if (!idx) { peakIdHide(); return; }
    const tol = peakIdTol();
    const base = peakIdEnsureBase(tol);
    const s = peakIdSummary(idx, base, peakGuessesX.slice(), snap, tol, PEAKID_NAME_CAP);
    if (!s) { peakIdHide(); return; }

    const pct = s.commonFrac * 100;
    const rarity = pct >= 20 ? 'very common' : pct >= 5 ? 'common' : pct >= 1 ? 'fairly distinctive' : 'distinctive';
    const w = APP_CONFIG.peakWord;
    let h = `<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">` +
            `<b>${APP_CONFIG.peakAxis} ${peakIdFmt(snap)} ${PEAKID_UNIT}</b>` +
            (peakIdPinned ? `<span onclick="peakIdUnpin()" style="cursor:pointer;color:#adb5bd;font-weight:bold;">&#10005;</span>` : '') +
            `</div>`;
    h += `<div style="color:#6c757d;font-size:0.76rem;margin:2px 0 6px 0;">` +
         `in ${s.atAll.toLocaleString()} of ${s.total.toLocaleString()} references (${pct < 0.1 ? '<0.1' : pct.toFixed(1)}%) &middot; ${rarity}</div>`;

    if (s.already) {
        h += `<div style="color:#0d6efd;">Already marked &mdash; adds nothing new.</div>` +
             `<div><b>${s.after.toLocaleString()}</b> candidate(s) still match your ${peakGuessesX.length} marked peak(s).</div>`;
    } else if (!peakGuessesX.length) {
        h += `<div><b>${s.after.toLocaleString()}</b> references have a ${w} here.</div>` +
             `<div style="color:#b02a37;margin-top:4px;font-size:0.78rem;">One ${w} is not an identification. Right-click to mark peaks &mdash; the candidate list collapses fast.</div>`;
    } else if (s.after === 0) {
        h += `<div style="color:#b02a37;">No reference matches all ${peakGuessesX.length} marked peak(s) <i>and</i> this one.</div>` +
             `<div style="color:#6c757d;margin-top:4px;font-size:0.78rem;">Either this ${w} belongs to a second phase, or the tolerance (&plusmn;${tol} ${PEAKID_UNIT}) is too tight.</div>`;
    } else {
        const cut = s.before > 0 ? (100 * (1 - s.after / s.before)) : 0;
        h += `<div>add this ${w} &rarr; <b>${s.before.toLocaleString()}</b> become <b style="color:#198754;">${s.after.toLocaleString()}</b>` +
             (cut >= 1 ? ` <span style="color:#6c757d;">(&minus;${cut.toFixed(0)}%)</span>` : '') + `</div>`;
    }

    if (s.top.length) {
        const shown = s.top.slice(0, PEAKID_TOP_SHOW);
        const shownEntries = shown.reduce((n, r) => n + (r.count || 1), 0);
        h += `<div style="margin-top:6px;border-top:1px solid #e9ecef;padding-top:5px;">`;
        for (const r of shown) {
            const bar = Math.round(r.strength * 100);
            h += `<div style="display:flex;justify-content:space-between;gap:8px;line-height:1.5;">` +
                 `<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:190px;">` +
                 `${escapeHtml(r.name)}${r.formula ? ` <span style="color:#6c757d;">${escapeHtml(r.formula)}</span>` : ''}` +
                 `${(r.count || 1) > 1 ? ` <span style="color:#adb5bd;">&times;${r.count}</span>` : ''}</span>` +
                 `<span style="color:#6c757d;flex-shrink:0;" title="mean relative height of the matching ${w}s">${bar}%</span></div>`;
        }
        if (s.after > shownEntries) {
            h += `<div style="color:#6c757d;font-size:0.76rem;margin-top:3px;">+${(s.after - shownEntries).toLocaleString()} more &mdash; use Match for the full ranking.</div>`;
        }
        h += `</div>`;
    } else if (s.capped) {
        h += `<div style="color:#6c757d;margin-top:5px;font-size:0.78rem;">Too many to name usefully. Mark more peaks to get below ${PEAKID_NAME_CAP}.</div>`;
    }

    tip.innerHTML = h;
    tip.style.display = 'block';
    tip.style.pointerEvents = peakIdPinned ? 'auto' : 'none';
    const wBox = tip.offsetWidth || 260, hh = tip.offsetHeight || 90;
    let lx = peakIdMouse.x + 16, ly = peakIdMouse.y + 12;
    if (lx + wBox > window.innerWidth - 8) lx = peakIdMouse.x - wBox - 14;
    if (ly + hh > window.innerHeight - 8) ly = Math.max(8, peakIdMouse.y - hh - 12);
    tip.style.left = lx + 'px';
    tip.style.top = ly + 'px';
}

function scaleRefToData(ref) {
    const dataKeys = Object.keys(persistentDatasets).filter(k => !k.startsWith("__fit_") && !k.startsWith("__ref_"));
    if (!dataKeys.length) return;
    let dataMax = -Infinity;
    dataKeys.forEach(k => { persistentDatasets[k].intensities.forEach(v => { if (v > dataMax) dataMax = v; }); });
    let refMax = -Infinity;
    ref.intensities.forEach(v => { if (v > refMax) refMax = v; });
    if (refMax > 0 && dataMax > 0 && isFinite(dataMax)) {
        ref.intensities = ref.intensities.map(v => (v / refMax) * dataMax);
    }
}

function nelderMeadOptimization(fn, x0, options) {
    options = options || {};
    const maxIter = options.maxIter || 2000;
    const tol = options.tol || 1e-8;
    const n = x0.length;
    if (n === 0) return x0.slice();
    const alpha = 1.0, gamma = 2.0, rho = 0.5, sigma = 0.5;

    let simplex = [{ x: x0.slice(), f: fn(x0) }];
    for (let i = 0; i < n; i++) {
        const point = x0.slice();
        point[i] += (point[i] !== 0) ? 0.05 * point[i] : 0.00025;
        simplex.push({ x: point, f: fn(point) });
    }
    for (let iter = 0; iter < maxIter; iter++) {
        simplex.sort((a, b) => a.f - b.f);
        if (Math.abs(simplex[n].f - simplex[0].f) < tol) break;
        const centroid = new Array(n).fill(0);
        for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) centroid[j] += simplex[i].x[j];
        for (let j = 0; j < n; j++) centroid[j] /= n;
        const worst = simplex[n];
        const xr = new Array(n);
        for (let j = 0; j < n; j++) xr[j] = centroid[j] + alpha * (centroid[j] - worst.x[j]);
        const fr = fn(xr);
        if (fr < simplex[0].f) {
            const xe = new Array(n);
            for (let j = 0; j < n; j++) xe[j] = centroid[j] + gamma * (xr[j] - centroid[j]);
            const fe = fn(xe);
            simplex[n] = (fe < fr) ? { x: xe, f: fe } : { x: xr, f: fr };
        } else if (fr < simplex[n - 1].f) {
            simplex[n] = { x: xr, f: fr };
        } else {
            const xc = new Array(n);
            for (let j = 0; j < n; j++) xc[j] = centroid[j] + rho * (worst.x[j] - centroid[j]);
            const fc = fn(xc);
            if (fc < worst.f) {
                simplex[n] = { x: xc, f: fc };
            } else {
                const best = simplex[0].x;
                for (let i = 1; i <= n; i++) {
                    const xs = new Array(n);
                    for (let j = 0; j < n; j++) xs[j] = best[j] + sigma * (simplex[i].x[j] - best[j]);
                    simplex[i] = { x: xs, f: fn(xs) };
                }
            }
        }
    }
    simplex.sort((a, b) => a.f - b.f);
    return simplex[0].x;
}

function snipBackground(y, iterations = 40) {
    const n = y.length;
    const maxIter = Math.min(iterations, Math.floor(n / 2) - 1);
    if (maxIter < 1) return new Array(n).fill(0);
    let bg = Float64Array.from(y);
    let buf = new Float64Array(n);
    for (let p = 1; p <= maxIter; p++) {
        for (let i = 0; i < p; i++) buf[i] = bg[i];
        for (let i = p; i < n - p; i++) {
            const avg = 0.5 * (bg[i - p] + bg[i + p]);
            buf[i] = avg < bg[i] ? avg : bg[i];
        }
        for (let i = n - p; i < n; i++) buf[i] = bg[i];
        const tmp = bg; bg = buf; buf = tmp;
    }
    return Array.from(bg);
}

function updateChartCanvas() {
    const datasetKeys = Object.keys(persistentDatasets);
    const dataKeysWithoutFits = datasetKeys.filter(k => !k.startsWith("__fit_"));
    document.getElementById('status-display').innerHTML = `${APP_CONFIG.statusPrefix}: <b>${dataKeysWithoutFits.length}</b>`;
    if (datasetKeys.length === 0) { renderPlaceholderCanvas(); return; }
    const tooltipEnabled = document.getElementById('toggle-tooltip').checked;
    const traces = [];
    traceIndexByKey = {};
    datasetKeys.forEach(key => {
        const data = persistentDatasets[key];
        const isFitCurve = key.startsWith("__fit_");
        if (APP_CONFIG.checkboxTogglesVisibility && !isFitCurve && !key.startsWith("__ref_")) {
            const cbEl = document.getElementById('fit-check-' + key);
            if (cbEl && !cbEl.checked) return;
        }
        let lineConfig = { width: 1.5 };
        if (key.startsWith("__fit_composite")) lineConfig = { width: 2.0, dash: 'solid' };
        else if (isFitCurve) lineConfig = { width: 1.2, dash: 'dot' };
        traceIndexByKey[key] = traces.length;
        traces.push({
            x: data.angles, y: data.intensities, type: 'scatter', mode: 'lines', name: data.label, line: lineConfig,
            hoverinfo: tooltipEnabled ? 'all' : 'none',
            hovertemplate: tooltipEnabled ? APP_CONFIG.hoverTemplate : null
        });
    });
    const verticalShapes = peakGuessesX.map(x_g => ({
        type: 'line', layer: 'below', xref: 'x', yref: 'paper', x0: x_g, y0: 0, x1: x_g, y1: 1,
        line: { color: '#d63384', width: 1.5, dash: 'dashdot' }
    }));
    const xaxisCfg = {
        title: APP_CONFIG.xAxisTitle, showgrid: true, gridcolor: '#e9ecef', ticks: 'outside',
        showspikes: true, spikemode: 'across', spikethickness: 1.0,
        spikedash: tooltipEnabled ? 'solid' : 'dash', spikecolor: tooltipEnabled ? '#495057' : '#dc3545'
    };
    if (APP_CONFIG.reverseX) xaxisCfg.autorange = 'reversed';
    const layout = {
        title: { text: APP_CONFIG.chartTitle, font: { size: 15, family: 'Arial, sans-serif', weight: 'bold' } },
        xaxis: xaxisCfg,
        yaxis: { title: APP_CONFIG.yAxisTitle, showgrid: true, gridcolor: '#e9ecef', ticks: 'outside' },
        hovermode: tooltipEnabled ? 'x unified' : 'x',
        template: 'plotly_white',
        legend: { orientation: 'h', yanchor: 'bottom', y: 1.02, xanchor: 'right', x: 1 },
        margin: { l: 60, r: 30, t: 80, b: 50 },
        shapes: verticalShapes
    };
    Plotly.react('chart-container', traces, layout, { responsive: true, displaylogo: false });

    const chartDiv = document.getElementById('chart-container');
    if (!chartDiv._listenersBound) {
        chartDiv._listenersBound = true;
        chartDiv.on('plotly_hover', function (data) {
            if (data && data.points && data.points.length > 0) {
                currentMouseHoverX = data.points[0].x;
                peakIdHover(currentMouseHoverX);
                document.getElementById('cursor-bar').innerHTML =
                    `Cursor Position: ${APP_CONFIG.peakAxis} = <b>${currentMouseHoverX.toFixed(APP_CONFIG.cursorDecimals)}${APP_CONFIG.cursorUnit}</b>`;
            }
        });
        chartDiv.on('plotly_unhover', function () {
            peakIdHide();
            currentMouseHoverX = null;
            document.getElementById('cursor-bar').innerHTML = APP_CONFIG.cursorInit;
        });
        chartDiv.on('plotly_click', function (plotlyData) {
            const peakIdBtn = plotlyData && plotlyData.event ? plotlyData.event.button : 0;
            if (peakIdOn && !normalizationModeActive && peakIdBtn === 0) peakIdPin();

            if (normalizationModeActive && plotlyData && plotlyData.points && plotlyData.points.length > 0) {
                const xClick = plotlyData.points[0].x;
                let windowSize = parseFloat(document.getElementById('norm-span-input').value);
                if (isNaN(windowSize) || windowSize <= 0) {
                    windowSize = APP_CONFIG.normDefault;
                    document.getElementById('norm-span-input').value = String(windowSize);
                }
                const dataKeys = Object.keys(persistentDatasets).filter(k => !k.startsWith("__fit_") && !k.startsWith("__ref_"));
                let willNormalize = false;
                dataKeys.forEach(key => {
                    const dataset = persistentDatasets[key];
                    let globalMax = -Infinity, localPeakMax = -Infinity;
                    for (let i = 0; i < dataset.angles.length; i++) {
                        if (dataset.intensities[i] > globalMax) globalMax = dataset.intensities[i];
                        if (dataset.angles[i] >= xClick - windowSize && dataset.angles[i] <= xClick + windowSize) {
                            if (dataset.intensities[i] > localPeakMax) localPeakMax = dataset.intensities[i];
                        }
                    }
                    if (localPeakMax > 0 && localPeakMax !== -Infinity && localPeakMax >= (0.05 * globalMax)) willNormalize = true;
                });
                if (willNormalize) saveToHistory();

                let normalizedAny = false;
                dataKeys.forEach(key => {
                    const dataset = persistentDatasets[key];
                    let globalMax = -Infinity, localPeakMax = -Infinity;
                    for (let i = 0; i < dataset.angles.length; i++) {
                        if (dataset.intensities[i] > globalMax) globalMax = dataset.intensities[i];
                        if (dataset.angles[i] >= xClick - windowSize && dataset.angles[i] <= xClick + windowSize) {
                            if (dataset.intensities[i] > localPeakMax) localPeakMax = dataset.intensities[i];
                        }
                    }
                    if (localPeakMax > 0 && localPeakMax !== -Infinity && localPeakMax >= (0.05 * globalMax)) {
                        for (let i = 0; i < dataset.intensities.length; i++) dataset.intensities[i] = dataset.intensities[i] / localPeakMax;
                        normalizedAny = true;
                    }
                });
                if (normalizedAny) { clearFittedModelsCache(); updateChartCanvas(); }
                normalizationModeActive = false;
                const btn = document.getElementById('btn-normalize-toggle');
                btn.innerText = "⚖️ Normalize to Peak"; btn.classList.remove('active');
            }
        });
    }
}

function renderPlaceholderCanvas() {
    const layout = {
        xaxis: { title: APP_CONFIG.xAxisTitle, range: APP_CONFIG.placeholderXRange, gridcolor: '#f1f3f5' },
        yaxis: { title: APP_CONFIG.placeholderYTitle || APP_CONFIG.yAxisTitle, range: APP_CONFIG.placeholderYRange, gridcolor: '#f1f3f5' },
        template: 'plotly_white',
        margin: { l: 60, r: 30, t: 40, b: 50 },
        annotations: [{ text: APP_CONFIG.placeholderText, xref: "paper", yref: "paper", x: 0.5, y: 0.5, showarrow: false, font: { size: 14, color: "#6c757d", italic: true } }]
    };
    Plotly.react('chart-container', [], layout, { responsive: true, displaylogo: false });
}

function cropToView() {
    const datasetKeys = Object.keys(persistentDatasets); if (datasetKeys.length === 0) return;
    const chartDiv = document.getElementById('chart-container');
    let range = chartDiv.layout.xaxis.range;
    if (!range && chartDiv._fullLayout && chartDiv._fullLayout.xaxis) range = chartDiv._fullLayout.xaxis.range;
    if (!range || range.length < 2) return;
    const xmin = Math.min(range[0], range[1]);
    const xmax = Math.max(range[0], range[1]);

    saveToHistory(); clearFittedModelsCache();
    datasetKeys.forEach(key => {
        if (key.startsWith("__fit_")) { delete persistentDatasets[key]; return; }
        const dataset = persistentDatasets[key];
        const newAngles = [], newIntensities = [];
        for (let i = 0; i < dataset.angles.length; i++) {
            const v = dataset.angles[i];
            if (v >= xmin && v <= xmax) { newAngles.push(v); newIntensities.push(dataset.intensities[i]); }
        }
        if (newAngles.length > 0) { dataset.angles = newAngles; dataset.intensities = newIntensities; }
    });
    refreshCheckboxTargetsPanel(); updateChartCanvas();
    Plotly.relayout('chart-container', { 'xaxis.autorange': APP_CONFIG.reverseX ? 'reversed' : true, 'yaxis.autorange': true });
}

function handleTooltipToggle() {
    const tooltipEnabled = document.getElementById('toggle-tooltip').checked;
    if (Object.keys(persistentDatasets).length > 0) {
        Plotly.relayout('chart-container', {
            hovermode: tooltipEnabled ? 'x unified' : 'x',
            'xaxis.spikedash': tooltipEnabled ? 'solid' : 'dash',
            'xaxis.spikecolor': tooltipEnabled ? '#495057' : '#dc3545'
        });
        Plotly.restyle('chart-container', {
            hoverinfo: tooltipEnabled ? 'all' : 'none',
            hovertemplate: tooltipEnabled ? APP_CONFIG.hoverTemplate : null
        });
    }
}

function exportPlottedToCSV() {
    const datasetKeys = Object.keys(persistentDatasets); if (datasetKeys.length === 0) return;
    datasetKeys.forEach(key => {
        const dataset = persistentDatasets[key]; if (dataset.angles.length === 0) return;
        let csvString = APP_CONFIG.csvHeader + "\n";
        for (let i = 0; i < dataset.angles.length; i++) {
            csvString += `${Number(dataset.angles[i]).toFixed(6)},${Number(dataset.intensities[i]).toFixed(4)}\n`;
        }
        const csvBlob = new Blob([csvString], { type: 'text/csv;charset=utf-8;' });
        const virtualUrl = URL.createObjectURL(csvBlob);
        const downloadAnchor = document.createElement("a");
        const safeLabel = (dataset.label || key).replace(/[^A-Za-z0-9._-]+/g, "_");
        const cleanBaseName = key.startsWith("__fit_") ? `fit_${safeLabel}` : `${APP_CONFIG.csvPrefix}_${safeLabel}`;
        downloadAnchor.setAttribute("href", virtualUrl);
        downloadAnchor.setAttribute("download", `${cleanBaseName}.csv`);
        downloadAnchor.style.visibility = 'hidden';
        document.body.appendChild(downloadAnchor);
        downloadAnchor.click();
        document.body.removeChild(downloadAnchor);
        URL.revokeObjectURL(virtualUrl);
    });
}

function clearFittedModelsCache() {
    peakGuessesX = [];
    Object.keys(persistentDatasets).forEach(k => { if (k.startsWith("__fit_")) delete persistentDatasets[k]; });
    document.querySelector("#results-matrix-sheet tbody").innerHTML = "";
    document.getElementById('results-dashboard').style.display = "none";
}

function clearCanvas() {
    if (Object.keys(persistentDatasets).length > 0) saveToHistory();
    persistentDatasets = {}; clearFittedModelsCache();
    fittingModeActive = false; normalizationModeActive = false;
    adjustMode = null; adjustArmed = false;
    const btnOff = document.getElementById('btn-adjust-offset');
    const btnSc = document.getElementById('btn-adjust-scale');
    if (btnOff) btnOff.classList.remove('adjust-on');
    if (btnSc) btnSc.classList.remove('adjust-on');
    if (APP_CONFIG.hasAdjust && typeof refreshAdjustTargets === 'function') refreshAdjustTargets();
    document.getElementById('btn-fit-toggle').innerText = "🎯 Peak Selection: OFF";
    document.getElementById('btn-fit-toggle').classList.remove('active');
    document.getElementById('btn-normalize-toggle').innerText = "⚖️ Normalize to Peak";
    document.getElementById('btn-normalize-toggle').classList.remove('active');
    document.getElementById('btn-run-fit').style.display = "none";
    document.getElementById('cursor-bar').innerHTML = APP_CONFIG.cursorInit;
    refreshCheckboxTargetsPanel(); updateChartCanvas();
}
