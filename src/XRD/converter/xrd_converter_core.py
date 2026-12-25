"""Shared zero-dependency XRD CSV / XRDML conversion and metadata extraction core."""

import csv
import os
import xml.etree.ElementTree as ET


def _xrdml_ns(root):
    """Extract XML namespace dict dynamically from any XRDML schema version."""
    if root.tag.startswith('{'):
        return {'x': root.tag[1:root.tag.index('}')]}
    return {}


def _xrdml_find(el, path, ns):
    if ns:
        return el.find(path, ns)
    return el.find(path.replace('x:', ''))


def list_xrd_files(folder):
    """Return sorted .csv / .xrdml files in folder (excluding already-cleaned outputs)."""
    return sorted(
        entry.path for entry in os.scandir(folder)
        if entry.is_file()
        and os.path.splitext(entry.name)[1].lower() in ('.csv', '.xrdml')
        and not entry.name.startswith('clean_')
    )


def _write_clean_csv(output_file, angles, intensities):
    with open(output_file, 'w', newline='', encoding='utf-8') as out_fh:
        writer = csv.writer(out_fh)
        writer.writerow(['Angle', 'Intensity'])
        for a, y in zip(angles, intensities):
            writer.writerow([a, y])


def process_xrd_data(input_file, output_file):
    """Detect file type (.csv or .xrdml), isolate Angle & Intensity, and write clean CSV."""
    ext = os.path.splitext(input_file)[1].lower()

    if ext == '.csv':
        try:
            with open(input_file, 'r', encoding='utf-8', errors='ignore', newline='') as fh:
                found = False
                for line in fh:
                    if '[Scan points]' in line:
                        found = True
                        break
                if not found:
                    return False, "Error: '[Scan points]' data tag not found in CSV."

                reader = csv.reader(fh)
                header = None
                for row in reader:
                    if any(cell.strip() for cell in row):
                        header = [c.strip() for c in row]
                        break
                if not header or 'Angle' not in header or 'Intensity' not in header:
                    return False, "Missing required 'Angle' or 'Intensity' columns."

                ai = header.index('Angle')
                ii = header.index('Intensity')
                angles, intensities = [], []
                for row in reader:
                    if len(row) <= max(ai, ii):
                        continue
                    a_s, i_s = row[ai].strip(), row[ii].strip()
                    if not a_s or not i_s:
                        continue
                    angles.append(a_s)
                    intensities.append(i_s)
            _write_clean_csv(output_file, angles, intensities)
            return True, "Success"
        except Exception as e:
            return False, f"Parsing error in CSV: {e}"

    if ext == '.xrdml':
        try:
            tree = ET.parse(input_file)
            root = tree.getroot()
            ns = _xrdml_ns(root)

            counts_el = _xrdml_find(root, './/x:counts', ns)
            if counts_el is None or not counts_el.text:
                return False, "No intensity data found in XRDML structure."
            counts = [float(c) for c in counts_el.text.split()]

            pos_el = _xrdml_find(root, './/x:positions[@axis="2Theta"]', ns)
            if pos_el is None:
                return False, "No 2Theta positions element located."

            list_pos = _xrdml_find(pos_el, 'x:listPosition', ns)
            if list_pos is not None and list_pos.text:
                angles = [float(a) for a in list_pos.text.split()]
            else:
                start_el = _xrdml_find(pos_el, 'x:startPosition', ns)
                end_el = _xrdml_find(pos_el, 'x:endPosition', ns)
                if start_el is not None and end_el is not None:
                    start_val = float(start_el.text)
                    end_val = float(end_el.text)
                    num_points = len(counts)
                    if num_points > 1:
                        step = (end_val - start_val) / (num_points - 1)
                        angles = [start_val + i * step for i in range(num_points)]
                    else:
                        angles = [start_val]
                else:
                    return False, "Could not compute scanning coordinates."

            if len(angles) != len(counts):
                return False, f"Data alignment array size mismatch: {len(angles)} positions vs {len(counts)} counts."

            _write_clean_csv(output_file, angles, counts)
            return True, "Success"
        except Exception as e:
            return False, f"Parsing error in XRDML engine: {e}"

    return False, f"Unsupported file type extension: '{ext}'"


def extract_experimental_parameters(input_file):
    """Extract experimental metadata parameters from an instrument CSV or XRDML file."""
    ext = os.path.splitext(input_file)[1].lower()
    parameters = {}

    if ext == '.csv':
        target_keys = {
            "Sample identification": "Sample ID",
            "Anode material": "Anode Material",
            "K-Alpha1 wavelength": "K-Alpha1 Wavelength (Å)",
            "Generator voltage": "Generator Voltage (kV)",
            "Tube current": "Tube Current (mA)",
            "Scan range": "Scan Range (2θ)",
            "File date and time": "Scan Date/Time",
        }
        try:
            with open(input_file, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    if '[Scan points]' in line:
                        break
                    if ',' in line:
                        parts = [p.strip() for p in line.split(',')]
                        if parts[0] in target_keys:
                            parameters[target_keys[parts[0]]] = (
                                " to ".join(parts[1:]) if parts[0] == "Scan range"
                                else ", ".join(parts[1:])
                            )
        except Exception:
            pass

    elif ext == '.xrdml':
        try:
            tree = ET.parse(input_file)
            root = tree.getroot()
            ns = _xrdml_ns(root)

            s_id = _xrdml_find(root, './/x:sample/x:id', ns)
            if s_id is not None and s_id.text:
                parameters['Sample ID'] = s_id.text
            anode = _xrdml_find(root, './/x:anodeMaterial', ns)
            if anode is not None and anode.text:
                parameters['Anode Material'] = anode.text
            wl = _xrdml_find(root, './/x:kAlpha1', ns)
            if wl is not None and wl.text:
                parameters['K-Alpha1 Wavelength (Å)'] = wl.text
            kv = _xrdml_find(root, './/x:tension', ns)
            if kv is not None and kv.text:
                parameters['Generator Voltage (kV)'] = f"{kv.text} {kv.attrib.get('unit', 'kV')}"
            ma = _xrdml_find(root, './/x:current', ns)
            if ma is not None and ma.text:
                parameters['Tube Current (mA)'] = f"{ma.text} {ma.attrib.get('unit', 'mA')}"
            dt = _xrdml_find(root, './/x:startTimeStamp', ns)
            if dt is not None and dt.text:
                parameters['Scan Date/Time'] = dt.text
            start_p = _xrdml_find(root, './/x:positions[@axis="2Theta"]/x:startPosition', ns)
            end_p = _xrdml_find(root, './/x:positions[@axis="2Theta"]/x:endPosition', ns)
            if start_p is not None and end_p is not None:
                parameters['Scan Range (2θ)'] = f"{start_p.text} to {end_p.text}"
        except Exception:
            pass

    return parameters
