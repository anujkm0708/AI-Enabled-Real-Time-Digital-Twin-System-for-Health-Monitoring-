"""
AeroTwin - External Loader: Engine Journal Bearings Vibration Dataset (B3)
==========================================================================
Parses all VibrationVIEW (VR9500) .rtf and .docx summary reports from:
  aerotwin_ml/data/external/vibration_dataset/Engine Journal Bearings Dataset/

Important Dataset Provenance & Scaling Notes
--------------------------------------------
- Category: Real physical measurements (Category 1).
- Source: Riaz et al. (2025), Data in Brief 58:111214 (DOI: 10.1016/j.dib.2024.111214),
  Mendeley Data (DOI: 10.17632/3fcrrdjjvk.5), License: CC BY 4.0.
- Engine: 658 cc, 3-cylinder DOHC 12-valve automotive IC engine (NOT a Rotax UAV engine).
- Operating speeds: 1000, 1500, 2000 RPM in a MIL-STD-810G climatic/vibration chamber
  with a continuous 0.5 G RMS shaker demand profile (10-500 Hz ASD breakpoint table).
- Format: Recording-level summary reports ONLY (no raw time-series sample arrays),
  so no 1-second RMS windowing is performed.
- Units: Explicit `G RMS` (gravitational acceleration RMS) across all Ch1-Ch4 measurements.
  No unit conversion or fabrication of missing channels is performed.
- Channels (confirmed from Data in Brief, PMC11714381):
    Ch1: Overall housing/control-side vibration response (~0.52 G RMS)
    Ch2: Force / drive input channel (~0.56 G RMS)
    Ch3: Direct bearing-housing accelerometer measurement (primary engine/bearing vibration)
    Ch4: Residual / background channel (~0 or ~0.0017 G RMS)
"""

import logging
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

_HERE = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR = os.path.dirname(_HERE)
DEFAULT_DATASET_DIR = os.path.join(
    _DATA_DIR, "external", "vibration_dataset", "Engine Journal Bearings Dataset"
)
DEFAULT_OUTPUT_CSV = os.path.join(_DATA_DIR, "processed", "real_vibration_rms.csv")

_RTF_SKIP_DESTS = {
    "fonttbl", "colortbl", "stylesheet", "info", "pict", "object", "fldinst",
    "header", "footer", "headerl", "headerr", "headerf", "footerl", "footerr",
    "footerf", "listtable", "listoverridetable", "rsidtbl", "mmathPr",
    "latentstyles", "datastore", "themedata", "colorschememapping", "xmlopen",
    "pgdsctbl",
}


def strip_rtf(raw: str) -> str:
    """Extract readable text from an RTF document, skipping binary/pict/header groups."""
    out: List[str] = []
    stack: List[int] = []
    skip_depth: Optional[int] = None
    i = 0
    n = len(raw)

    while i < n:
        ch = raw[i]
        if ch == "{":
            stack.append(len(stack))
            i += 1
        elif ch == "}":
            if stack:
                stack.pop()
                if skip_depth is not None and len(stack) < skip_depth:
                    skip_depth = None
            i += 1
        elif ch == "\\":
            i += 1
            if i >= n:
                break
            nxt = raw[i]
            if nxt in ("\\", "{", "}"):
                if skip_depth is None:
                    out.append(nxt)
                i += 1
            elif nxt == "*":
                if skip_depth is None:
                    skip_depth = len(stack)
                i += 1
            elif nxt == "'":
                hx = raw[i + 1 : i + 3]
                if skip_depth is None and len(hx) == 2:
                    try:
                        out.append(bytes.fromhex(hx).decode("cp1252", errors="ignore"))
                    except ValueError:
                        pass
                i += 3
            elif nxt == "~":
                if skip_depth is None:
                    out.append(" ")
                i += 1
            elif nxt in ("-", "_"):
                if skip_depth is None and nxt == "_":
                    out.append("-")
                i += 1
            elif nxt.isalpha():
                j = i
                while j < n and raw[j].isalpha():
                    j += 1
                word = raw[i:j]
                k = j
                if k < n and raw[k] in ("-", "+"):
                    k += 1
                while k < n and raw[k].isdigit():
                    k += 1
                if k < n and raw[k] == " ":
                    k += 1
                if word in _RTF_SKIP_DESTS and skip_depth is None:
                    skip_depth = len(stack)
                elif skip_depth is None:
                    if word in ("par", "line", "row"):
                        out.append("\n")
                    elif word in ("tab", "cell"):
                        out.append("\t")
                i = k
            else:
                i += 1
        elif ch in ("\r", "\n"):
            i += 1
        else:
            if skip_depth is None:
                out.append(ch)
            i += 1

    return "".join(out)


def extract_docx_text(path: str) -> str:
    """Extract paragraph text from a .docx file's word/document.xml."""
    with zipfile.ZipFile(path) as zf:
        xml_bytes = zf.read("word/document.xml")
    tree = ET.fromstring(xml_bytes)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    lines = []
    for para in tree.findall(".//w:p", ns):
        txt = "".join(t.text or "" for t in para.findall(".//w:t", ns)).strip()
        if txt:
            lines.append(txt)
    return "\n".join(lines)


def extract_report_text(path: str) -> str:
    """Read report text from either .rtf or .docx."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".docx":
        return extract_docx_text(path)
    if ext == ".rtf":
        with open(path, "r", encoding="cp1252", errors="ignore") as f:
            return strip_rtf(f.read())
    raise ValueError(f"Unsupported file extension: {path}")


def _parse_duration_s(dur_str: Optional[str]) -> Optional[int]:
    if not dur_str:
        return None
    parts = dur_str.strip().split(":")
    if len(parts) != 3:
        return None
    h, m, s = int(parts[0]), int(parts[1]), int(parts[2])
    return h * 3600 + m * 60 + s


def parse_folder_metadata(rel_path: str) -> Dict[str, Any]:
    """Extract subset, condition, rpm, humidity_pct, and temperature_c from path."""
    parts = rel_path.replace("\\", "/").split("/")
    top = parts[0]

    if top == "Healthy Bearings Dataset":
        subset = "main"
        condition = "healthy"
    elif top == "Faulty Bearings Dataset":
        subset = "main"
        condition = "faulty"
    elif top == "Additional Datasets":
        subset = "additional"
        lower_rel = rel_path.lower()
        if "healthy bearings" in lower_rel:
            condition = "healthy"
        elif "faulty bearings" in lower_rel:
            condition = "faulty"
        else:
            raise ValueError(f"Cannot determine healthy/faulty condition from {rel_path}")
    else:
        raise ValueError(f"Unknown top-level folder in {rel_path}")

    m_rpm = re.search(r"(\d+)\s*RPM", rel_path, re.IGNORECASE)
    m_hum = re.search(r"(?:Hum\s*(\d+)|(\d+)\s*%)\s*(?:Humidity)?", rel_path, re.IGNORECASE)
    # Match folder temperature such as '30  deg Celsius', '-10 deg Celsius', '55 deg Celsius', '+5 deg Celsius'
    m_temp = re.search(r"([+-]?\d+)\s*deg\s*Celsius", rel_path, re.IGNORECASE)

    rpm = int(m_rpm.group(1)) if m_rpm else None
    hum = float(m_hum.group(1) or m_hum.group(2)) if m_hum else None
    temp = float(m_temp.group(1)) if m_temp else None

    return {
        "subset": subset,
        "condition": condition,
        "rpm": rpm,
        "humidity_pct": hum,
        "temperature_c": temp,
    }


def parse_report_fields(text: str) -> Dict[str, Any]:
    """Parse VibrationVIEW measurement fields from extracted report text."""
    m_ts = re.search(r"Data:\s*.*?(\d{4}[A-Za-z]{3}\d{2}-\d{4}-\d{4})", text)
    m_stored = re.search(r"Data stored on\s+([^\r\n]+)", text)
    m_dur = re.search(r"running for\s+(\d+:\d{2}:\d{2})", text)
    m_demand = re.search(r"Demand:\s*([0-9.eE+-]+)\s*G RMS", text)
    m_control = re.search(r"Control:\s*([0-9.eE+-]+)\s*G RMS", text)
    m_cust = re.search(r"Customer:\s*([^\r\n]+)", text)

    channels: Dict[str, Optional[float]] = {}
    for ch in ("Ch1", "Ch2", "Ch3", "Ch4"):
        m_ch = re.search(
            rf"{ch}\s*([0-9.eE+-]+)\s*G RMS\s*([0-9.eE+-]+)\s*G RMS",
            text,
        )
        key = ch.lower()
        channels[f"{key}_overall_g_rms"] = float(m_ch.group(1)) if m_ch else None
        channels[f"{key}_inband_g_rms"] = float(m_ch.group(2)) if m_ch else None

    dur_str = m_dur.group(1).strip() if m_dur else None
    return {
        "vibrationview_timestamp": m_ts.group(1) if m_ts else None,
        "data_stored_on": m_stored.group(1).strip() if m_stored else None,
        "customer_line": m_cust.group(1).strip() if m_cust else None,
        "run_duration": dur_str,
        "run_duration_s": _parse_duration_s(dur_str),
        "demand_g_rms": float(m_demand.group(1)) if m_demand else None,
        "control_g_rms": float(m_control.group(1)) if m_control else None,
        **channels,
    }


def _dedup_priority(row: Dict[str, Any]) -> Tuple[int, int, int, str]:
    """
    Deterministic sort key for keeping the authoritative row in a duplicate group:
      1. Prefer 'healthy' if a Healthy file was accidentally copied into Additional Faulty.
      2. Prefer rows where folder temperature matches Customer/filename temperature.
      3. Prefer non-'- Copy' filenames.
      4. Tie-break by source_file path.
    """
    cond_rank = 0 if row["condition"] == "healthy" else 1

    temp_mismatch = 0
    cust = (row.get("customer_line") or "") + " " + os.path.basename(row["source_file"])
    m_cust_t = re.search(r"at\s*([+-]?\d+)\s*[cC]\b", cust)
    if m_cust_t and row.get("temperature_c") is not None:
        cust_t = float(m_cust_t.group(1))
        if abs(cust_t - float(row["temperature_c"])) > 0.1:
            temp_mismatch = 1

    copy_rank = 1 if "copy" in os.path.basename(row["source_file"]).lower() else 0
    return (cond_rank, temp_mismatch, copy_rank, row["source_file"])


def load_vibration_dataset(
    dataset_dir: str = DEFAULT_DATASET_DIR,
    deduplicate: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Walk dataset_dir, parse all .rtf and .docx reports, optionally deduplicate,
    and return (DataFrame, qa_report).
    """
    raw_rows: List[Dict[str, Any]] = []
    failed_files: List[Tuple[str, str]] = []

    for dirpath, _, filenames in os.walk(dataset_dir):
        for fn in sorted(filenames):
            if fn.startswith("."):
                continue
            ext = os.path.splitext(fn)[1].lower()
            if ext not in (".rtf", ".docx"):
                continue
            full_path = os.path.join(dirpath, fn)
            rel_path = os.path.relpath(full_path, dataset_dir)
            try:
                meta = parse_folder_metadata(rel_path)
                text = extract_report_text(full_path)
                fields = parse_report_fields(text)
                if fields["ch3_overall_g_rms"] is None:
                    raise ValueError("Missing Ch3 G RMS measurement")
                row = {
                    **meta,
                    **fields,
                    "units": "G RMS",
                    "ch3_is_outlier_gt3g": bool(fields["ch3_overall_g_rms"] > 3.0),
                    "source_file": rel_path,
                    "source_format": ext.lstrip("."),
                }
                raw_rows.append(row)
            except Exception as exc:
                logger.warning("Failed to parse %s: %s", rel_path, exc)
                failed_files.append((rel_path, str(exc)))

    dup_groups_info: List[Dict[str, Any]] = []
    if deduplicate:
        grouped: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
        for row in raw_rows:
            key = (
                row["vibrationview_timestamp"],
                row["data_stored_on"],
                row["ch1_overall_g_rms"],
                row["ch2_overall_g_rms"],
                row["ch3_overall_g_rms"],
            )
            grouped.setdefault(key, []).append(row)

        kept_rows: List[Dict[str, Any]] = []
        for key, group in grouped.items():
            if len(group) == 1:
                kept_rows.append(group[0])
            else:
                ordered = sorted(group, key=_dedup_priority)
                kept = ordered[0]
                dropped = ordered[1:]
                kept_rows.append(kept)
                dup_groups_info.append({
                    "timestamp": key[0],
                    "kept": kept["source_file"],
                    "kept_condition": kept["condition"],
                    "dropped": [d["source_file"] for d in dropped],
                    "dropped_conditions": [d["condition"] for d in dropped],
                })
        final_rows = kept_rows
    else:
        final_rows = raw_rows

    col_order = [
        "subset", "condition", "rpm", "humidity_pct", "temperature_c",
        "run_duration", "run_duration_s", "demand_g_rms", "control_g_rms",
        "ch1_overall_g_rms", "ch1_inband_g_rms",
        "ch2_overall_g_rms", "ch2_inband_g_rms",
        "ch3_overall_g_rms", "ch3_inband_g_rms",
        "ch4_overall_g_rms", "ch4_inband_g_rms",
        "units", "ch3_is_outlier_gt3g",
        "source_file", "source_format", "vibrationview_timestamp", "data_stored_on",
    ]
    df = pd.DataFrame(final_rows)
    if not df.empty:
        df = df[col_order].sort_values(
            ["subset", "condition", "rpm", "humidity_pct", "temperature_c", "source_file"]
        ).reset_index(drop=True)

    qa = {
        "raw_files_parsed": len(raw_rows),
        "failed_files": failed_files,
        "duplicate_groups_found": len(dup_groups_info),
        "duplicates_dropped": sum(len(g["dropped"]) for g in dup_groups_info),
        "cross_label_duplicates": sum(
            1 for g in dup_groups_info if g["kept_condition"] != g["dropped_conditions"][0]
        ),
        "unique_recordings": len(df),
        "duplicate_details": dup_groups_info,
    }
    return df, qa


def print_qa_summary(df: pd.DataFrame, qa: Dict[str, Any]) -> None:
    """Print dataset QA summary and list all Ch3 > 3 g recordings (kept in CSV)."""
    print("=" * 72)
    print("REAL VIBRATION DATASET QA SUMMARY (B3)")
    print("=" * 72)
    print(f"Raw files parsed       : {qa['raw_files_parsed']}")
    print(f"Failed files           : {len(qa['failed_files'])}")
    print(f"Duplicate groups found : {qa['duplicate_groups_found']} "
          f"(dropped {qa['duplicates_dropped']}, cross-label={qa['cross_label_duplicates']})")
    print(f"Unique recordings kept : {qa['unique_recordings']}")
    print("\nCounts by subset & condition:")
    print(df.groupby(["subset", "condition"]).size().to_string())

    print("\nCh3 Overall (G RMS) summary by condition & RPM:")
    summary = df.groupby(["condition", "rpm"])["ch3_overall_g_rms"].agg(
        count="count", min="min", median="median", mean="mean", max="max"
    )
    print(summary.to_string())

    outliers = df[df["ch3_is_outlier_gt3g"]]
    print(f"\nRecordings with Ch3 > 3.0 G RMS (kept, n={len(outliers)}):")
    for _, r in outliers.iterrows():
        print(
            f"  Ch3={r['ch3_overall_g_rms']:6.3f} G RMS | {r['subset']:10s} | "
            f"{r['condition']:7s} | {int(r['rpm']):4d} RPM | "
            f"{r['humidity_pct']:3.0f}% | {r['temperature_c']:5.1f} C | {r['source_file']}"
        )


def main() -> None:
    os.makedirs(os.path.dirname(DEFAULT_OUTPUT_CSV), exist_ok=True)
    df, qa = load_vibration_dataset()
    df.to_csv(DEFAULT_OUTPUT_CSV, index=False)
    print_qa_summary(df, qa)
    print(f"\nSaved {len(df)} unique recordings -> {DEFAULT_OUTPUT_CSV}")


if __name__ == "__main__":
    main()
