"""
Unit tests for aerotwin_ml/data/external_loaders/vibration_loader.py (B3).
Uses synthetic RTF/DOCX fixtures in tmp_path so tests do not require external files.
"""

import os
import sys
import zipfile

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ML = os.path.join(_ROOT, "aerotwin_ml")
if _ML not in sys.path:
    sys.path.insert(0, _ML)

from data.external_loaders.vibration_loader import (
    load_vibration_dataset,
    parse_folder_metadata,
    parse_report_fields,
    strip_rtf,
)


SYNTHETIC_RTF = r"""{\rtf1\ansi\ansicpg1252
{\fonttbl{\f0 Times New Roman;}}
{\colortbl;\red0\green0\blue0;}
{\pict\wmetafile8 010009000003deadbeef}
Customer: 1500 RPM, 50% humidity, 15 deg Celsius,\par
Data: C:\\Users\\ESSII\\Desktop\\Auto engine\\2022May27-0456-0005.vrd\par
Data stored on May 27, 2022 04:58:35\par
** Test started May 27, 2022 04:56:04, running for 0:02:32\par
Demand: 0.5 G RMS\tab 1.206 mm pk-pk\par
Control: 0.502 G RMS\tab 1.11 mm pk-pk\par
Ch1 \tab 0.5301 G RMS\tab 0.4938 G RMS\par
Ch2\tab 0.5432 G RMS\tab 0.5096 G RMS\par
Ch3\tab 1.341 G RMS\tab 1.261 G RMS\par
Ch4\tab 1.741e-15 G RMS\tab 1.475e-15 G RMS\par
Bad line with weird chars \u1234? ignored cleanly\par
}"""


def _write_synthetic_docx(path: str, ch3_val: float = 1.25, ts: str = "2022May28-0100-0001") -> None:
    paragraphs = [
        "Customer: 2000 RPM, 100% humidity, 45 deg Celsius,",
        rf"Data: C:\Users\ESSII\Desktop\Auto engine\{ts}.vrd",
        "Data stored on May 28, 2022 01:02:00",
        "** Test started May 28, 2022 01:00:00, running for 0:02:00",
        "Demand: 0.5 G RMS",
        "Control: 0.5400 G RMS",
        "Ch1 0.5500 G RMS0.5100 G RMS",
        "Ch20.6100 G RMS0.5800 G RMS",
        f"Ch3{ch3_val} G RMS{ch3_val - 0.05:.3f} G RMS",
        "Ch40.0017 G RMS0.0014 G RMS",
    ]
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}</w:body></w:document>"
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", xml)


def test_strip_rtf_and_parse_fields():
    txt = strip_rtf(SYNTHETIC_RTF)
    assert "deadbeef" not in txt
    fields = parse_report_fields(txt)
    assert fields["vibrationview_timestamp"] == "2022May27-0456-0005"
    assert fields["run_duration_s"] == 152
    assert fields["demand_g_rms"] == 0.5
    assert fields["control_g_rms"] == 0.502
    assert fields["ch1_overall_g_rms"] == 0.5301
    assert fields["ch3_overall_g_rms"] == 1.341
    assert fields["ch3_inband_g_rms"] == 1.261


def test_parse_folder_metadata_variants():
    m1 = parse_folder_metadata("Healthy Bearings Dataset/1500 RPM/50% Humidity/15 deg Celsius/a.rtf")
    assert m1 == {
        "subset": "main",
        "condition": "healthy",
        "rpm": 1500,
        "humidity_pct": 50.0,
        "temperature_c": 15.0,
    }
    m2 = parse_folder_metadata("Additional Datasets/55 deg Celsius/Healthy Bearings/2000 RPM/Hum 60%/b.docx")
    assert m2 == {
        "subset": "additional",
        "condition": "healthy",
        "rpm": 2000,
        "humidity_pct": 60.0,
        "temperature_c": 55.0,
    }


def test_loader_deduplicates_and_flags_outliers(tmp_path):
    # Create one healthy RTF and an identical copy in Additional Faulty (cross-label dup)
    p_h = tmp_path / "Additional Datasets/30% Humidity/Healthy Bearings/1500 RPM/15 deg Celsius/run.rtf"
    p_f_dup = tmp_path / "Additional Datasets/30% Humidity/Faulty Bearings/1500 RPM/15 deg Celsius/run.rtf"
    p_h.parent.mkdir(parents=True, exist_ok=True)
    p_f_dup.parent.mkdir(parents=True, exist_ok=True)
    p_h.write_text(SYNTHETIC_RTF, encoding="cp1252")
    p_f_dup.write_text(SYNTHETIC_RTF, encoding="cp1252")

    # Create a faulty DOCX with Ch3 > 3 g outlier
    p_docx = tmp_path / "Faulty Bearings Dataset/2000 RPM/100% Humidity/45 deg Celsius/high.docx"
    _write_synthetic_docx(str(p_docx), ch3_val=4.5)

    df, qa = load_vibration_dataset(str(tmp_path), deduplicate=True)
    assert qa["raw_files_parsed"] == 3
    assert qa["duplicate_groups_found"] == 1
    assert qa["duplicates_dropped"] == 1
    assert qa["unique_recordings"] == 2
    assert set(df["condition"]) == {"healthy", "faulty"}
    assert df[df["condition"] == "faulty"]["ch3_is_outlier_gt3g"].iloc[0] == True
    assert df[df["condition"] == "healthy"]["ch3_is_outlier_gt3g"].iloc[0] == False
