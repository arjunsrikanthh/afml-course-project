#!/usr/bin/env python3
"""Preserve and normalize official CPCB station-level daily AQI XLSX exports.

The CPCB export is a wide calendar grid (day number × month). This script
copies each matching file into an immutable, hash-named raw directory, parses
the original grid without editing it, and writes one observed site/date AQI per
row plus an import/coverage manifest. Missing spreadsheet cells stay missing.
"""
from __future__ import annotations

import argparse
import calendar
import csv
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
from typing import Any
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DOWNLOAD_DIR = Path.home() / "Downloads"
RAW_DIR = ROOT / "data" / "official" / "raw"
NORMALIZED_DIR = ROOT / "data" / "official" / "normalized"
MANIFEST_PATH = ROOT / "data" / "official" / "manifest.json"
CSV_PATH = NORMALIZED_DIR / "station_day_aqi.csv"
COVERAGE_PATH = NORMALIZED_DIR / "coverage_summary.csv"
PORTAL_URL = "https://airquality.cpcb.gov.in/ccr/#/repository/aqi"
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
      "rel": "http://schemas.openxmlformats.org/package/2006/relationships"}

FILENAME_RE = re.compile(
    r"^AQI_Data_(?P<level>Station|City)_Level_Site_(?P<site_id>\d+)_(?P<slug>.+?)_"
    r"(?P<year>20\d{2})_(?P<frequency>[A-Za-z0-9-]+)\.xlsx$",
    re.IGNORECASE,
)
MONTHS = {calendar.month_name[i].lower(): i for i in range(1, 13)}
MONTHS.update({calendar.month_abbr[i].lower(): i for i in range(1, 13)})
CITY_ALIASES = {
    "Delhi": ("Delhi",),
    "Bengaluru": ("Bengaluru", "Bangalore"),
    "Kolkata": ("Kolkata",),
    "Chennai": ("Chennai",),
    "Hyderabad": ("Hyderabad",),
    "Lucknow": ("Lucknow",),
    "Patna": ("Patna",),
}
CITY_STATES = {
    "Delhi": "Delhi", "Bengaluru": "Karnataka", "Kolkata": "West Bengal",
    "Chennai": "Tamil Nadu", "Hyderabad": "Telangana", "Lucknow": "Uttar Pradesh",
    "Patna": "Bihar",
}
AGENCIES = {
    "CPCB", "DPCC", "KSPCB", "WBPCB", "TNPCB", "TSPCB", "UPPCB", "BSPCB",
    "HSPCB", "MPCB", "RSPCB", "GSPCB", "PPCB", "JSPCB", "APPCB", "OSPCB",
    "UKPCB", "HPPCB", "IMD", "IITM", "ARI", "TERI", "IITK", "NPL",
}
CSV_FIELDS = [
    "site_id", "station_name", "station_label", "city", "state", "agency",
    "date", "aqi", "frequency", "source_year", "source_filename", "source_sha256",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_copy_to_raw(source: Path) -> tuple[Path, str, bool]:
    digest = sha256_file(source)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    target = RAW_DIR / source.name
    if target.exists() and sha256_file(target) != digest:
        target = RAW_DIR / f"{source.stem}__sha256_{digest[:12]}{source.suffix}"
    if target.exists():
        if sha256_file(target) != digest:
            raise RuntimeError(f"Refusing to overwrite a raw file with a different hash: {target}")
        return target, digest, False
    tmp = target.with_name(target.name + ".copying")
    with source.open("rb") as src, tmp.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    if sha256_file(tmp) != digest:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Copy hash mismatch: {source}")
    tmp.replace(target)
    return target, digest, True


def column_number(cell_ref: str) -> int:
    match = re.match(r"([A-Z]+)", cell_ref.upper())
    if not match:
        raise ValueError(f"Bad cell reference {cell_ref!r}")
    number = 0
    for char in match.group(1):
        number = number * 26 + ord(char) - ord("A") + 1
    return number


def workbook_grid(path: Path) -> tuple[str, list[list[Any]], dict[str, Any]]:
    """Read one worksheet as a sparse-safe 2D grid using only XLSX's XML."""
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        workbook = ET.fromstring(zf.read("xl/workbook.xml"))
        sheets = workbook.find("m:sheets", NS)
        if sheets is None or len(sheets) != 1:
            raise ValueError(f"Expected exactly one worksheet, found {0 if sheets is None else len(sheets)}")
        sheet_info = sheets[0]
        sheet_name = sheet_info.attrib.get("name", "Sheet1")
        rel_id = sheet_info.attrib.get(f"{{{NS['r']}}}id")
        relationships = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        target = next((r.attrib["Target"] for r in relationships.findall("rel:Relationship", NS)
                       if r.attrib.get("Id") == rel_id), None)
        if not target:
            raise ValueError(f"No worksheet relationship for {rel_id!r}")
        target_path = PurePosixPath(target)
        sheet_path = (target_path.as_posix().lstrip("/") if target_path.is_absolute()
                      else (PurePosixPath("xl") / target_path).as_posix())
        # Resolve ../ segments while keeping the member rooted within the xlsx.
        parts: list[str] = []
        for part in PurePosixPath(sheet_path).parts:
            if part == "..":
                if parts:
                    parts.pop()
            elif part != ".":
                parts.append(part)
        sheet_path = "/".join(parts)
        if sheet_path not in names:
            raise ValueError(f"Worksheet member not found: {sheet_path}")
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            strings = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            shared = ["".join(t.text or "" for t in si.findall(".//m:t", NS))
                      for si in strings.findall("m:si", NS)]
        props: dict[str, Any] = {"sheet_name": sheet_name, "worksheet_member": sheet_path,
                                 "workbook_sheets": [s.attrib.get("name") for s in sheets]}
        if "docProps/core.xml" in names:
            core = ET.fromstring(zf.read("docProps/core.xml"))
            props["workbook_created"] = next((e.text for e in core if e.tag.endswith("}created")), None)
            props["workbook_modified"] = next((e.text for e in core if e.tag.endswith("}modified")), None)
        root = ET.fromstring(zf.read(sheet_path))
        row_nodes = root.findall(".//m:sheetData/m:row", NS)
        rows: list[list[Any]] = []
        for row_node in row_nodes:
            row_no = int(row_node.attrib["r"])
            sparse: dict[int, Any] = {}
            for cell in row_node.findall("m:c", NS):
                ref = cell.attrib.get("r", "")
                idx = column_number(ref)
                cell_type = cell.attrib.get("t")
                if cell_type == "inlineStr":
                    value: Any = "".join(t.text or "" for t in cell.findall(".//m:t", NS))
                else:
                    v = cell.find("m:v", NS)
                    if v is None or v.text is None:
                        value = None
                    elif cell_type == "s":
                        value = shared[int(v.text)]
                    elif cell_type == "b":
                        value = v.text == "1"
                    else:
                        value = v.text
                sparse[idx] = value
            while len(rows) < row_no:
                rows.append([])
            rows[row_no - 1] = [sparse.get(i) for i in range(1, max(sparse, default=0) + 1)]
        return sheet_name, rows, props


def filename_metadata(path: Path) -> dict[str, Any]:
    match = FILENAME_RE.match(path.name)
    if not match:
        raise ValueError(f"Filename does not match CPCB annual export pattern: {path.name}")
    meta = match.groupdict()
    meta["site_id"] = meta["site_id"]
    meta["year"] = int(meta["year"])
    meta["frequency"] = meta["frequency"].strip().lower()
    meta["level"] = meta["level"].lower()
    tokens = meta["slug"].split("_")
    agency = tokens[-1].upper() if tokens and tokens[-1].upper() in AGENCIES else ""
    if agency:
        tokens = tokens[:-1]
    city = None
    city_start = None
    # Prefer the rightmost recognized city suffix; station labels can themselves
    # contain city-like words, so matching from right to left is safer.
    for canon, aliases in CITY_ALIASES.items():
        for alias in aliases:
            alias_tokens = alias.split("_")
            for start in range(len(tokens) - len(alias_tokens), -1, -1):
                if [t.casefold() for t in tokens[start:start + len(alias_tokens)]] == [t.casefold() for t in alias_tokens]:
                    if city_start is None or start > city_start:
                        city, city_start = canon, start
                    break
    station_tokens = tokens if city_start is None else tokens[:city_start]
    meta.update({
        "station_label": meta["slug"].replace("_", " "),
        "station_name": " ".join(station_tokens).strip() or meta["slug"].replace("_", " "),
        "city": city,
        "state": CITY_STATES.get(city, ""),
        "agency": agency,
        "agency_parse_note": "recognized final filename token" if agency else "not parsed from filename",
    })
    return meta


def parse_daily_export(path: Path, digest: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    meta = filename_metadata(path)
    if meta["level"] != "station" or meta["frequency"] != "daily":
        raise ValueError(f"Only station-level annual daily exports are supported: {path.name}")
    sheet_name, grid, xlsx_meta = workbook_grid(path)
    if not grid or not grid[0]:
        raise ValueError("Worksheet is empty")
    header = [str(v).strip().casefold() if v is not None else "" for v in grid[0]]
    if header[0] not in {"date", "day"}:
        raise ValueError(f"Expected first column header 'Date' or 'Day', got {header[0]!r}")
    month_cols: dict[int, int] = {}
    for col_idx, value in enumerate(header[1:], start=1):
        month = MONTHS.get(value)
        if month:
            if month in month_cols:
                raise ValueError(f"Duplicate month header {value!r}")
            month_cols[month] = col_idx
    if set(month_cols) != set(range(1, 13)):
        found = [calendar.month_name[m] for m in sorted(month_cols)]
        raise ValueError(f"Expected Jan–Dec columns; found {found}")

    year = meta["year"]
    expected_dates = {date(year, month, day) for month in range(1, 13)
                      for day in range(1, calendar.monthrange(year, month)[1] + 1)}
    data: list[dict[str, Any]] = []
    invalid_cells: list[dict[str, Any]] = []
    summary_rows_ignored: list[dict[str, Any]] = []
    reported_availability: dict[str, str] = {}
    explicit_missing_markers: dict[str, int] = {}
    duplicate_dates: list[str] = []
    seen_dates: set[date] = set()
    for row_idx, row in enumerate(grid[1:], start=2):
        if not row or row[0] is None or str(row[0]).strip() == "":
            continue
        day_text = str(row[0]).strip()
        if day_text.casefold() == "% of availability":
            for month, col_idx in month_cols.items():
                value = row[col_idx] if col_idx < len(row) else None
                if value is not None and str(value).strip():
                    reported_availability[calendar.month_name[month]] = str(value).strip()
            summary_rows_ignored.append({"row": row_idx, "label": day_text,
                                         "purpose": "monthly observation availability metadata"})
            continue
        try:
            day_no = int(Decimal(day_text))
        except (InvalidOperation, ValueError):
            summary_rows_ignored.append({"row": row_idx, "label": day_text,
                                         "purpose": "non-observation summary row; excluded from AQI records"})
            continue
        for month, col_idx in month_cols.items():
            value = row[col_idx] if col_idx < len(row) else None
            if value is None or str(value).strip() == "":
                continue
            if str(value).strip().casefold() in {"na", "n/a", "null", "-", "—"}:
                marker = str(value).strip()
                explicit_missing_markers[marker] = explicit_missing_markers.get(marker, 0) + 1
                continue
            try:
                day = date(year, month, day_no)
            except ValueError:
                invalid_cells.append({"row": row_idx, "column": calendar.month_name[month],
                                      "value": value, "reason": "value appears on an invalid calendar date"})
                continue
            try:
                aqi_num = Decimal(str(value).strip())
            except InvalidOperation:
                invalid_cells.append({"row": row_idx, "column": calendar.month_name[month],
                                      "value": value, "reason": "AQI value is non-numeric"})
                continue
            if day in seen_dates:
                duplicate_dates.append(day.isoformat())
            seen_dates.add(day)
            data.append({
                "site_id": meta["site_id"],
                "station_name": meta["station_name"],
                "station_label": meta["station_label"],
                "city": meta["city"] or "",
                "state": meta["state"],
                "agency": meta["agency"],
                "date": day.isoformat(),
                "aqi": format(aqi_num, "f"),
                "frequency": "daily",
                "source_year": year,
                "source_filename": path.name,
                "source_sha256": digest,
            })
    data.sort(key=lambda r: r["date"])
    observed_dates = {date.fromisoformat(r["date"]) for r in data}
    values = [Decimal(r["aqi"]) for r in data]
    monthly_coverage: dict[str, dict[str, Any]] = {}
    for month in range(1, 13):
        month_name = calendar.month_name[month]
        expected_month = calendar.monthrange(year, month)[1]
        observed_month = sum(1 for d in observed_dates if d.month == month)
        monthly_coverage[month_name] = {
            "expected_days": expected_month,
            "observed_days": observed_month,
            "observed_percent": round(observed_month * 100 / expected_month, 2),
            "portal_reported_availability_percent": reported_availability.get(month_name),
        }
    summary = {
        **meta,
        "source_filename": path.name,
        "source_bytes": path.stat().st_size,
        "sheet_name": sheet_name,
        **xlsx_meta,
        "source_sha256": digest,
        "expected_calendar_days": len(expected_dates),
        "observed_days": len(observed_dates),
        "missing_days": len(expected_dates - observed_dates),
        "coverage_fraction": round(len(observed_dates) / len(expected_dates), 6),
        "date_start": min(observed_dates).isoformat() if observed_dates else None,
        "date_end": max(observed_dates).isoformat() if observed_dates else None,
        "aqi_min": format(min(values), "f") if values else None,
        "aqi_max": format(max(values), "f") if values else None,
        "outside_standard_0_500_count": sum(v < 0 or v > 500 for v in values),
        "invalid_cell_count": len(invalid_cells),
        "invalid_cells": invalid_cells,
        "explicit_missing_markers": explicit_missing_markers,
        "summary_rows_ignored": summary_rows_ignored,
        "monthly_coverage": monthly_coverage,
        "portal_reported_availability_percent": reported_availability,
        "duplicate_date_count_within_file": len(duplicate_dates),
        "duplicate_dates_within_file": sorted(set(duplicate_dates)),
        "rows_written": len(data),
        "target_label": "CPCB station-level daily AQI; portal selection recorded as 4 PM",
        "timestamp_interpretation": "Date-only daily value; issue/observation latency not independently verified",
    }
    return data, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-dir", type=Path, default=DEFAULT_DOWNLOAD_DIR,
                        help="Directory to scan for AQI_Data*.xlsx files")
    parser.add_argument("--portal-url", default=PORTAL_URL,
                        help="CPCB AQI repository route used to obtain the source files")
    args = parser.parse_args()
    source_files = sorted(p for p in args.download_dir.glob("AQI_Data*.xlsx") if p.is_file())
    if not source_files:
        print(f"No AQI_Data*.xlsx files found in {args.download_dir}", file=sys.stderr)
        return 2

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    NORMALIZED_DIR.mkdir(parents=True, exist_ok=True)
    imported: list[dict[str, Any]] = []
    file_errors: list[dict[str, str]] = []
    for source in source_files:
        raw_path, digest, copied = safe_copy_to_raw(source)
        base_record = {
            "source_download_path": str(source),
            "source_filename": source.name,
            "raw_path": str(raw_path.relative_to(ROOT)),
            "sha256": digest,
            "bytes": raw_path.stat().st_size,
            "copy_created_this_run": copied,
            "source_mtime": datetime.fromtimestamp(source.stat().st_mtime).astimezone().isoformat(),
        }
        try:
            data, coverage = parse_daily_export(raw_path, digest)
            imported.append({**base_record, "rows": data, "coverage": coverage})
        except Exception as error:
            file_errors.append({**{k: str(v) for k, v in base_record.items()},
                                "error": f"{type(error).__name__}: {error}"})

    if not imported:
        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST_PATH.write_text(json.dumps({
            "generated_at": datetime.now().astimezone().isoformat(),
            "portal_url": args.portal_url,
            "status": "no_parseable_files",
            "file_errors": file_errors,
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"status": "no_parseable_files", "file_errors": file_errors}, indent=2))
        return 4

    by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    conflicts: list[dict[str, Any]] = []
    identical_duplicates: list[dict[str, Any]] = []
    for item in imported:
        for row in item["rows"]:
            key = (row["site_id"], row["date"], row["frequency"])
            prev = by_key.get(key)
            if prev is None:
                by_key[key] = row
            elif Decimal(prev["aqi"]) == Decimal(row["aqi"]):
                identical_duplicates.append({"site_id": row["site_id"], "date": row["date"],
                                             "aqi": row["aqi"], "sources": [prev["source_filename"], row["source_filename"]]})
            else:
                conflicts.append({"site_id": row["site_id"], "date": row["date"],
                                  "existing_aqi": prev["aqi"], "existing_source": prev["source_filename"],
                                  "new_aqi": row["aqi"], "new_source": row["source_filename"]})
    if conflicts:
        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST_PATH.write_text(json.dumps({
            "generated_at": datetime.now().astimezone().isoformat(),
            "portal_url": args.portal_url,
            "source_access_method": "assistant navigated the official CPCB interface; user completed the CAPTCHA; source files were downloaded through CPCB export controls; no bypass",
            "status": "blocked_by_conflicting_site_date_values",
            "conflicts": conflicts,
            "identical_duplicates": identical_duplicates,
            "files": [{k: v for k, v in item.items() if k != "rows"} for item in imported],
            "file_errors": file_errors,
            "source_policy_and_latency": {"license_terms": "not checked", "issue_latency": "not independently verified"},
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"status": "conflicts", "count": len(conflicts), "manifest": str(MANIFEST_PATH)}, indent=2))
        return 3

    rows = sorted(by_key.values(), key=lambda r: (r["site_id"], r["date"], r["frequency"]))
    with CSV_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    coverage_fields = ["source_filename", "site_id", "station_name", "city", "state", "agency",
                       "source_year", "frequency", "expected_calendar_days", "observed_days", "missing_days",
                       "coverage_fraction", "date_start", "date_end", "aqi_min", "aqi_max",
                       "outside_standard_0_500_count", "invalid_cell_count", "duplicate_date_count_within_file",
                       "explicit_missing_markers", "rows_written", "monthly_coverage_json",
                       "portal_reported_availability_json", "source_sha256"]
    with COVERAGE_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=coverage_fields, lineterminator="\n")
        writer.writeheader()
        for item in imported:
            cov = item["coverage"]
            output_row = {k: cov.get(k, "") for k in coverage_fields}
            # Per-file coverage metadata uses `year`; the sidecar schema calls
            # this field `source_year` to match the normalized CSV.
            output_row["source_year"] = cov.get("source_year", cov.get("year", ""))
            output_row["monthly_coverage_json"] = json.dumps(cov["monthly_coverage"], ensure_ascii=False, separators=(",", ":"))
            output_row["portal_reported_availability_json"] = json.dumps(cov["portal_reported_availability_percent"], ensure_ascii=False, separators=(",", ":"))
            writer.writerow(output_row)

    manifest_files = []
    for item in imported:
        manifest_files.append({
            "source_download_path": item["source_download_path"],
            "source_filename": item["source_filename"],
            "raw_path": item["raw_path"],
            "sha256": item["sha256"],
            "bytes": item["bytes"],
            "copy_created_this_run": item["copy_created_this_run"],
            "source_mtime": item["source_mtime"],
            "coverage": item["coverage"],
        })
    manifest = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "status": "partial" if file_errors else "complete",
        "portal_url": args.portal_url,
        "source_access_method": "assistant navigated the official CPCB interface; user completed the CAPTCHA; source files were downloaded through CPCB export controls; no bypass",
        "source_record_type": "station-level daily AQI XLSX; portal's 4 PM option was selected",
        "source_limitations": {
            "license_terms": "not checked",
            "issue_latency": "not independently verified",
            "date_semantics": "source provides date-only daily observations; exact daily observation window is not independently verified",
            "monthly_availability_row": "when present, retained as reported metadata; not equated with daily AQI coverage",
            "missing_values": "blank source cells are omitted from normalized rows and counted in per-file coverage; no imputation",
            "explicit_missing_markers": "NA/N/A/null/dash cells are treated as missing, excluded from observations, and counted by marker in each file manifest",
            "metadata_parse": "station/city/agency labels are parsed from CPCB's filename; site identity should be cross-checked against the CPCB station directory",
        },
        "normalized_csv": str(CSV_PATH.relative_to(ROOT)),
        "coverage_csv": str(COVERAGE_PATH.relative_to(ROOT)),
        "unique_observed_site_date_rows": len(rows),
        "identical_duplicates_collapsed": len(identical_duplicates),
        "files": manifest_files,
        "file_errors": file_errors,
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "partial" if file_errors else "ok", "files": len(imported), "rows": len(rows),
                      "normalized_csv": str(CSV_PATH), "coverage_csv": str(COVERAGE_PATH),
                      "manifest": str(MANIFEST_PATH),
                      "file_errors": file_errors,
                      "coverage": [{k: item["coverage"].get(k) for k in ("source_filename", "observed_days", "expected_calendar_days", "missing_days", "coverage_fraction", "aqi_min", "aqi_max")} for item in imported]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
