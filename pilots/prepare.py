"""Recover the 37 workbooks used in the station pilot from the study release."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

root = Path(__file__).resolve().parent
release = json.loads((root.parent / "manifests/release-assets.json").read_text())
archive = Path(sys.argv[1])
expected = release["assets"]["CPCB_AQI_Source_Release_v1.zip"]["sha256"]
if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
    raise SystemExit("Source archive checksum mismatch")
inputs = root / "data" / "pilot-inputs"
inputs.mkdir(parents=True, exist_ok=True)
with ZipFile(archive) as source:
    for name, (member, digest) in json.loads((root / "workbooks.json").read_text()).items():
        data = source.read(member)
        if Path(name).name != name or hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"Invalid workbook or name for {member}")
        target = inputs / name
        if target.exists() and target.read_bytes() != data:
            raise SystemExit(f"Existing workbook differs at {target}")
        target.write_bytes(data)
subprocess.run([sys.executable, str(root / "scripts/ingest_official_aqi.py"),
                "--download-dir", str(inputs)], check=True)
