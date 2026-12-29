"""Find, verify and read the ROAD recordings."""

import hashlib
import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

from car_intrusion.core.config import LOGS_DIR, ROAD_MD5, ROAD_URL, ROAD_ZIP
from car_intrusion.modules.dataset.parser import parse_log
from car_intrusion.modules.dataset.schemas import (
    ACCELERATOR,
    INJECTED,
    MASQUERADE,
    NORMAL,
    Messages,
    Recording,
)


def download() -> None:
    """Fetch road.zip, continuing a partial file, and check the published MD5."""
    ROAD_ZIP.parent.mkdir(parents=True, exist_ok=True)
    if not ROAD_ZIP.exists() or _md5(ROAD_ZIP) != ROAD_MD5:
        command = ["curl", "-fL", "--retry", "5", "-C", "-", "-o", str(ROAD_ZIP), ROAD_URL]
        subprocess.run(command, check=True)
        if _md5(ROAD_ZIP) != ROAD_MD5:
            raise ValueError(f"{ROAD_ZIP} does not match the published checksum")


def extract() -> None:
    """Unpack the raw logs and their metadata. The decoded signals are not used."""
    with zipfile.ZipFile(ROAD_ZIP) as archive:
        for info in archive.infolist():
            match = re.fullmatch(r"road/(ambient|attacks)/([\w.]+\.(?:log|json))", info.filename)
            if not match:
                continue
            target = LOGS_DIR / match[1] / match[2]
            if target.exists() and target.stat().st_size == info.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, target.open("wb") as sink:
                shutil.copyfileobj(source, sink)


def load_recordings(logs_dir: Path = LOGS_DIR) -> list[Recording]:
    """Every recording in the metadata, normal driving first."""
    recordings = []
    for folder in ("ambient", "attacks"):
        text = (logs_dir / folder / "capture_metadata.json").read_text(encoding="utf-8")
        recordings += [to_recording(name, entry) for name, entry in json.loads(text).items()]
    return recordings


def load_messages(recording: Recording, logs_dir: Path = LOGS_DIR) -> Messages:
    folder = "ambient" if recording.group == NORMAL else "attacks"
    return parse_log(logs_dir / folder / f"{recording.name}.log")


def to_recording(name: str, entry: dict) -> Recording:
    if name.startswith("ambient"):
        return Recording(name, NORMAL, "", entry["elapsed_sec"], entry["on_dyno"])
    if name.startswith("accelerator"):
        group = ACCELERATOR
    else:
        group = MASQUERADE if name.endswith("_masquerade") else INJECTED
    injected = entry["injection_id"]
    interval = entry["injection_interval"]
    return Recording(
        name=name,
        group=group,
        attack=re.sub(r"_attack.*", "", name),
        seconds=entry["elapsed_sec"],
        on_dyno=entry["on_dyno"],
        injection_id=None if injected in (None, "XXX") else int(injected, 16),
        injection_data=entry["injection_data_str"],
        interval=None if interval is None else (interval[0], interval[1]),
    )


def _md5(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "md5").hexdigest()
