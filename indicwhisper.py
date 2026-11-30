"""Fetch the AI4Bharat IndicWhisper checkpoints (Vistaar, MIT licence) on first use.

AI4Bharat publishes them only as zip archives (github.com/AI4Bharat/vistaar). The Hindi zip is 4.3 GB
because it also holds a whisper-large variant and training leftovers (optimizer states, RNG states).
Using HTTP range requests, this module reads the zip's table of contents and downloads only the files
of the one model folder needed (~1.5 GB each). zipfile checks every file's CRC as it is extracted.

The folders are the Whisper-medium IndicWhisper models from the Vistaar paper:
    hi  hindi_models/whisper-medium-hi_alldata_multigpu
    sa  sanskrit_models/whisper-medium-sa_alldata_multigpu
Set INDICWHISPER_HI_MODEL / INDICWHISPER_SA_MODEL to use your own folder instead, or
INDICWHISPER_AUTO_DOWNLOAD=0 to turn the download off.
"""
from __future__ import annotations

import io
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

BASE_URL = "https://indicwhisper.objectstore.e2enetworks.net"
MODELS = {
    "hi": ("hindi_models.zip", "hindi_models/whisper-medium-hi_alldata_multigpu"),
    "sa": ("sanskrit_models.zip", "sanskrit_models/whisper-medium-sa_alldata_multigpu"),
}
# Files a transformers Whisper model needs; everything else in the folder is training state.
NEEDED_SUFFIXES = (".json", ".txt", ".bin", ".safetensors", ".model")
SKIPPED_NAMES = ("training_args.bin", "trainer_state.json", "rng_state", "optimizer", "scheduler",
                 "zero_to_fp32.py", "latest", "train_results", "eval_results", "all_results")
COMPLETE_MARKER = ".download_complete"


def auto_download_enabled() -> bool:
    return os.getenv("INDICWHISPER_AUTO_DOWNLOAD", "1").strip() not in {"0", "false", "no", ""}


def cache_root() -> Path:
    """/data/models on a Space with persistent storage (survives restarts), else the user cache."""
    data = Path("/data")
    if data.is_dir() and os.access(data, os.W_OK):
        return data / "models" / "indicwhisper"
    return Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "indicwhisper"


def local_dir(language: str) -> Path:
    return cache_root() / Path(MODELS[language][1]).name


def is_downloaded(language: str) -> bool:
    return (local_dir(language) / COMPLETE_MARKER).is_file()


class _HttpRangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file; every read is one HTTP range request."""

    def __init__(self, url: str, timeout: float = 120):
        self.url, self.pos, self.timeout = url, 0, timeout
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=timeout) as response:
            self.size = int(response.headers["Content-Length"])
            if response.headers.get("Accept-Ranges", "").lower() != "bytes":
                raise RuntimeError(f"{url} does not support range requests")

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            if response.status != 206:
                raise RuntimeError(f"server ignored the range request (HTTP {response.status})")
            count = 0
            view = memoryview(buffer)
            while count < end - self.pos + 1:
                read = response.readinto(view[count:])
                if not read:
                    break
                count += read
        self.pos += count
        return count


def _wanted(name: str, folder: str) -> bool:
    if not name.startswith(folder + "/") or name.endswith("/"):
        return False
    base = name.rsplit("/", 1)[-1]
    return base.endswith(NEEDED_SUFFIXES) and not any(base.startswith(skip) for skip in SKIPPED_NAMES)


def ensure_model(language: str, log=print) -> Path:
    """Return the local model folder for 'hi' or 'sa', downloading it on first use."""
    if language not in MODELS:
        raise ValueError(f"No IndicWhisper checkpoint for {language!r}")
    target = local_dir(language)
    if is_downloaded(language):
        return target
    archive_name, folder = MODELS[language]
    url = f"{BASE_URL}/{archive_name}"
    partial = target.with_name(target.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True, exist_ok=True)
    remote = io.BufferedReader(_HttpRangeFile(url), buffer_size=16 << 20)  # 16 MB per request
    with zipfile.ZipFile(remote) as archive:
        members = [info for info in archive.infolist() if _wanted(info.filename, folder)]
        if not any(m.filename.endswith("/config.json") for m in members):
            raise RuntimeError(f"{archive_name} has no {folder}/config.json; the archive layout changed.")
        total = sum(m.file_size for m in members)
        log(f"IndicWhisper {language}: downloading {len(members)} files ({total / 1e9:.2f} GB) from {url}")
        for member in members:
            destination = partial / member.filename.rsplit("/", 1)[-1]
            with archive.open(member) as source, open(destination, "wb") as sink:  # CRC checked on read
                shutil.copyfileobj(source, sink, length=8 << 20)
    (partial / COMPLETE_MARKER).write_text(f"{url}\n{folder}\n", encoding="utf-8")
    shutil.rmtree(target, ignore_errors=True)
    partial.rename(target)
    log(f"IndicWhisper {language}: saved to {target}")
    return target
