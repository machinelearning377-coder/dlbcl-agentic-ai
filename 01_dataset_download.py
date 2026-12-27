import hashlib
import os
import re
import time
import zipfile
from pathlib import Path

import requests
from google.colab import drive
from tqdm.auto import tqdm
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path("/content/drive/MyDrive/Datasets/DLBCL-Morph")
SEG_DIR = ROOT / "Reproduction_Stage1_Swin_Morphology"
ARTICLE_ID = 12964772
FILE_ID = 24697142
MONUSEG_URL = "https://huggingface.co/datasets/RationAI/MoNuSeg/resolve/main/data/train-00000-of-00001.parquet"
CHUNK_SIZE = 8 * 1024 * 1024

def create_session():
    session = requests.Session()
    session.headers.update({
        "User-Agent": "DLBCL-Morph-Colab-Research-Downloader/1.0",
        "Accept": "*/*",
        "Accept-Encoding": "identity"
    })
    retry = Retry(total=3, connect=3, read=0, backoff_factor=1,
                  status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=frozenset({"GET", "HEAD"}))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session

def md5sum(path):
    digest = hashlib.md5()
    with path.open("rb") as stream, tqdm(total=path.stat().st_size,
            unit="B", unit_scale=True, desc=f"Verifying {path.name}") as bar:
        while True:
            block = stream.read(CHUNK_SIZE)
            if not block:
                break
            digest.update(block)
            bar.update(len(block))
    return digest.hexdigest()

def valid_format(path, kind):
    if kind == "zip":
        return zipfile.is_zipfile(path)
    if kind == "parquet":
        if path.stat().st_size < 12:
            return False
        with path.open("rb") as stream:
            first = stream.read(4)
            stream.seek(-4, os.SEEK_END)
            return first == b"PAR1" and stream.read(4) == b"PAR1"
    raise ValueError(kind)

def verified(path, kind, expected_size=None, expected_md5=None):
    if not path.is_file():
        return False
    if expected_size is not None and path.stat().st_size != expected_size:
        return False
    if not valid_format(path, kind):
        return False
    if expected_md5 and md5sum(path).lower() != expected_md5.lower():
        return False
    return True

def download(session, urls, destination, kind, expected_size=None, expected_md5=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if verified(destination, kind, expected_size, expected_md5):
        print("Verified existing file:", destination)
        return destination
    partial = destination.with_name(destination.name + ".part")
    if expected_size is not None and partial.exists():
        if partial.stat().st_size > expected_size:
            partial.unlink()
        elif partial.stat().st_size == expected_size:
            if verified(partial, kind, expected_size, expected_md5):
                partial.replace(destination)
                return destination
            partial.unlink()
    error = None
    for attempt in range(3):
        for url in urls:
            offset = partial.stat().st_size if partial.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            try:
                with session.get(url, headers=headers, stream=True,
                                 allow_redirects=True, timeout=(60, 600)) as response:
                    if response.status_code == 416 and offset and expected_size is None:
                        if verified(partial, kind, None, expected_md5):
                            partial.replace(destination)
                            return destination
                        partial.unlink()
                        continue
                    response.raise_for_status()
                    if "text/html" in response.headers.get("Content-Type", "").lower():
                        raise RuntimeError("Received HTML instead of dataset bytes")
                    if response.status_code == 206:
                        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+|\*)",
                                             response.headers.get("Content-Range", ""))
                        if not match or int(match.group(1)) != offset:
                            raise RuntimeError("Unexpected Content-Range")
                        total = int(match.group(3)) if match.group(3) != "*" else expected_size
                        mode = "ab" if offset else "wb"
                    elif response.status_code == 200:
                        offset = 0
                        mode = "wb"
                        length = response.headers.get("Content-Length")
                        total = int(length) if length else expected_size
                    else:
                        raise RuntimeError(f"Unexpected HTTP status {response.status_code}")
                    if expected_size is not None and total is not None and total != expected_size:
                        raise RuntimeError("Server size differs from published metadata")
                    total = expected_size if expected_size is not None else total
                    with partial.open(mode) as stream, tqdm(total=total, initial=offset,
                            unit="B", unit_scale=True, unit_divisor=1024,
                            desc=destination.name) as bar:
                        for block in response.iter_content(CHUNK_SIZE):
                            if block:
                                stream.write(block)
                                bar.update(len(block))
                if not verified(partial, kind, total, expected_md5):
                    if total is not None and partial.stat().st_size == total:
                        partial.unlink()
                    raise RuntimeError("Download did not pass integrity verification")
                partial.replace(destination)
                print("Downloaded:", destination)
                return destination
            except (OSError, requests.RequestException, RuntimeError) as exc:
                error = exc
                print(f"Download attempt {attempt + 1}: {exc}")
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Unable to download {destination.name}; partial data retained if valid") from error

def main():
    drive.mount("/content/drive")
    ROOT.mkdir(parents=True, exist_ok=True)
    SEG_DIR.mkdir(parents=True, exist_ok=True)
    with create_session() as session:
        response = session.get(f"https://api.figshare.com/v2/articles/{ARTICLE_ID}", timeout=60)
        response.raise_for_status()
        article = response.json()
        file_info = next((f for f in article["files"] if int(f["id"]) == FILE_ID), None)
        if file_info is None:
            raise RuntimeError("The original Figshare file was not found")
        urls = list(dict.fromkeys(filter(None, [
            file_info.get("downloadUrl"),
            f"https://ndownloader.figshare.com/files/{FILE_ID}",
            f"https://springernature.figshare.com/ndownloader/files/{FILE_ID}",
            f"https://figshare.com/ndownloader/files/{FILE_ID}"
        ])))
        download(session, urls, ROOT / "DLBCL-Morph.zip", "zip",
                 int(file_info["size"]), file_info.get("computed_md5") or file_info.get("supplied_md5"))
        download(session, [MONUSEG_URL], SEG_DIR / "MoNuSeg_Training.parquet", "parquet")

if __name__ == "__main__":
    main()
