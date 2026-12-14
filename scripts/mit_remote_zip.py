#!/usr/bin/env python3
"""Inspect and fetch individual members of the remote MIT videos.zip.

The public release is a 13 GB zip with 90 mp4 files.  Downloading the whole
archive is unnecessary: the central directory is small, and every member can
be fetched with an HTTP range request.  This keeps peak disk usage to one
video at a time.

Examples:
    python3 scripts/mit_remote_zip.py list
    python3 scripts/mit_remote_zip.py fetch cloth0007_wind1.mp4 --out data/mit/raw
"""
from __future__ import annotations

import argparse
import json
import struct
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

URL = "https://people.csail.mit.edu/klbouman/pw/data/materialproperties/videos.zip"
SIZE = 13080760083
EOCD = b"PK\x05\x06"
ZIP64_LOCATOR = b"PK\x06\x07"
ZIP64_EOCD = b"PK\x06\x06"
CDH = b"PK\x01\x02"


def http_range(url: str, start: int, end: int, retries: int = 5) -> bytes:
    end = min(end, SIZE - 1)
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={
                "Range": f"bytes={start}-{end}",
                "User-Agent": "ctsfg-repro/1.0",
            })
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            if len(data) == end - start + 1:
                return data
            last = RuntimeError(f"short range read {len(data)} != {end - start + 1}")
        except Exception as exc:  # network errors are retried
            last = exc
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"range request failed: {last}")


def load_entries(refresh: bool = False, cache: str = "data/mit/zip_entries.json") -> List[Dict]:
    cache_path = Path(cache)
    if cache_path.exists() and not refresh:
        return json.loads(cache_path.read_text())

    tail = http_range(URL, SIZE - 70000, SIZE - 1)
    pos = tail.rfind(EOCD)
    if pos < 0:
        raise RuntimeError("EOCD not found")
    _, _, _, n_total, cd_size, cd_off, _ = struct.unpack_from("<4H2LH", tail, pos + 4)
    if n_total == 0xFFFF or cd_size == 0xFFFFFFFF or cd_off == 0xFFFFFFFF:
        loc = tail.rfind(ZIP64_LOCATOR)
        if loc < 0:
            raise RuntimeError("ZIP64 locator not found")
        _, eocd64_off, _ = struct.unpack_from("<LQL", tail, loc + 4)
        z = http_range(URL, eocd64_off, eocd64_off + 99)
        if z[:4] != ZIP64_EOCD:
            raise RuntimeError("bad ZIP64 EOCD")
        _, _, _, _, _, _, _, n_total, cd_size, cd_off = struct.unpack_from("<4sQ2H2L4Q", z, 0)

    cd = http_range(URL, cd_off, cd_off + cd_size - 1)
    entries: List[Dict] = []
    p = 0
    while p + 46 <= len(cd) and cd[p:p + 4] == CDH:
        (_, _, _, flags, method, _, _, crc, csize, usize,
         name_len, extra_len, comment_len, _, _, _, local_off) = struct.unpack_from(
            "<4s6H3L5H2L", cd, p)
        name = cd[p + 46:p + 46 + name_len].decode("utf-8", "replace")
        extra = cd[p + 46 + name_len:p + 46 + name_len + extra_len]
        q = 0
        while q + 4 <= len(extra):
            eid, esz = struct.unpack_from("<HH", extra, q)
            if eid == 1:
                vals = extra[q + 4:q + 4 + esz]
                k = 0
                if usize == 0xFFFFFFFF:
                    usize = struct.unpack_from("<Q", vals, k)[0]
                    k += 8
                if csize == 0xFFFFFFFF:
                    csize = struct.unpack_from("<Q", vals, k)[0]
                    k += 8
                if local_off == 0xFFFFFFFF:
                    local_off = struct.unpack_from("<Q", vals, k)[0]
                    k += 8
            q += 4 + esz
        entries.append({
            "name": name, "crc": crc, "csize": csize, "usize": usize,
            "method": method, "flags": flags, "local_off": local_off,
        })
        p += 46 + name_len + extra_len + comment_len

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(entries, indent=1))
    return entries


def data_offset(entry: Dict) -> int:
    head = http_range(URL, entry["local_off"], entry["local_off"] + 29)
    if head[:4] != b"PK\x03\x04":
        raise RuntimeError(f"bad local header for {entry['name']}")
    name_len, extra_len = struct.unpack_from("<2H", head, 26)
    return entry["local_off"] + 30 + name_len + extra_len


def _file_crc(path: Path) -> int:
    crc = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            crc = zlib.crc32(chunk, crc)
    return crc & 0xFFFFFFFF


def fetch(entry: Dict, out_dir: Path, retries: int = 6) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / entry["name"]
    if path.exists() and path.stat().st_size == entry["usize"]:
        if _file_crc(path) == entry["crc"]:
            print(f"[skip] {path.name} already complete")
            return path
        path.unlink()

    start = data_offset(entry)
    last = None
    for attempt in range(retries):
        try:
            if entry["method"] == 0:
                _fetch_stored(entry, start, path)
            elif entry["method"] == 8:
                _fetch_deflated(entry, start, path)
            else:
                raise RuntimeError(f"unsupported method {entry['method']}")
            if path.stat().st_size != entry["usize"]:
                raise RuntimeError("size mismatch after download")
            if _file_crc(path) != entry["crc"]:
                path.unlink()
                raise RuntimeError("CRC mismatch")
            print(f"[ok] {path} ({entry['usize']/1e6:.1f} MB, crc verified)")
            return path
        except Exception as exc:
            last = exc
            print(f"[retry {attempt+1}/{retries}] {entry['name']}: {exc}")
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"download failed: {last}")


def _fetch_stored(entry: Dict, start: int, path: Path) -> None:
    existing = path.stat().st_size if path.exists() else 0
    with path.open("r+b" if existing else "wb") as fh:
        fh.seek(existing)
        pos = existing
        while pos < entry["csize"]:
            chunk_end = min(pos + (1 << 22) - 1, entry["csize"] - 1)
            data = http_range(URL, start + pos, start + chunk_end)
            fh.write(data)
            pos += len(data)
            if pos % (64 << 20) < (1 << 22):
                print(f"  {entry['name']}: {pos/1e6:.0f}/{entry['csize']/1e6:.0f} MB")


def _fetch_deflated(entry: Dict, start: int, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".part")
    crc = 0
    total = 0
    with tmp.open("wb") as fh:
        dec = zlib.decompressobj(-15)
        pos = 0
        while pos < entry["csize"]:
            chunk_end = min(pos + (1 << 23) - 1, entry["csize"] - 1)
            data = http_range(URL, start + pos, start + chunk_end)
            pos += len(data)
            out = dec.decompress(data)
            if out:
                fh.write(out)
                crc = zlib.crc32(out, crc)
                total += len(out)
            if pos % (64 << 20) < (1 << 23):
                print(f"  {entry['name']}: {pos/1e6:.0f}/{entry['csize']/1e6:.0f} MB compressed")
        out = dec.flush()
        if out:
            fh.write(out)
            crc = zlib.crc32(out, crc)
            total += len(out)
    if total != entry["usize"] or (crc & 0xFFFFFFFF) != entry["crc"]:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"decompressed size/crc mismatch ({total} bytes)")
    tmp.replace(path)


def _fetch_prefix_compressed(entry: Dict, nbytes: int, workers: int) -> bytes:
    start = data_offset(entry)
    nbytes = min(nbytes, entry["csize"])
    chunk = (nbytes + workers - 1) // workers

    def get(i: int) -> bytes:
        s = i * chunk
        e = min(s + chunk, nbytes) - 1
        if s >= nbytes:
            return b""
        return http_range(URL, start + s, start + e)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return b"".join(ex.map(get, range(workers)))


def fetch_prefix(entry: Dict, out_dir: Path, compressed_bytes: int,
                 uncompressed_bytes: int, workers: int = 24) -> Path:
    """Download a prefix of one member and inflate it to a playable fragment.

    The public mp4 files store ``moov`` at the end, so a prefix cannot be
    opened as a normal mp4.  The raw H.264 NAL stream in ``mdat`` is still
    decodable with the SPS/PPS extradata taken from one complete file.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(entry["name"]).stem
    raw_path = out_dir / f"{stem}.h264part"
    meta_path = out_dir / f"{stem}.json"
    if raw_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("raw_bytes") == raw_path.stat().st_size:
            print(f"[skip] {stem}")
            return raw_path

    comp = _fetch_prefix_compressed(entry, compressed_bytes, workers)
    dec = zlib.decompressobj(-15)
    raw = dec.decompress(comp, uncompressed_bytes)
    complete = len(comp) >= entry["csize"]
    if complete:
        raw += dec.flush()
        if len(raw) != entry["usize"] or (zlib.crc32(raw) & 0xFFFFFFFF) != entry["crc"]:
            raise RuntimeError(f"full-member CRC mismatch for {entry['name']}")
    if len(raw) < 4096 or raw[4:8] != b"ftyp":
        raise RuntimeError(f"bad mp4 prefix for {entry['name']}")
    raw_path.write_bytes(raw)
    meta_path.write_text(json.dumps({
        "name": entry["name"], "csize": entry["csize"], "usize": entry["usize"],
        "compressed_bytes": len(comp), "raw_bytes": len(raw), "complete": complete,
        "crc_verified": bool(complete),
    }, indent=1))
    print(f"[ok] {stem}: {len(raw)/1e6:.1f} MB raw"
          f"{' (complete, crc ok)' if complete else ' (prefix)'}")
    return raw_path


def fetch_prefix_all(out_dir: str, compressed_bytes: int, uncompressed_bytes: int,
                     videos: int, connections: int, names: List[str] | None = None) -> None:
    entries = load_entries()
    if names:
        wanted = {f"{n}.mp4" if not n.endswith(".mp4") else n for n in names}
        entries = [e for e in entries if e["name"] in wanted]
    with ThreadPoolExecutor(max_workers=videos) as ex:
        futures = [ex.submit(fetch_prefix, e, Path(out_dir), compressed_bytes,
                             uncompressed_bytes, connections) for e in entries]
        for fut in futures:
            fut.result()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_list = sub.add_parser("list")
    p_list.add_argument("--refresh", action="store_true")
    p_fetch = sub.add_parser("fetch")
    p_fetch.add_argument("names", nargs="+")
    p_fetch.add_argument("--out", default="data/mit/raw")
    p_pref = sub.add_parser("fetch-prefix")
    p_pref.add_argument("--out", default="data/mit/prefix")
    p_pref.add_argument("--compressed-bytes", type=int, default=8_000_000)
    p_pref.add_argument("--uncompressed-bytes", type=int, default=9_000_000)
    p_pref.add_argument("--videos", type=int, default=4)
    p_pref.add_argument("--connections", type=int, default=24)
    p_pref.add_argument("--names", nargs="*")
    args = parser.parse_args()

    if args.cmd == "fetch-prefix":
        fetch_prefix_all(args.out, args.compressed_bytes, args.uncompressed_bytes,
                         args.videos, args.connections, args.names)
        return

    entries = load_entries(refresh=getattr(args, "refresh", False))
    if args.cmd == "list":
        total = sum(e["usize"] for e in entries)
        print(f"{len(entries)} members, {total/1e9:.2f} GB uncompressed")
        for e in entries:
            print(f"{e['name']:24s} {e['usize']/1e6:8.1f} MB  method={e['method']}")
    else:
        by_name = {e["name"]: e for e in entries}
        for name in args.names:
            if name not in by_name:
                raise SystemExit(f"unknown member: {name}")
            fetch(by_name[name], Path(args.out))


if __name__ == "__main__":
    main()
