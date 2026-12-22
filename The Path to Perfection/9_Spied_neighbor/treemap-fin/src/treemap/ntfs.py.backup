"""
Минимальный read-only парсер NTFS MFT.

Работает напрямую с образом диска или раздела (например, \\\\.\\C: или
файл-образ). Требует прав администратора на Windows для доступа к
\\\\.\\C:. На Linux/macOS можно парсить образ, созданный `dd`.

Поддерживает:
- чтение загрузочного сектора (BPB) для получения размеров кластера,
  позиции MFT и размера записи MFT;
- чтение записей MFT (FILE records) и разбор атрибутов $FILE_NAME (0x30)
  и $DATA (0x80);
- построение дерева Node по ссылкам parent_ref.

Не поддерживает:
- сжатые/разреженные файлы (считает логический размер);
- alternate data streams;
- восстановление удалённых записей.
"""
from __future__ import annotations
import os
import struct
from typing import Optional
from .model import Node

ATTR_FILE_NAME = 0x30
ATTR_DATA = 0x80
ATTR_END = 0xFFFFFFFF


class _Reader:
    """Абстракция чтения по смещению из файла или устройства."""

    def __init__(self, path: str):
        self.path = path
        self.f = open(path, "rb", buffering=0)

    def read_at(self, offset: int, size: int) -> bytes:
        self.f.seek(offset)
        return self.f.read(size)

    def close(self) -> None:
        self.f.close()


def _parse_bpb(boot: bytes) -> dict:
    if boot[3:11] != b"NTFS    ":
        raise ValueError("not an NTFS volume")
    bytes_per_sector = struct.unpack_from("<H", boot, 0x0B)[0]
    sectors_per_cluster = boot[0x0D]
    cluster_size = bytes_per_sector * sectors_per_cluster
    mft_lcn = struct.unpack_from("<Q", boot, 0x30)[0]
    mft_record_size = struct.unpack_from("<b", boot, 0x40)[0]
    if mft_record_size > 0:
        record_size = mft_record_size * cluster_size
    else:
        record_size = 1 << (-mft_record_size)
    return {
        "cluster_size": cluster_size,
        "mft_lcn": mft_lcn,
        "record_size": record_size,
        "mft_offset": mft_lcn * cluster_size,
    }


def _apply_fixups(record: bytearray, sector_size: int) -> bytearray:
    """Применить update sequence array (USA) к записи MFT."""
    usa_offset = struct.unpack_from("<H", record, 0x04)[0]
    usa_count = struct.unpack_from("<H", record, 0x06)[0]
    if usa_count < 1:
        return record
    usn = record[usa_offset:usa_offset + 2]
    for i in range(1, usa_count):
        pos = i * sector_size - 2
        if pos + 2 <= len(record):
            record[pos:pos + 2] = record[usa_offset + i * 2:usa_offset + i * 2 + 2]
    return record


def _parse_attrs(record: bytes, record_size: int) -> list[dict]:
    """Разобрать атрибуты записи MFT."""
    attrs: list[dict] = []
    attr_off = struct.unpack_from("<H", record, 0x14)[0]
    pos = attr_off
    while pos + 4 <= record_size:
        atype = struct.unpack_from("<I", record, pos)[0]
        if atype == ATTR_END:
            break
        length = struct.unpack_from("<I", record, pos + 4)[0]
        if length == 0 or pos + length > record_size:
            break
        non_resident = record[pos + 8]
        name_len = record[pos + 9]
        name_off = struct.unpack_from("<H", record, pos + 10)[0]
        attr = {"type": atype, "non_resident": non_resident}
        if non_resident == 0:
            value_len = struct.unpack_from("<I", record, pos + 16)[0]
            value_off = struct.unpack_from("<H", record, pos + 20)[0]
            attr["value"] = record[pos + value_off:pos + value_off + value_len]
        else:
            real_size = struct.unpack_from("<Q", record, pos + 0x30)[0]
            attr["real_size"] = real_size
        attrs.append(attr)
        pos += length
    return attrs


def _parse_file_name(value: bytes) -> dict:
    if len(value) < 0x42:
        return {}
    parent_ref = struct.unpack_from("<Q", value, 0x00)[0] & 0x0000FFFFFFFFFFFF
    name_len = value[0x40]
    name = value[0x42:0x42 + name_len * 2].decode("utf-16le", errors="replace")
    flags = struct.unpack_from("<I", value, 0x38)[0]
    return {"parent": parent_ref, "name": name, "flags": flags}


def scan_mft(device: str, max_depth: int = 8) -> Node:
    """Просканировать NTFS-том через MFT. Возвращает корневое дерево."""
    r = _Reader(device)
    try:
        boot = r.read_at(0, 512)
        info = _parse_bpb(boot)
        rec_size = info["record_size"]
        sector = 512

        # читаем первые записи MFT, чтобы найти $MFT (запись 0)
        # и корневую директорию (запись 5)
        records: dict[int, dict] = {}
        # читаем блоками: MFT может быть фрагментирован, но для простоты
        # читаем последовательно с mft_offset
        mft_off = info["mft_offset"]
        # ограничим разумным количеством записей
        max_records = 1_000_000
        idx = 0
        while idx < max_records:
            raw = r.read_at(mft_off + idx * rec_size, rec_size)
            if len(raw) < rec_size:
                break
            if raw[0:4] != b"FILE":
                # возможно, дальше пусто — эвристика
                if raw == b"\x00" * rec_size:
                    idx += 1
                    continue
            rec = bytearray(raw)
            rec = _apply_fixups(rec, sector)
            attrs = _parse_attrs(rec, rec_size)
            fn = None
            data_size = 0
            is_dir = False
            for a in attrs:
                if a["type"] == ATTR_FILE_NAME and "value" in a:
                    parsed = _parse_file_name(a["value"])
                    if parsed:
                        fn = parsed
                        is_dir = bool(parsed["flags"] & 0x10000000)
                elif a["type"] == ATTR_DATA:
                    if a.get("non_resident"):
                        data_size = a.get("real_size", 0)
                    elif "value" in a:
                        data_size = len(a["value"])
            if fn:
                records[idx] = {
                    "parent": fn["parent"],
                    "name": fn["name"],
                    "is_dir": is_dir,
                    "size": data_size,
                }
            idx += 1

        # строим дерево: root = запись 5 (корневая директория)
        children_map: dict[int, list[int]] = {}
        for rid, rec in records.items():
            if rid == 5:
                continue
            children_map.setdefault(rec["parent"], []).append(rid)

        def _build(rid: int, depth: int) -> Node:
            rec = records[rid]
            if depth >= max_depth or not rec["is_dir"]:
                ext = os.path.splitext(rec["name"])[1].lower()
                return Node(name=rec["name"], weight=rec["size"] or 0.0,
                            ext=ext if not rec["is_dir"] else "dir", depth=depth)
            kids = [_build(c, depth + 1) for c in children_map.get(rid, [])]
            total = sum(k.total_weight() for k in kids)
            return Node(name=rec["name"], weight=total, ext="dir",
                        depth=depth, children=kids)

        root_rec = records.get(5)
        if not root_rec:
            raise RuntimeError("root MFT record not found")
        return _build(5, 0)
    finally:
        r.close()
