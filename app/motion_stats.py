"""Keep CSV column names, category labels and data-quality counts only."""

from __future__ import annotations

import csv
import re
import stat
import unicodedata
from collections.abc import Iterator
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import TextIO


class CsvError(ValueError):
    """A message safe to display without exposing paths or file contents."""


@dataclass(slots=True)
class Counts:
    rows: int
    missing_rows: int
    missing: list[int]

    def add(self, blanks: list[int]) -> None:
        self.rows += 1
        self.missing_rows += bool(blanks)
        for index in blanks:
            self.missing[index] += 1

    @property
    def missing_cells(self) -> int:
        return sum(self.missing)

    @property
    def completeness(self) -> float:
        return 1 - self.missing_cells / (self.rows * len(self.missing))


@dataclass(slots=True)
class Report:
    headers: tuple[str, ...]
    total: Counts
    groups: dict[str, dict[str, Counts]]


# Only explicit categorical headers qualify. Never group on a measurement, time or row index.
_CATEGORIES = frozenset(
    "config configuration profile category variant group preset combo combination loadout "
    "item weapon gun 配置 方案 类别 分类 变体 组别 分组 组 预设 组合 道具 武器 枪械 枪支".split()
)
# The supplied game CSV files put a descriptive dataset title in the first
# categorical column; these exact aliases are labels, never measurements.
_DATASET_CATEGORY_ALIASES = frozenset(
    ("pubg端游·常规模式·站姿无配件", "pubg端游·战术竞技·站姿", "枪口", "下挂", "枪托")
)
_MISSING = {"", "na", "n/a", "nan", "null"}
_MAX_RECORD = 256 * 1024
_MAX_LABELS = 2048
_LABEL = re.compile(r"[\w][\w .()（）|/+\-·]{0,63}")


def _category(header: str) -> bool:
    key = re.sub(r"[\s_-]+", "", header)
    return key in _DATASET_CATEGORY_ALIASES or re.sub(r"(id|name|编号|名|名称)$", "", key) in _CATEGORIES


def _records(stream: TextIO, cancelled: Event) -> Iterator[list[str]]:
    # Bound even an unterminated multiline field or a line containing millions of delimiters.
    length = 0

    def lines() -> Iterator[str]:
        nonlocal length
        while True:
            if cancelled.is_set():
                raise CancelledError()
            line = stream.readline(_MAX_RECORD + 1)
            if not line:
                return
            length += len(line)
            if length > _MAX_RECORD:
                raise CsvError("单条记录超过 256 Ki 字符，请拆分文件")
            if "\x00" in line:
                raise CsvError("文件含无效字符，请选择文本 CSV")
            yield line

    for row in csv.reader(lines(), strict=True):
        length = 0
        if not row or (len(row) == 1 and not row[0].strip()):
            continue
        yield [cell.strip() for cell in row]


def _summarize(stream: TextIO, cancelled: Event) -> Report:
    records = _records(stream, cancelled)
    headers = tuple(next(records, ()))
    width = len(headers)
    if not width:
        raise CsvError("文件为空，未找到列名")
    if not 2 <= width <= 128:
        raise CsvError("请选择包含 2 至 128 列的逗号分隔 CSV")
    if any(not h or len(h) > 80 or not h.isprintable() for h in headers):
        raise CsvError("列名为空、过长或含有无效字符")
    if not any(c.isalpha() for h in headers for c in h):
        raise CsvError("未找到文字列名，请检查首行表头")
    names = [unicodedata.normalize("NFKC", h).casefold() for h in headers]
    if len(set(names)) != width:
        raise CsvError("存在重复列名，请检查表头")

    total = Counts(0, 0, [0] * width)
    indices = [i for i, name in enumerate(names) if _category(name)]
    active: dict[int, dict[str, Counts]] = {i: {} for i in indices[:8]}
    for row in records:
        if len(row) != width:
            raise CsvError(f"第 {total.rows + 1} 条记录的列数与表头不一致")
        blanks = [i for i, value in enumerate(row) if value.casefold() in _MISSING]
        total.add(blanks)
        for i in tuple(active):
            if i in blanks:
                continue
            label = row[i]
            bucket = active[i]
            if label not in bucket:
                # Discard the whole dimension instead of publishing a partial group count.
                if (
                    len(bucket) >= _MAX_LABELS
                    or not _LABEL.fullmatch(label)
                    or not (label.isdecimal() or any(c.isalpha() for c in label))
                ):
                    del active[i]
                    continue
                bucket[label] = Counts(0, 0, [0] * width)
            bucket[label].add(blanks)

    if cancelled.is_set():
        raise CancelledError()
    if not total.rows:
        raise CsvError("文件只有表头，没有可统计的数据")
    groups = {headers[i]: dict(sorted(b.items())) for i, b in active.items() if b}
    return Report(headers, total, groups)


def read_csv(path: Path, cancelled: Event) -> Report:
    if cancelled.is_set():
        raise CancelledError()
    try:
        if path.suffix.lower() != ".csv" or str(path).startswith(("//", "\\\\")):
            raise CsvError("请选择本机 CSV 文件")
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise CsvError("请选择本机 CSV 文件")
        if info.st_size > 64 * 1024 * 1024:
            raise CsvError("文件超过 64 MiB，请拆分后重试")
        for encoding in ("utf-8-sig", "gb18030"):
            try:
                with path.open("r", encoding=encoding, newline="") as stream:
                    return _summarize(stream, cancelled)
            except UnicodeDecodeError:
                if cancelled.is_set():
                    raise CancelledError() from None
        raise CsvError("无法识别编码，请使用 UTF-8 或 GB18030")
    except CsvError:
        raise
    except csv.Error:
        raise CsvError("CSV 格式错误，请检查引号和字段长度") from None
    except (OSError, ValueError, OverflowError):
        raise CsvError("文件无法读取，请检查文件是否存在且可读") from None
