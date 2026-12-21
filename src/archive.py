"""Seek over verified-size local ZIP fragments without extracting archive paths."""

import io
import os
from pathlib import Path

from src.fetch import ARCHIVE_SIZE

INDEX = Path("data/raw/zenodo-index")
MEMBERS = Path("data/raw/zenodo-members")
INDEX_RANGES = [(4_469_042_310, 4_473_162_155), (4_473_162_156, ARCHIVE_SIZE - 1)]


class ZipFragments(io.RawIOBase):
    def __init__(self):
        super().__init__()
        self.position = 0
        self.regions = {}
        for directory in (INDEX, MEMBERS):
            if directory.exists():
                for path in directory.glob("*.part"):
                    self.add(path)

    def add(self, path):
        self.regions[int(path.stem)] = path, path.stat().st_size

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self.position, os.SEEK_END: ARCHIVE_SIZE}[whence]
        self.position = max(0, base + offset)
        return self.position

    def read(self, size=-1):
        if size < 0:
            size = ARCHIVE_SIZE - self.position
        size = min(size, max(0, ARCHIVE_SIZE - self.position))
        chunks = []
        while size:
            match = next(((offset, path, count) for offset, (path, count) in self.regions.items()
                          if offset <= self.position < offset + count), None)
            if match is None:
                raise OSError(f"No local fragment at archive offset {self.position}")
            start, path, count = match
            offset = self.position - start
            with path.open("rb") as stream:
                stream.seek(offset)
                data = stream.read(min(size, count - offset))
            if not data:
                raise OSError("Truncated local ZIP fragment")
            chunks.append(data)
            self.position += len(data)
            size -= len(data)
        return b"".join(chunks)
