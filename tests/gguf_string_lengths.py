"""Parse final GGUF metadata strings without weights or temporary files."""
import io
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from gguf_reader import GGUFFile


def u32(n):
    return struct.pack("<I", n)


def u64(n):
    return struct.pack("<Q", n)


def scan(value):
    key = b"fixture.name"
    data = b"GGUF" + u32(3) + u64(0) + u64(1) + u64(len(key)) + key + value
    with patch.object(Path, "open", return_value=io.BytesIO(data)):
        return GGUFFile(Path("fixture.gguf")).metadata[key.decode()]


class GGUFStringLength(unittest.TestCase):
    def test_truncated_scalar(self):
        with self.assertRaisesRegex(ValueError, "truncated GGUF string"):
            scan(u32(8) + u64(5) + b"ab")

    def test_truncated_last_array_string(self):
        with self.assertRaisesRegex(ValueError, "truncated GGUF string"):
            scan(u32(9) + u32(8) + u64(2) + u64(1) + b"a" + u64(3) + b"b")

    def test_complete_string_values(self):
        word = "猫".encode()
        self.assertEqual(scan(u32(8) + u64(len(word)) + word), "猫")
        self.assertEqual(scan(u32(9) + u32(8) + u64(2) + u64(0) + u64(1) + b"b"), ["", "b"])


if __name__ == "__main__":
    unittest.main()
