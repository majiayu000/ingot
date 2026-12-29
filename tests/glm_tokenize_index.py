"""Standalone regression: python3 tests/glm_tokenize_index.py (needs a C++17 compiler)."""
from pathlib import Path
import os
import struct
import subprocess
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[1] / "tools/glm-tokenize-oracle.cpp"
STUB = """#include <cstdint>
using llama_token = int32_t;
struct Params { bool vocab_only = false; };
inline Params llama_model_default_params() { return {}; }
inline int *llama_model_load_from_file(const char *, Params) { static int m; return &m; }
inline int *llama_model_get_vocab(int *m) { return m; }
inline void llama_model_free(int *) {}
inline int llama_tokenize(const int *, const char *, int len, llama_token *out, int cap, bool, bool) {
    if (!out || cap < 1) return -1;
    out[0] = len; return 1;
}
"""


class IndexTest(unittest.TestCase):
    def test_index_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "llama.h").write_text(STUB)
            exe = root / "oracle"
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-I", root,
                            SOURCE, "-o", exe], check=True)
            (root / "input").write_bytes(b"abc")
            for name, data, ok, message in [
                ("missing", None, False, ""),
                ("directory", None, False, ""),
                ("empty", "", True, "tokenized_documents=0\n"),
                ("invalid", "BAD\n", False, ""),
                ("row", f"encode\t{root / 'input'}\tx.u32\n", True, "tokenized_documents=1\n"),
                ("no-newline", f"encode\t{root / 'input'}\tx.u32", True, "tokenized_documents=1\n"),
            ]:
                with self.subTest(name=name):
                    index, out = root / name, root / (name + "-out")
                    if name == "directory":
                        index.mkdir()
                    elif data is not None:
                        index.write_text(data)
                    proc = subprocess.run([exe, "synthetic", index, out], capture_output=True, text=True)
                    self.assertEqual(proc.returncode == 0, ok, proc.stderr)
                    self.assertEqual(proc.stdout, message)
                    if name in ("row", "no-newline"):
                        self.assertEqual((out / "x.u32").read_bytes(), struct.pack("=i", 3))


if __name__ == "__main__":
    unittest.main()
