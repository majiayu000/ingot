"""Regression coverage for repeated extraction into the same tokenizer pack."""
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from strata_tokenizer import extract


def gguf(template):
    def string(s):
        data = s.encode("utf-8")
        return struct.pack("<Q", len(data)) + data

    def field(name, kind, payload):
        return string(name) + struct.pack("<I", kind) + payload

    fields = [
        field("tokenizer.ggml.model", 8, string("gpt2")),
        field("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 1) + string("a")),
        field("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, 0)),
    ]
    if template is not None:
        fields.append(field("tokenizer.chat_template", 8, string(template)))
    return b"GGUF" + struct.pack("<IQQ", 3, 0, len(fields)) + b"".join(fields)


class TemplateExtraction(unittest.TestCase):
    def test_reextract_matches_current_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, pack = root / "model.gguf", root / "pack"
            template_path = pack / "tokenizer" / "chat_template.jinja"
            for template in ("first", None, "替换\n", "", None, "last"):
                with self.subTest(template=template):
                    model.write_bytes(gguf(template))
                    extract(model, pack)
                    if template:
                        self.assertEqual(template_path.read_bytes(), template.encode())
                    else:
                        self.assertFalse(template_path.exists())
                    self.assertTrue((template_path.parent / "vocab.json").is_file())


if __name__ == "__main__":
    unittest.main()
