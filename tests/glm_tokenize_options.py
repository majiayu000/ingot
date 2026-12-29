"""Test the reference tokenizer CLI contract using synthetic inputs and a stub backend."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("tools/glm-oracle.cpp", "tools/glm-trunk-hidden-oracle.cpp")
LLAMA = r"""
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
using llama_token = std::int32_t;
struct ggml_tensor { const char *name; };
inline bool ggml_is_contiguous(ggml_tensor*) { return true; }
inline size_t ggml_nbytes(ggml_tensor*) { return 0; }
inline void ggml_backend_tensor_get(ggml_tensor*, void*, size_t, size_t) {}
inline void ggml_backend_load_all() {}
inline void llama_backend_init() { std::fputs("backend-init", stderr); }
inline void llama_backend_free() {}
enum { LLAMA_LOAD_MODE_NONE, LLAMA_LAZY_MODE_ON, GGML_TYPE_F32, LLAMA_FLASH_ATTN_TYPE_DISABLED };
struct mp { int n_gpu_layers, load_mode, lazy_mode; bool use_extra_bufts, vocab_only; };
inline mp llama_model_default_params() { return {}; }
inline int* llama_model_load_from_file(const char*, mp) { static int model; return &model; }
inline void llama_model_free(int*) {}
inline int* llama_model_get_vocab(int* m) { return m; }
inline int llama_tokenize(const int*, const char*, int, llama_token* ids, int n, bool, bool special) {
    if (!ids || n < 1) return -1;
    ids[0] = special ? 41 : 9; return 1;
}
struct cp { int n_ctx, n_batch, n_ubatch, n_threads, n_threads_batch, type_k, type_v, flash_attn_type;
    size_t moe_cache_size; bool (*cb_eval)(ggml_tensor*, bool, void*); void* cb_eval_user_data; };
inline cp llama_context_default_params() { return {}; }
inline int* llama_init_from_model(int* m, cp) { return m; }
inline int llama_vocab_n_tokens(const int*) { return 1; }
inline int llama_batch_get_one(llama_token*, int) { return 0; }
inline int llama_decode(int*, int) { return 0; }
inline void llama_synchronize(int*) {}
inline float* llama_get_logits_ith(int*, int) { static float value; return &value; }
inline void llama_free(int*) {}
"""


class TokenizeOptions(unittest.TestCase):
    def test_tokenize_options(self):
        with tempfile.TemporaryDirectory() as temp:
            here = Path(temp)
            (here / "llama.h").write_text(LLAMA)
            (here / "ggml-backend.h").write_text('#include "llama.h"\n')
            for src in SOURCES:
                exe = here / Path(src).stem
                subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-I", temp,
                                str(ROOT / src), "-o", str(exe)], check=True)
                cases = [
                    ([], 0, "[9]\n"), (["--special"], 0, "[41]\n"),
                    (["--specail"], 1, ""), (["--special=true"], 1, ""), ([""], 1, ""),
                    (["--special", "extra"], 1, ""),
                ]
                for flags, rc, output in cases:
                    with self.subTest(source=src, flags=flags):
                        p = subprocess.run([str(exe), "tokenize", "unused.gguf", "<fixture>", *flags],
                                           capture_output=True, text=True)
                        self.assertEqual((p.returncode, p.stdout), (rc, output))
                        self.assertEqual("backend-init" in p.stderr, rc == 0)


if __name__ == "__main__":
    unittest.main()
