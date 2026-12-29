"""Round-trip TSV identities through both real oracle CLIs without model files."""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
STUB = r"""
#pragma once
#include <cstdint>
using llama_token = int32_t;
struct MP { int n_gpu_layers, load_mode, lazy_mode; bool use_extra_bufts; };
struct CP { unsigned n_ctx; int n_batch,n_ubatch,n_threads,n_threads_batch,type_k,type_v,
    expert_cache_slots,flash_attn_type; size_t moe_cache_size; };
enum { LLAMA_LOAD_MODE_MMAP, LLAMA_LOAD_MODE_NONE, LLAMA_LAZY_MODE_ON,
       GGML_TYPE_F32, LLAMA_FLASH_ATTN_TYPE_DISABLED };
inline void llama_backend_init() {} inline void llama_backend_free() {}
inline MP llama_model_default_params() { return {}; }
inline CP llama_context_default_params() { return {}; }
inline int* llama_model_load_from_file(const char*, MP) { static int m; return &m; }
inline int* llama_init_from_model(int* m, CP) { return m; }
inline int* llama_model_get_vocab(int* m) { return m; }
inline int llama_vocab_n_tokens(const int*) { return 1; }
inline int* llama_get_memory(int* c) { return c; }
inline void llama_memory_clear(int*, bool) {}
inline int llama_batch_get_one(llama_token*, int) { return 0; }
inline int llama_decode(int*, int) { return 0; }
inline void llama_synchronize(int*) {}
inline const float* llama_get_logits_ith(int*, int) { static const float l = 0; return &l; }
inline bool llama_vocab_is_eog(const int*, int) { return true; }
inline void llama_free(int*) {} inline void llama_model_free(int*) {}
"""


class QualityTaskIdentities(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / 'llama.h').write_text('#include <cstddef>\n' + STUB)
            (base / 'ggml-backend.h').write_text('inline void ggml_backend_load_all() {}\n')
            tokens = base / 'tokens'
            tokens.write_bytes(struct.pack('<i', 0))
            for model in ('qwen', 'glm'):
                exe = base / model
                subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-I', tmp,
                                ROOT / f'tools/{model}-tasks-oracle.cpp', '-o', exe], check=True)
                for i, (cat, ident) in enumerate((
                    ('math', 'plain'), ('中文', '🌱'), ('a"b', 'id'),
                    ('math', 'a"b'), (r'c\n', r'id\u0061'), ('c\x00', 'x\x0b'),
                )):
                    with self.subTest(model=model, case=i):
                        index, out = base / 'index', base / f'{model}-{i}.jsonl'
                        index.write_text(f'{cat}\t{ident}\t{tokens}\t1\n', encoding='utf-8')
                        subprocess.run([exe, 'synthetic', index, out, '8'], check=True,
                                       stdout=subprocess.PIPE)
                        row = json.loads(out.read_text(encoding='utf-8'))
                        self.assertEqual((row['category'], row['id']), (cat, ident))
                        self.assertEqual((row['stop'], row['tokens']), ('Eos', []))


if __name__ == '__main__':
    unittest.main()
