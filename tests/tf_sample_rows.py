"""Check the real TF oracle CLIs with position-identifying synthetic logits."""
import itertools
import json
import os
import resource
import signal
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
STUB = r'''
#pragma once
#include <cstdint>
using llama_token = int32_t;
constexpr int LLAMA_LOAD_MODE_MMAP=1, LLAMA_LOAD_MODE_NONE=0, LLAMA_LAZY_MODE_ON=0,
    GGML_TYPE_F32=0, LLAMA_FLASH_ATTN_TYPE_DISABLED=0;
struct Params { int n_gpu_layers, load_mode, lazy_mode, n_ctx, n_batch, n_ubatch,
    n_threads, n_threads_batch, type_k, type_v, expert_cache_slots, flash_attn_type;
    bool use_extra_bufts; size_t moe_cache_size; };
struct Batch { int n_tokens; int *token, *pos, *n_seq_id, **seq_id, *logits; };
static int ctx, tokens[1024], pos[1024], counts[1024], logits[1024], seqs[1024], *ids[1024];
inline Batch llama_batch_init(int n,int,int) {
    for(int i=0;i<n;i++)ids[i]=&seqs[i];
    return {0,tokens,pos,counts,ids,logits};
}
inline void llama_backend_init(){} inline void ggml_backend_load_all(){}
inline Params llama_model_default_params(){return {};} inline Params llama_context_default_params(){return {};}
inline int* llama_model_load_from_file(const char*,Params){return &ctx;}
inline int* llama_init_from_model(int*,Params){return &ctx;}
inline int* llama_model_get_vocab(int*){return &ctx;} inline int llama_vocab_n_tokens(int*){return 2;}
inline int* llama_get_memory(int*){return &ctx;} inline void llama_memory_clear(int*,bool){}
inline int llama_decode(int*,Batch){return 0;} inline void llama_synchronize(int*){}
inline const float* llama_get_logits_ith(int*,int i){
    static float v[2]; v[0]=float(pos[i]); v[1]=float(pos[i])+0.5f; return v;
}
inline void llama_batch_free(Batch){} inline void llama_free(int*){}
inline void llama_model_free(int*){} inline void llama_backend_free(){}
'''

class TeacherForcingRowOrder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.d = Path(cls.tmp.name)
        (cls.d / "llama.h").write_text("#include <cstddef>\n"+STUB)
        (cls.d / "ggml-backend.h").write_text('#include "llama.h"\n')
        cls.bins = []
        for family in ("qwen", "glm"):
            binary = cls.d / family
            subprocess.run([os.environ.get("CXX","c++"), "-std=c++17", "-I", str(cls.d),
                            str(ROOT/"tools"/f"{family}-tf-oracle.cpp"), "-o", str(binary)], check=True)
            cls.bins.append(binary)

    def run_case(self, binary, field, n=5):
        with tempfile.TemporaryDirectory(dir=self.d) as temp:
            work = Path(temp)
            prompt, index, out = work/"prompt", work/"index.tsv", work/"out"
            prompt.write_bytes(struct.pack("<i", 0)*n)
            index.write_bytes(f"sample\tcase\t{prompt}\t{field}\n".encode())
            proc = subprocess.run([binary,"unused",index,out],capture_output=True)
            blob = out/"sample-case.f32"
            return proc.returncode, blob.read_bytes() if blob.exists() else None, (out/"scores.jsonl").read_bytes()

    def test_outputs_must_fit(self):
        # A failed write can surface only on flush or close. Limit just the
        # child process and retain its artifacts for comparison.
        def limit(size):
            def apply():
                signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
                resource.setrlimit(resource.RLIMIT_FSIZE, (size, size))
            return apply

        for binary in self.bins:
            for positions, size, success in (("", 0, False),
                                             (",".join(map(str, range(33))), 256, False),
                                             (",".join(map(str, range(32))), 256, True)):
                with self.subTest(driver=binary.name, size=size, positions=positions):
                    with tempfile.TemporaryDirectory(dir=self.d) as temp:
                        d = Path(temp)
                        prompt, index, out = d/"input", d/"index", d/"out"
                        prompt.write_bytes(struct.pack("<i", 0) * 34)
                        index.write_text(f"sample\tcase\t{prompt}\t{positions}\n")
                        result = subprocess.run([binary, "unused", index, out],
                                                preexec_fn=limit(size), capture_output=True)
                        if success:
                            self.assertEqual(result.returncode, 0)
                            self.assertEqual(json.loads((out/"scores.jsonl").read_text())["tokens"], 33)
                            self.assertEqual((out/"sample-case.f32").stat().st_size, 256)
                        else:
                            self.assertNotEqual(result.returncode, 0)
                            self.assertNotIn(b"TF sample/case", result.stdout)
                            self.assertEqual((out/"scores.jsonl").read_bytes(), b"")

    def test_manifest_order(self):
        for binary in self.bins:
            for order in [(), (0,), *itertools.permutations((0,2,3)), (65,0,63)]:
                with self.subTest(binary=binary.name, order=order):
                    n = max(order,default=0)+2
                    code, data, scores = self.run_case(binary, ",".join(map(str,order)), n)
                    self.assertEqual(code, 0)
                    self.assertEqual(json.loads(scores)["tokens"], n-1)
                    self.assertEqual(data, b"".join(struct.pack("<ff",i,i+0.5) for i in order))

    def test_accepted_spellings(self):
        for binary in self.bins:
            for field in ("2,0\r", "+2, 0 "):
                with self.subTest(binary=binary.name, field=field):
                    self.assertEqual(self.run_case(binary, field)[:2], (0, struct.pack("<ffff",2,2.5,0,0.5)))

    def test_invalid_samples(self):
        for binary in self.bins:
            for field in ("1,1", "4", "-1", "1x", "1,", "0,,1", "2147483648"):
                with self.subTest(binary=binary.name, field=field):
                    code, data, scores = self.run_case(binary,field)
                    self.assertNotEqual(code,0)
                    self.assertIsNone(data)
                    self.assertEqual(scores,b"")

if __name__ == "__main__":
    unittest.main()
