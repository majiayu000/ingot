"""Check first-visible timing from both actual benchmark drivers without loading a model."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
STUB = r'''#include <cstdint>
#include <algorithm>
#include <string>
#include <cstdlib>
using llama_token=int32_t;
struct llama_model{};struct llama_context{};
struct mp_t{int n_gpu_layers=0,load_mode=0,lazy_mode=0; bool use_extra_bufts=false;};
struct cp_t{unsigned n_ctx=0,n_batch=0,n_ubatch=0; int n_threads=0,n_threads_batch=0,type_k=0,type_v=0,expert_cache_slots=0,flash_attn_type=0;size_t moe_cache_size=0;};
enum {LLAMA_LOAD_MODE_NONE,LLAMA_LOAD_MODE_MMAP,LLAMA_LAZY_MODE_ON,GGML_TYPE_F32,LLAMA_FLASH_ATTN_TYPE_DISABLED};
inline void llama_backend_init(){} inline void ggml_backend_load_all(){}
inline mp_t llama_model_default_params(){return {};} inline cp_t llama_context_default_params(){return {};}
inline llama_model* llama_model_load_from_file(const char*,mp_t){static llama_model m;return &m;}
inline llama_context* llama_init_from_model(llama_model*,cp_t){static llama_context c;return &c;}
inline const llama_model* llama_model_get_vocab(llama_model*m){return m;} inline int llama_vocab_n_tokens(const llama_model*){return 4;}
inline llama_context* llama_get_memory(llama_context*c){return c;}
static int step;inline void llama_memory_clear(llama_context*,bool){step=-1;}
inline int llama_batch_get_one(llama_token*,int){return 0;}
inline int llama_decode(llama_context*,int){++step;return 0;} inline void llama_synchronize(llama_context*){}
inline const float* llama_get_logits_ith(llama_context*,int){static float vals[4];std::fill(vals,vals+4,0);const std::string s=std::getenv("FIXTURE_TOKENS");const int t=step>=int(s.size())?0:s[step]-'0';vals[t]=1;return vals;}
inline bool llama_vocab_is_eog(const llama_model*,int t){return t==0;}
inline int llama_token_to_piece(const llama_model*,int t,char*,int,int,bool){return t==1?0:1;}
inline void llama_free(llama_context*){} inline void llama_model_free(llama_model*){} inline void llama_backend_free(){}
'''


class FirstVisible(unittest.TestCase):
    def check_driver(self, path, invoke):
        for sequence in ("0", "10", "111", "20", "120", "221"):
            with self.subTest(driver=path, sequence=sequence):
                rows = [json.loads(line) for line in invoke(sequence).splitlines()]
                tokens = [int(ch) for ch in sequence.split("0", 1)[0]]
                self.assertEqual([row["round"] for row in rows], [0, 1])
                for row in rows:
                    self.assertEqual(row["tokens"], tokens)
                    self.assertEqual(row["stop"], "Eos" if "0" in sequence else "Length")
                    visible = row["first_visible_s"]
                    if 2 in tokens:
                        self.assertIsInstance(visible, (int, float))
                        self.assertGreaterEqual(visible, 0)
                        self.assertLessEqual(visible, row["total_s"])
                    else:
                        self.assertIsNone(visible)

    def test_benchmark_drivers(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "llama.h").write_text(STUB, encoding="utf-8")
            (work / "ggml-backend.h").write_text("", encoding="utf-8")
            prompt = work / "input.u32"
            prompt.write_bytes((1).to_bytes(4, "little"))
            for family in ("qwen", "glm"):
                source = ROOT / "tools" / f"{family}-bench-oracle.cpp"
                exe = work / family
                subprocess.run([*shlex.split(os.environ.get("CXX", "c++")), "-std=c++17",
                                "-I", str(work), str(source), "-o", str(exe)], check=True)
                args = [str(exe), "stub", str(prompt), "16", "3", "1", "4"]
                if family == "glm":
                    args.append("4")
                self.check_driver(family, lambda seq: subprocess.check_output(
                    args, env={**os.environ, "FIXTURE_TOKENS": seq}, text=True))


if __name__ == "__main__":
    unittest.main()
