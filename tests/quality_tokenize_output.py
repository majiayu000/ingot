"""Build the quality CLI against inert llama APIs; no model or GPU is used."""
import json
import os
from pathlib import Path
import resource
import signal
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
LLAMA = r"""#include <cstdint>
using llama_token = int32_t;
struct llama_model {};
struct llama_vocab {};
struct llama_context {};
struct model_params { bool vocab_only; int n_gpu_layers,load_mode,lazy_mode; };
struct context_params { int n_ctx,n_batch,n_ubatch,expert_cache_slots,n_threads,n_threads_batch; };
constexpr int LLAMA_LOAD_MODE_MMAP=0,LLAMA_LAZY_MODE_ON=1,LLAMA_TOKEN_ATTR_CONTROL=2;
inline void ggml_backend_load_all(){}
inline void llama_backend_init(){}
inline void llama_backend_free(){}
inline model_params llama_model_default_params(){return {};}
inline context_params llama_context_default_params(){return {};}
inline llama_model* llama_model_load_from_file(const char*,model_params){static llama_model m;return &m;}
inline llama_vocab* llama_model_get_vocab(llama_model*){static llama_vocab v;return &v;}
inline int llama_vocab_n_tokens(const llama_vocab*){return 8;}
inline int llama_tokenize(const llama_vocab*,const char*,int,llama_token* out,int n,bool,bool){if(!out||n<2)return -2;out[0]=1;out[1]=2;return 2;}
inline llama_context* llama_init_from_model(llama_model*,context_params){return nullptr;}
inline void llama_memory_clear(void*,bool){}
inline void* llama_get_memory(llama_context*){return nullptr;}
struct batch_t{int n_tokens;llama_token* token;int* pos,*n_seq_id,**seq_id;int8_t* logits;};
inline batch_t llama_batch_init(int,int,int){return {};}
inline int llama_decode(llama_context*,batch_t){return 1;}
inline void llama_synchronize(llama_context*){}
inline void llama_batch_free(batch_t){}
inline int llama_vocab_get_attr(const llama_vocab*,llama_token){return 0;}
inline const float* llama_get_logits_ith(llama_context*,int){return nullptr;}
inline void llama_free(llama_context*){}
inline void llama_model_free(llama_model*){}
"""

def zero_file_limit():
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))

class TokenizeOutput(unittest.TestCase):
    def test_buffered_write_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "llama.h").write_text(LLAMA)
            (d / "ggml-backend.h").write_text("")
            exe = d / "quality"
            subprocess.run([os.getenv("CXX", "c++"), "-std=c++17", "-I", str(d),
                            str(ROOT / "macos/quality-logits.cpp"), "-o", str(exe)], check=True)
            sample, empty = d / "input", d / "empty"
            sample.write_bytes(b"fixture text")
            empty.touch()
            cases = [(sample, d / "tokens", False, 0), (sample, d / "limited", True, 3),
                     (empty, d / "empty-out", False, 3), (sample, d, False, 3)]
            if Path("/dev/full").exists():
                cases.append((sample, Path("/dev/full"), False, 3))
            for src, out, limited, code in cases:
                with self.subTest(out=out):
                    run = subprocess.run([str(exe), "tokenize", "stub", str(src), str(out)],
                                         preexec_fn=zero_file_limit if limited else None,
                                         capture_output=True, text=True)
                    self.assertEqual(run.returncode, code)
                    if src == sample:
                        self.assertEqual(json.loads(run.stdout)["return"], code)
                    if not code:
                        self.assertEqual(out.read_bytes(), struct.pack("=ii", 1, 2))
                    if limited:
                        self.assertEqual(out.stat().st_size, 0)

if __name__ == "__main__":
    unittest.main()
