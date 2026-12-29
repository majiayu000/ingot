"""Exercise vision oracle projection-width failures without a model, GPU, or llama.cpp."""
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest


ORACLE = Path(__file__).resolve().parents[1] / "tools/qwen-vision-oracle.cpp"
STUB = r"""#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
struct llama_model {};
struct llama_context {};
struct llama_vocab {};
struct mtmd_bitmap {};
struct mtmd_context {};
struct mtmd_input_chunks {};
struct mtmd_input_chunk {};
using llama_token=int; using llama_pos=int;
struct llama_batch {llama_pos* pos;};
struct model_params {int n_gpu_layers,load_mode,lazy_mode; bool vocab_only;};
struct context_params {int n_ctx,n_batch,n_ubatch,n_threads,n_threads_batch,type_k,type_v;};
struct mtmd_params {bool warmup,print_timings;};
struct mtmd_input_text {const char* text;size_t n;bool a,b;};
struct bitmap_result {mtmd_bitmap* bitmap;};
struct gguf_init_params {bool n;void* ctx;};
enum {LLAMA_LOAD_MODE_MMAP, LLAMA_LAZY_MODE_ON, GGML_TYPE_F32, MTMD_INPUT_CHUNK_TYPE_IMAGE, MTMD_INPUT_CHUNK_TYPE_TEXT};
inline void llama_backend_init(){} inline void llama_backend_free(){} inline void ggml_backend_load_all(){}
inline model_params llama_model_default_params(){return {};}
inline llama_model* llama_model_load_from_file(const char*,model_params){static llama_model m;return &m;}
inline void llama_model_free(llama_model*){}
inline mtmd_params mtmd_context_params_default(){return {};}
inline mtmd_context* mtmd_init_from_file(const char*,llama_model*,mtmd_params){static mtmd_context v;return &v;}
inline bitmap_result mtmd_helper_bitmap_init_from_file(mtmd_context*,const char*,bool,int){static mtmd_bitmap b;return {&b};}
inline int mtmd_helper_init_opt_default(){return 0;}
inline const char* mtmd_get_marker(mtmd_context*){return "<image>";}
inline mtmd_input_chunks* mtmd_input_chunks_init(){static mtmd_input_chunks c;return &c;}
inline void mtmd_input_chunks_free(mtmd_input_chunks*){}
inline int mtmd_tokenize(mtmd_context*,mtmd_input_chunks*,const mtmd_input_text*,const mtmd_bitmap**,size_t){return 0;}
inline size_t mtmd_input_chunks_size(mtmd_input_chunks*){return 1;}
inline mtmd_input_chunk* mtmd_input_chunks_get(mtmd_input_chunks*,size_t){static mtmd_input_chunk c;return &c;}
inline int mtmd_input_chunk_get_type(mtmd_input_chunk*){return MTMD_INPUT_CHUNK_TYPE_IMAGE;}
inline int mtmd_encode_chunk(mtmd_context*,mtmd_input_chunk*){return 0;}
inline size_t mtmd_input_chunk_get_n_tokens(mtmd_input_chunk*){return 2;}
inline int mtmd_input_chunk_get_n_pos(mtmd_input_chunk*){return 2;}
inline const float* mtmd_get_output_embd(mtmd_context*){static float v[]={1,2,3,4,5,6};return v;}
inline void mtmd_bitmap_free(mtmd_bitmap*){} inline void mtmd_free(mtmd_context*){}
struct gguf_ctx {const char* mode;};
inline gguf_ctx* gguf_init_from_file(const char* p,gguf_init_params){static gguf_ctx v;v.mode=p;return std::strcmp(p,"no-metadata")==0?nullptr:&v;}
inline int gguf_find_key(gguf_ctx* g,const char* key){return std::strcmp(key,"clip.vision.projection_dim")==0 && std::strcmp(g->mode,"no-key")!=0?0:-1;}
inline uint32_t gguf_get_val_u32(gguf_ctx* g,int){return std::strcmp(g->mode,"zero-width")==0?0:3;}
inline void gguf_free(gguf_ctx*){}
inline context_params llama_context_default_params(){return {};}
inline llama_context* llama_init_from_model(llama_model*,context_params){static llama_context c;return &c;}
inline const llama_token* mtmd_input_chunk_get_tokens_text(mtmd_input_chunk*,size_t* n){*n=0;return nullptr;}
inline int mtmd_helper_eval_chunks(mtmd_context*,llama_context*,mtmd_input_chunks*,int,int,int,bool,llama_pos* past){*past=0;return 0;}
inline llama_vocab* llama_model_get_vocab(llama_model*){static llama_vocab v;return &v;}
inline int llama_vocab_n_tokens(llama_vocab*){return 1;}
inline const float* llama_get_logits_ith(llama_context*,int){static float l[]={1};return l;}
inline bool llama_vocab_is_eog(llama_vocab*,int){return true;}
inline llama_batch llama_batch_get_one(llama_token*,int){return {};}
inline int llama_decode(llama_context*,llama_batch){return 0;}
inline void llama_free(llama_context*){}
"""


class VisionProjectionWidth(unittest.TestCase):
    def test_embed_requires_positive_projection_width(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for header in ["llama.h", "mtmd.h", "mtmd-helper.h", "gguf.h"]:
                (root / header).write_text('#include "fixture.h"\n')
            (root / "fixture.h").write_text("#pragma once\n" + STUB)
            binary = root / "oracle"
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17",
                            "-I", str(root), str(ORACLE), "-o", str(binary)], check=True)
            prompt = root / "prompt"
            prompt.write_text("")
            for mode, projector in [("embed", "no-key"), ("embed", "no-metadata"),
                                    ("embed", "zero-width"), ("embed", "valid"),
                                    ("generate", "no-key")]:
                with self.subTest(mode=mode, projector=projector):
                    dest = root / "out"
                    dest.write_bytes(b"keep previous bytes")
                    args = [str(binary), mode, "model", projector, str(prompt)]
                    if mode == "generate":
                        args.extend(["1", str(dest), "image"])
                    else:
                        args.append(str(dest))
                    result = subprocess.run(args, capture_output=True)
                    if mode == "generate":
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertIn(b"generated 0", result.stdout)
                        self.assertEqual(dest.read_bytes(), struct.pack("=i", 0))
                    elif projector == "valid":
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertEqual(result.stdout, b"tokens=2 n_pos=2 embd=3\n")
                        self.assertEqual(dest.read_bytes(), struct.pack("=6f", 1, 2, 3, 4, 5, 6))
                    else:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertNotIn(b"tokens=", result.stdout)
                        self.assertEqual(dest.read_bytes(), b"keep previous bytes")


if __name__ == "__main__":
    unittest.main()
