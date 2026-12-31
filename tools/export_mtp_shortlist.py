"""Export an exact Q8_0/Q4_0 Qwen4Exp or GLM5-Next draft head from local int32 vocabulary IDs.

Use tools/draft_vocab.py for Qwen, or the native draft_vocab example for GLM.
The Python corpus tokenizer currently implements only the Qwen pre-tokenizer.
Requires NumPy and the pinned llama.cpp gguf-py package on PYTHONPATH.
The full tokenizer, embeddings and all other tensors are retained.
"""
from __future__ import annotations

import argparse
from pathlib import Path


# Keep validation scratch independent of the size of unchanged GGUF tensors.
_COMPARE_BYTES = 1 << 20


def _equal_tensor_bytes(source, written, ids=None):
    import numpy as np

    if ids is not None:
        if written.shape != (len(ids), *source.shape[1:]):
            return False
        # Fancy indexing copies. Gather only a bounded group of complete rows.
        step = max(1, _COMPARE_BYTES // max(1, source[:1].nbytes))
        return all(_equal_tensor_bytes(source[ids[i:i + step]], written[i:i + step])
                   for i in range(0, len(ids), step))

    source, written = source.view(np.uint8), written.view(np.uint8)
    if source.shape != written.shape:
        return False
    parts = np.nditer([source, written], flags=["buffered", "external_loop", "zerosize_ok"],
                      order="C", buffersize=_COMPARE_BYTES)
    return all(np.array_equal(original, exported) for original, exported in parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="original full-vocabulary Q8_0/Q4_0 MTP GGUF")
    parser.add_argument("ids", type=Path, help="unique little-endian int32 global token IDs")
    parser.add_argument("output", type=Path, help="new GGUF file")
    args = parser.parse_args()

    import numpy as np
    import gguf

    if args.output.exists():
        parser.error("output already exists")
    raw = args.ids.read_bytes()
    if len(raw) % 4:
        parser.error("IDs must be a little-endian int32 array")
    ids = np.frombuffer(raw, dtype="<i4")
    reader = gguf.GGUFReader(args.model)
    architecture = reader.get_field("general.architecture").contents()
    if architecture not in ("qwen4exp", "glm5-next"):
        parser.error("requires a supported Qwen4Exp or GLM5-Next MTP artifact")
    width = reader.get_field(architecture + ".embedding_length").contents()
    if reader.get_field("strata.draft_vocab_ids") is not None:
        parser.error("source already has a compact draft head")
    if any(t.name.startswith("blk.0.") for t in reader.tensors):
        parser.error("source must be an MTP-only model")
    vocab = len(reader.get_field("tokenizer.ggml.tokens").contents())
    if not 0 < len(ids) < vocab or np.any(ids < 0) or np.any(ids >= vocab) or len(np.unique(ids)) != len(ids):
        parser.error("IDs must be unique, in range, and smaller than the full vocabulary")
    head = next(t for t in reader.tensors if t.name == "output.weight")
    if head.tensor_type not in (gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.Q4_0) or head.shape.tolist() != [width, vocab]:
        parser.error("expected a full Q8_0/Q4_0 [embedding length, vocabulary] draft head")

    writer = gguf.GGUFWriter(args.output, architecture)
    for field in reader.fields.values():
        if field.name == "general.architecture" or field.name.startswith("GGUF."):
            continue
        value_type = field.types[0]
        subtype = field.types[-1] if value_type == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), value_type, sub_type=subtype)
    writer.add_key_value("strata.draft_vocab_ids", ids.tolist(), gguf.GGUFValueType.ARRAY,
                         sub_type=gguf.GGUFValueType.INT32)
    arrays = []
    for tensor in reader.tensors:
        data = tensor.data[ids] if tensor.name == "output.weight" else tensor.data
        writer.add_tensor_info(tensor.name, data.shape, data.dtype, data.nbytes, tensor.tensor_type)
        arrays.append(data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for data in arrays:
        writer.write_tensor_data(data, tensor_endianess=reader.endianess)
    writer.close()
    del arrays, data  # Release the gathered output head before independent readback.

    check = gguf.GGUFReader(args.output)
    if check.get_field("strata.draft_vocab_ids").contents() != ids.tolist():
        raise ValueError("export verification failed: draft vocabulary IDs differ")
    if len(check.tensors) != len(reader.tensors):
        raise ValueError("export verification failed: tensor count differs")
    for old, new in zip(reader.tensors, check.tensors):
        if old.name != new.name or old.tensor_type != new.tensor_type:
            raise ValueError(f"export verification failed: tensor identity differs for {old.name}")
        if not _equal_tensor_bytes(old.data, new.data, ids if old.name == "output.weight" else None):
            raise ValueError(f"export verification failed: tensor bytes differ for {old.name}")
    if not all(reader.fields[k].contents() == check.fields[k].contents()
               for k in reader.fields if k.startswith("tokenizer.")):
        raise ValueError("export verification failed: tokenizer metadata differs")
    print(f"Exported {len(ids)}/{vocab} exact quantized rows to {args.output}")


if __name__ == "__main__":
    main()
