# The .aqt container format (v1)

A `.aqt` file is a single, self-describing, mmap-friendly archive holding a
trained Aqueduct model **and its tokenizer**.

## Layout (all little-endian)

```
offset  size  field
0       8     magic "AQUEDUCT"
8       4     version (=1)
12      4     flags (bit0: little-endian)
16      4     n_tensors
20      4     meta_len (padded JSON length)
24      8     data_start (absolute offset of first tensor block)
32      8     total_size (file size)
40      8     aqt_crc (CRC-64/XZ of everything after byte 64)
48      4     header_crc (low 32 bits of CRC-64 over the header with crc fields zeroed)
52      12    zero padding (header is 64B on disk)
64      M     metadata JSON, NUL-padded to 8 bytes
64+M    80*N  tensor directory (see below)
...           tensor data blocks, each 8-byte aligned
```

## Tensor directory entry (80 bytes)

```
0   32  name (NUL-padded)
32  1   qtype: 0=f32, 1=f16, 2=q8_0, 3=i32, 4=i64
33  1   rank (1..4)
34  2   pad
36  16  dim[4] (row-major; unused dims = 1)
52  8   offset (absolute)
60  8   nbytes (stored size)
68  12  crc (CRC-64/XZ of the stored bytes) + pad
```

## Quantization

- `f32` — 4 bytes/value.
- `f16` — IEEE 754 half, round-to-nearest-even.
- `q8_0` — 32 values per block: `[f16 scale][32 × int8]`,
  `value = scale * int8`. ~4.25 bits/value.

## Metadata JSON

Flat object written by Aqueduct; readers scan for `"key": value` pairs:

```json
{"arch": "gpt", "n_layer": 4, "n_head": 4, "n_kv_head": 4,
 "n_embd": 128, "vocab": 512, "block_size": 64,
 "use_swiglu": 0, "use_rmsnorm": 0, "tie_embeddings": 1,
 "rope_theta": 10000.0, "eps": 1e-05,
 "tokenizer": "bpe", "tok_vocab": 512,
 "aqueduct_version": "0.1.0"}
```

Tokenizer tensors: `tok.plen` (f32 lengths), `tok.pieces` (byte blob packed
into f32s), `tok.eot` (special id).

## Integrity

Every tensor carries its own CRC-64/XZ; `aqueduct inspect` verifies them and
reports per-tensor status. The header carries a self-CRC and a whole-file CRC
over the metadata+directory+data region.

## Reading

`aqt_open()` mmaps the file read-only and points tensor views directly into
the mapping (zero-copy for f32). `aqt_read_tensor()` materializes a dense f32
tensor, dequantizing f16/q8_0 on load.
