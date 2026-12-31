"""Writes the position table used by NPU prefill (rope_2048.bin).

The file holds one int8 row per position 0..2047. Each row is 1536 bytes:
cos (512), sin (512), local_cos (256), local_sin (256). The values are the
outputs of the `prefill_rope_128` signature of the Gemma NPU helper model.

The output is derived from Gemma weights: do not commit or upload it.

Usage: python make_rope.py <helper.tflite> <rope_2048.bin>
"""

import sys

from ai_edge_litert.interpreter import Interpreter
import numpy as np

_CONTEXT = 2048
_BLOCK = 128
_PARTS = (
    ("pos_emb_cos", 512),
    ("pos_emb_sin", 512),
    ("pos_emb_local_cos", 256),
    ("pos_emb_local_sin", 256),
)
_ROW = sum(width for _, width in _PARTS)


def _rows(runner, start):
  """Returns the [128, 1536] rows for positions start..start+127."""
  out = runner(input_pos=np.arange(start, start + _BLOCK, dtype=np.int32))
  parts = []
  for name, width in _PARTS:
    value = out[name]
    assert value.dtype == np.int8 and value.size == _BLOCK * width, name
    parts.append(value.reshape(_BLOCK, width))
  return np.concatenate(parts, axis=1)


def main(helper_path, out_path):
  interpreter = Interpreter(helper_path, num_threads=4)
  runner = interpreter.get_signature_runner("prefill_rope_128")
  table = np.concatenate(
      [_rows(runner, start) for start in range(0, _CONTEXT, _BLOCK)])
  assert table.shape == (_CONTEXT, _ROW)

  # A block that does not start on a multiple of 128 must give the same rows.
  if not np.array_equal(table[700:828], _rows(runner, 700)):
    sys.exit("rows 700..827 differ from a direct helper run")

  table.tofile(out_path)
  print(f"wrote {out_path}: {table.nbytes} bytes; rows 700..827 match")


if __name__ == "__main__":
  if len(sys.argv) != 3:
    sys.exit(__doc__)
  main(sys.argv[1], sys.argv[2])
