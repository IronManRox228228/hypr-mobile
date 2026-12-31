"""Edits the public Gemma NPU prefill graph for use by NPU prefill.

Four edits, in this order:

1. Each `odml.rms_norm` composite is replaced by the ops of its own body, so
   that the graph has one subgraph.
2. Each SOFTMAX runs in float32, between a DEQUANTIZE and a QUANTIZE.
3. The KV context is cut from 4096 to 2048 entries: tensor shapes of rank 4,
   and the rank-4 SLICE/RESHAPE constants that name the old size.
4. Each RMS norm input is multiplied by an exact power of two right after
   DEQUANTIZE, so that squares and sums fit in 16-bit floats. This uses
   x / rms(x) == (k*x) / rms(k*x), with epsilon multiplied by k*k.

The input and output are Gemma weights: do not commit or upload them.

Usage: python prepare_graph.py <e2b_prefill.tflite> <out.tflite>
"""

import copy
import sys

from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.tools import flatbuffer_utils
import numpy as np

_CONTEXT = 2048
_RESIZE = {4096: _CONTEXT, 4224: _CONTEXT + 128}


def _add_buffer(model, array):
  buffer = schema.BufferT()
  buffer.data = np.frombuffer(array.tobytes(), np.uint8)
  model.buffers.append(buffer)
  return len(model.buffers) - 1


def _bytes(model, tensor):
  return bytes(bytearray(model.buffers[tensor.buffer].data))


def _code(model, op):
  opcode = model.operatorCodes[op.opcodeIndex]
  return max(opcode.builtinCode, opcode.deprecatedBuiltinCode)


def _reparse(model):
  """Serializes and reads back the model, as separate scripts would."""
  return flatbuffer_utils.read_model_from_bytearray(
      flatbuffer_utils.convert_object_to_bytearray(model))


def inline_norms(model):
  """Replaces each composite op with the body of its decomposition."""
  graph = model.subgraphs[0]
  operators = []
  count = 0
  for op in graph.operators:
    if _code(model, op) != schema.BuiltinOperator.STABLEHLO_COMPOSITE:
      operators.append(op)
      continue
    body = model.subgraphs[op.builtinOptions2.decompositionSubgraphIndex]
    # Maps tensor indices of the body to tensor indices of the main graph.
    mapping = {-1: -1}
    for inner, outer in zip(body.inputs, op.inputs):
      mapping[inner] = outer
    for inner, outer in zip(body.outputs, op.outputs):
      mapping[inner] = outer
    for i, tensor in enumerate(body.tensors):
      if i not in mapping:
        tensor = copy.copy(tensor)
        tensor.name = b"rms%d_" % count + (tensor.name or b"")
        mapping[i] = len(graph.tensors)
        graph.tensors.append(tensor)
    for inner_op in body.operators:
      inner_op = copy.copy(inner_op)
      inner_op.inputs = [mapping[int(x)] for x in inner_op.inputs]
      inner_op.outputs = [mapping[int(x)] for x in inner_op.outputs]
      operators.append(inner_op)
    count += 1
  graph.operators = operators
  model.subgraphs = [graph]

  # Empty the buffers that only the removed subgraphs used.
  used = {t.buffer for t in graph.tensors}
  used |= {x.buffer for x in (model.metadata or [])}
  for i, buffer in enumerate(model.buffers):
    if i not in used:
      buffer.data = None
      buffer.offset = 0
      buffer.size = 0
  print(f"inline: {count} composites, {len(operators)} ops")


def float_softmax(model):
  """Wraps every SOFTMAX so that it computes on float32 tensors."""
  graph = model.subgraphs[0]
  ops = schema.BuiltinOperator
  # The graph's first DEQUANTIZE and QUANTIZE serve as templates.
  dequantize, quantize = [
      next(op for op in graph.operators if _code(model, op) == kind)
      for kind in (ops.DEQUANTIZE, ops.QUANTIZE)
  ]

  def float_copy(index):
    tensor = copy.copy(graph.tensors[index])
    tensor.type = schema.TensorType.FLOAT32
    tensor.quantization = None
    tensor.buffer = 0
    tensor.name = (tensor.name or b"") + b"_f"
    graph.tensors.append(tensor)
    return len(graph.tensors) - 1

  operators = []
  count = 0
  for op in graph.operators:
    if _code(model, op) != ops.SOFTMAX:
      operators.append(op)
      continue
    in_index, out_index = op.inputs[0], op.outputs[0]
    in_float, out_float = float_copy(in_index), float_copy(out_index)
    before = copy.copy(dequantize)
    before.inputs = [in_index]
    before.outputs = [in_float]
    op.inputs = [in_float]
    op.outputs = [out_float]
    after = copy.copy(quantize)
    after.inputs = [out_float]
    after.outputs = [out_index]
    operators += [before, op, after]
    count += 1
  graph.operators = operators
  print(f"softmax: {count} in float32, {len(operators)} ops")


def cut_context(model):
  """Replaces the context sizes in shapes and in rank-4 constants."""
  shapes = constants = 0
  for tensor in model.subgraphs[0].tensors:
    if (tensor.shape is not None and len(tensor.shape) == 4
        and set(map(int, tensor.shape)) & set(_RESIZE)):
      data = model.buffers[tensor.buffer].data
      assert data is None or len(data) == 0, tensor.name
      tensor.shape = [_RESIZE.get(int(d), int(d)) for d in tensor.shape]
      tensor.shapeSignature = None
      shapes += 1
    data = model.buffers[tensor.buffer].data
    # Four int32 values: a rank-4 SLICE or RESHAPE argument.
    if (tensor.type == schema.TensorType.INT32 and data is not None
        and len(data) == 16):
      values = np.frombuffer(_bytes(model, tensor), np.int32)
      if set(values.tolist()) & set(_RESIZE):
        resized = [_RESIZE.get(int(x), int(x)) for x in values]
        tensor.buffer = _add_buffer(model, np.array(resized, np.int32))
        constants += 1
  print(f"context: {shapes} shapes, {constants} constants")


def scale_norms(model):
  """Scales every RMS norm by a power of two that keeps fp16 in range."""
  graph = model.subgraphs[0]
  ops = schema.BuiltinOperator

  producer = {int(t): op for op in graph.operators for t in op.outputs}
  consumers = {}
  for op in graph.operators:
    for t in op.inputs:
      consumers.setdefault(int(t), []).append(op)

  def is_constant(t):
    return model.buffers[graph.tensors[t].buffer].data is not None

  def value(t):
    return np.frombuffer(_bytes(model, graph.tensors[t]), np.float32)

  def constant(like, number, name):
    """Adds a float32 scalar tensor and returns its index."""
    tensor = copy.copy(graph.tensors[like])
    tensor.buffer = _add_buffer(model, np.array([number], np.float32))
    tensor.name = name
    tensor.shape = []
    tensor.shapeSignature = None
    tensor.quantization = None
    tensor.type = schema.TensorType.FLOAT32
    graph.tensors.append(tensor)
    return len(graph.tensors) - 1

  inserted = {}
  factors = []
  # The pattern is DEQUANTIZE -> MUL(x, x) -> SUM -> MUL(1/N) -> ADD(epsilon).
  for op in list(graph.operators):
    if _code(model, op) != ops.SUM:
      continue
    square = producer[int(op.inputs[0])]
    x = int(square.inputs[0])
    assert _code(model, square) == ops.MUL and int(square.inputs[1]) == x
    dequantize = producer[x]
    assert _code(model, dequantize) == ops.DEQUANTIZE
    mean = consumers[int(op.outputs[0])][0]
    add = consumers[int(mean.outputs[0])][0]
    assert _code(model, mean) == ops.MUL and _code(model, add) == ops.ADD

    n = int(graph.tensors[x].shape[-1])
    inverse_n = [int(t) for t in mean.inputs if is_constant(int(t))][0]
    assert abs(float(value(inverse_n).ravel()[0]) * n - 1) < 1e-3
    source = graph.tensors[int(dequantize.inputs[0])]
    k = (60000.0 / n)**0.5 / (float(source.quantization.scale[0]) * 32768)
    k = 2.0**np.floor(np.log2(k))
    factors.append(k)

    epsilon = [int(t) for t in add.inputs if is_constant(int(t))][0]
    eps = float(value(epsilon).ravel()[0])
    scaled = copy.copy(graph.tensors[x])
    scaled.name = (scaled.name or b"") + b"_scaled"
    graph.tensors.append(scaled)
    scaled_index = len(graph.tensors) - 1
    for consumer in consumers[x]:
      consumer.inputs = [
          scaled_index if int(t) == x else t for t in consumer.inputs
      ]
    new_epsilon = constant(epsilon, eps * k * k, b"eps_scaled")
    add.inputs = [new_epsilon if int(t) == epsilon else t for t in add.inputs]
    multiply = copy.copy(mean)
    multiply.inputs = [x, constant(epsilon, k, b"rms_k")]
    multiply.outputs = [scaled_index]
    inserted[id(dequantize)] = multiply

  operators = []
  for op in graph.operators:
    operators.append(op)
    if id(op) in inserted:
      operators.append(inserted[id(op)])
  graph.operators = operators
  print(f"norms: scaled {len(inserted)}, k {min(factors):.3g}.."
        f"{max(factors):.3g}, {len(operators)} ops")


def main(in_path, out_path):
  with open(in_path, "rb") as f:
    model = flatbuffer_utils.read_model_from_bytearray(bytearray(f.read()))
  inline_norms(model)
  model = _reparse(model)
  float_softmax(model)
  model = _reparse(model)
  cut_context(model)
  model = _reparse(model)
  scale_norms(model)
  flatbuffer_utils.write_model(model, out_path)


if __name__ == "__main__":
  if len(sys.argv) != 3:
    sys.exit(__doc__)
  main(sys.argv[1], sys.argv[2])
