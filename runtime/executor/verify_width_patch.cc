// Copyright 2026 The ODML Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "runtime/executor/verify_width_patch.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace litert::lm {
namespace {

// The values of the TFLite schema's BuiltinOperator that are handled.
enum Op {
  kAdd = 0,
  kConcatenation = 2,
  kDequantize = 6,
  kFullyConnected = 9,
  kMul = 18,
  kReshape = 22,
  kSoftmax = 25,
  kTanh = 28,
  kTranspose = 39,
  kSub = 41,
  kStridedSlice = 45,
  kCast = 53,
  kMaximum = 55,
  kLess = 58,
  kGreaterEqual = 62,
  kSlice = 65,
  kSin = 66,
  kNotEqual = 72,
  kSum = 74,
  kRsqrt = 76,
  kReduceMax = 82,
  kPack = 83,
  kOneHot = 85,
  kLogicalAnd = 86,
  kUnpack = 88,
  kFill = 94,
  kFloorMod = 95,
  kCos = 108,
  kQuantize = 114,
  kSelectV2 = 123,
  kBatchMatmul = 126,
  kGelu = 150,
  kDynamicUpdateSlice = 151,
  kStablehloComposite = 206,
};

// Reads of a flatbuffer that stay inside it. The first read out of bounds
// clears `ok`, and everything after it reads zeros.
struct Reader {
  const uint8_t* data;
  size_t size;
  bool ok = true;

  template <typename T>
  T Get(size_t at) {
    T value = 0;
    if (at > size || size - at < sizeof(T)) {
      ok = false;
    } else {
      std::memcpy(&value, data + at, sizeof(T));
    }
    return value;
  }

  // The position of field `index` of the table at `table`, or 0.
  size_t Field(size_t table, int index) {
    if (table == 0) return 0;
    const size_t vtable = table - Get<int32_t>(table);
    const size_t at = 4 + 2 * static_cast<size_t>(index);
    if (at >= Get<uint16_t>(vtable)) return 0;
    const uint16_t offset = Get<uint16_t>(vtable + at);
    return offset == 0 ? 0 : table + offset;
  }

  // Follows the offset at `at`.
  size_t Deref(size_t at) { return at == 0 ? 0 : at + Get<uint32_t>(at); }

  size_t Table(size_t table, int index) { return Deref(Field(table, index)); }

  template <typename T>
  T Scalar(size_t table, int index, T fallback = 0) {
    const size_t at = Field(table, index);
    return at == 0 ? fallback : Get<T>(at);
  }

  struct Vector {
    size_t at = 0;
    size_t count = 0;
  };

  Vector VectorField(size_t table, int index, size_t element_size) {
    const size_t start = Table(table, index);
    if (start == 0) return {};
    const size_t count = Get<uint32_t>(start);
    if (count > (size - std::min(size, start + 4)) / element_size) {
      ok = false;
      return {};
    }
    return {start + 4, count};
  }

  std::vector<size_t> Tables(size_t table, int index) {
    const Vector v = VectorField(table, index, 4);
    std::vector<size_t> result;
    for (size_t i = 0; i < v.count; ++i) result.push_back(Deref(v.at + 4 * i));
    return result;
  }

  std::vector<int32_t> Ints(size_t table, int index) {
    const Vector v = VectorField(table, index, 4);
    std::vector<int32_t> result;
    for (size_t i = 0; i < v.count; ++i) {
      result.push_back(Get<int32_t>(v.at + 4 * i));
    }
    return result;
  }

  std::string String(size_t table, int index) {
    const Vector v = VectorField(table, index, 1);
    if (v.at == 0) return "";
    return std::string(reinterpret_cast<const char*>(data + v.at), v.count);
  }
};

// For each axis of a tensor, 0, or for an axis that holds the width how many
// times the width repeats outside it within the axis (8 for the head axis of
// [heads * width]).
using Tags = std::vector<int>;

bool Any(const Tags& tags) {
  return std::any_of(tags.begin(), tags.end(), [](int k) { return k != 0; });
}

struct Tensor {
  std::vector<int32_t> dims;
  size_t shape_at = 0;
  std::vector<int32_t> signature;
  size_t signature_at = 0;
  // The int32 values of a constant, and where they are.
  bool constant = false;
  size_t values_at = 0;
  size_t values = 0;
  Tags tags;
};

class Patcher {
 public:
  Patcher(uint8_t* data, size_t size, int new_width)
      : data_(data), r_{data, size}, new_width_(new_width) {}

  std::string Run();

 private:
  struct Operator {
    int code = 0;
    std::vector<int32_t> inputs;
    std::vector<int32_t> outputs;
    size_t table = 0;
  };

  void Fail(const std::string& message) {
    if (error_.empty()) error_ = message;
  }

  // The new size of an axis of size `dim`.
  int32_t Scaled(int32_t dim) const { return dim / width_ * new_width_; }

  std::vector<int32_t> NewDims(const Tensor& t) const {
    std::vector<int32_t> dims = t.dims;
    for (size_t a = 0; a < dims.size(); ++a) {
      if (t.tags[a] != 0) dims[a] = Scaled(dims[a]);
    }
    return dims;
  }

  // Records that the int32 at `at` has to become `value`. Data that two users
  // share has to end up the same for both.
  void Want(size_t at, int32_t value) {
    auto [it, inserted] = wanted_.emplace(at, value);
    if (!inserted && it->second != value) {
      Fail("two users of one shape or constant need different values");
    }
  }

  void Tag(Tensor& t, size_t axis, int k) {
    if (axis >= t.dims.size() || k <= 0) return;
    if (t.tags[axis] != 0 && t.tags[axis] != k) {
      Fail("the width is in two places of one axis");
      return;
    }
    if (t.dims[axis] % (static_cast<int64_t>(k) * width_) != 0) {
      Fail("an axis of size " + std::to_string(t.dims[axis]) +
           " cannot hold the width");
      return;
    }
    t.tags[axis] = k;
    seen_[t.dims[axis]] = k;
  }

  std::vector<Tags> Process(size_t subgraph, const std::vector<Tags>& inputs,
                            int depth);
  void Apply(std::vector<Tensor>& t, const Operator& op, int depth);

  // Whether the constant begin of the slice `op` along `axis` is at least 0
  // and below `bound`.
  bool StartsBelow(const std::vector<Tensor>& t, const Operator& op,
                   size_t axis, int32_t bound) {
    if (op.inputs.size() < 2 || op.inputs[1] < 0) return false;
    const Tensor& begin = t[op.inputs[1]];
    if (!begin.constant || axis >= begin.values) return false;
    const int32_t value = r_.Get<int32_t>(begin.values_at + 4 * axis);
    return value >= 0 && value < bound;
  }
  void Elementwise(std::vector<Tensor>& t, const Operator& op,
                   size_t num_inputs);
  void Reshape(std::vector<Tensor>& t, const Operator& op);
  // Patches the constant shape or size vector that input `input` of `op` is,
  // so that it says the new sizes of `sized` for `output`. With `sizes`, an
  // element is a size along an axis of the tensor, and -1 stays.
  void PatchShapeVector(std::vector<Tensor>& t, const Operator& op,
                        size_t input, const Tensor& output);

  uint8_t* data_;
  Reader r_;
  const int new_width_;
  int width_ = 0;
  std::vector<size_t> subgraphs_;
  std::vector<size_t> buffers_;
  std::vector<int> codes_;
  // The sizes of the axes found to hold the width, with their tags.
  std::map<int32_t, int> seen_;
  std::map<size_t, int32_t> wanted_;
  std::string error_;
};

void Patcher::PatchShapeVector(std::vector<Tensor>& t, const Operator& op,
                               size_t input, const Tensor& output) {
  const bool changes = Any(output.tags);
  if (input >= op.inputs.size() || op.inputs[input] < 0) {
    return;
  }
  const Tensor& shape = t[op.inputs[input]];
  if (!shape.constant) {
    if (changes) Fail("an op that has to change has no constant shape");
    return;
  }
  if (shape.values != output.dims.size()) {
    if (changes) Fail("a constant shape does not have the rank of its output");
    return;
  }
  const std::vector<int32_t> new_dims = NewDims(output);
  for (size_t a = 0; a < shape.values; ++a) {
    const size_t at = shape.values_at + 4 * a;
    const int32_t value = r_.Get<int32_t>(at);
    if (output.tags[a] == 0 || value == -1) {
      Want(at, value);
    } else if (value == output.dims[a]) {
      Want(at, new_dims[a]);
    } else {
      Fail("a constant shape does not say the size of the width axis");
    }
  }
}

void Patcher::Elementwise(std::vector<Tensor>& t, const Operator& op,
                          size_t num_inputs) {
  for (int32_t o : op.outputs) {
    Tensor& out = t[o];
    const size_t rank = out.dims.size();
    for (size_t i = 0; i < std::min(num_inputs, op.inputs.size()); ++i) {
      if (op.inputs[i] < 0) continue;
      const Tensor& in = t[op.inputs[i]];
      for (size_t from_end = 1; from_end <= in.dims.size(); ++from_end) {
        const size_t a = in.dims.size() - from_end;
        if (in.tags[a] == 0) continue;
        if (from_end > rank || out.dims[rank - from_end] != in.dims[a]) {
          // An update that covers less of an axis than its operand.
          if (op.code == kDynamicUpdateSlice && i == 1) continue;
          Fail("op " + std::to_string(op.code) +
               " does not keep the width axis of its input");
          continue;
        }
        Tag(out, rank - from_end, in.tags[a]);
      }
    }
    // Every input that spans an axis of the width has to hold the width there.
    for (size_t i = 0; i < std::min(num_inputs, op.inputs.size()); ++i) {
      if (op.inputs[i] < 0) continue;
      const Tensor& in = t[op.inputs[i]];
      if (in.constant) continue;
      for (size_t from_end = 1; from_end <= std::min(rank, in.dims.size());
           ++from_end) {
        const size_t a = in.dims.size() - from_end;
        if (out.tags[rank - from_end] != 0 && in.tags[a] == 0 &&
            in.dims[a] == out.dims[rank - from_end]) {
          Fail("op " + std::to_string(op.code) +
               " joins an axis of the width with one that is not");
        }
      }
    }
  }
}

void Patcher::Reshape(std::vector<Tensor>& t, const Operator& op) {
  if (op.inputs.empty() || op.outputs.empty() || op.inputs[0] < 0) return;
  const Tensor& in = t[op.inputs[0]];
  Tensor& out = t[op.outputs[0]];
  int64_t before = 1;
  for (size_t a = 0; a < in.dims.size(); ++a) {
    if (in.tags[a] != 0) {
      // How often the width repeats outside of this occurrence of it.
      const int64_t outside = before * in.tags[a];
      int64_t prefix = 1;
      bool found = false;
      for (size_t b = 0; b < out.dims.size() && !found; ++b) {
        if (prefix != 0 && outside % prefix == 0) {
          const int64_t k = outside / prefix;
          if (out.dims[b] % (k * width_) == 0) {
            Tag(out, b, static_cast<int>(k));
            found = true;
          }
        }
        prefix *= out.dims[b];
      }
      if (!found) Fail("a reshape splits the width");
    }
    before *= in.dims[a];
  }
  int64_t old_in = 1, new_in = 1, old_out = 1, new_out = 1;
  for (int32_t d : in.dims) old_in *= d;
  for (int32_t d : NewDims(in)) new_in *= d;
  for (int32_t d : out.dims) old_out *= d;
  for (int32_t d : NewDims(out)) new_out *= d;
  if (old_in * new_out != old_out * new_in) {
    Fail("a reshape would change the number of elements");
  }
  PatchShapeVector(t, op, 1, out);
  // The same shape may also be in the options of the op.
  const size_t options = r_.Table(op.table, 4);
  if (r_.Scalar<uint8_t>(op.table, 3) != 0 && options != 0) {
    const Reader::Vector shape = r_.VectorField(options, 0, 4);
    if (shape.at != 0 && shape.count == out.dims.size()) {
      const std::vector<int32_t> new_dims = NewDims(out);
      for (size_t a = 0; a < shape.count; ++a) {
        const int32_t value = r_.Get<int32_t>(shape.at + 4 * a);
        Want(shape.at + 4 * a,
             out.tags[a] != 0 && value == out.dims[a] ? new_dims[a] : value);
      }
    }
  }
}

void Patcher::Apply(std::vector<Tensor>& t, const Operator& op, int depth) {
  bool tagged_input = false;
  for (int32_t i : op.inputs) {
    if (i >= 0 && Any(t[i].tags)) tagged_input = true;
  }
  switch (op.code) {
    case kReshape:
      Reshape(t, op);
      return;
    case kStablehloComposite: {
      const size_t options = r_.Table(op.table, 12);
      const int32_t sub = r_.Scalar<int32_t>(options, 1, -1);
      if (options == 0 || sub < 0 ||
          sub >= static_cast<int32_t>(subgraphs_.size())) {
        if (tagged_input) Fail("a composite op has no decomposition");
        return;
      }
      std::vector<Tags> tags;
      for (int32_t i : op.inputs) {
        tags.push_back(i >= 0 ? t[i].tags : Tags());
      }
      const std::vector<Tags> out = Process(subgraphs_[sub], tags, depth + 1);
      for (size_t i = 0; i < std::min(out.size(), op.outputs.size()); ++i) {
        Tensor& o = t[op.outputs[i]];
        for (size_t a = 0; a < std::min(out[i].size(), o.dims.size()); ++a) {
          if (out[i][a] != 0) Tag(o, a, out[i][a]);
        }
      }
      return;
    }
    case kFill: {
      // The shape is a constant, so the axes of the width are told by their
      // size.
      if (op.outputs.empty()) return;
      Tensor& out = t[op.outputs[0]];
      for (size_t a = 1; a < out.dims.size(); ++a) {
        const auto it = seen_.find(out.dims[a]);
        if (it != seen_.end()) Tag(out, a, it->second);
      }
      PatchShapeVector(t, op, 0, out);
      return;
    }
    case kSlice: {
      if (op.inputs.empty() || op.outputs.empty()) return;
      const Tensor& in = t[op.inputs[0]];
      Tensor& out = t[op.outputs[0]];
      for (size_t a = 0; a < std::min(in.dims.size(), out.dims.size()); ++a) {
        if (in.tags[a] == 0) continue;
        if (in.dims[a] == out.dims[a]) {
          Tag(out, a, in.tags[a]);
          continue;
        }
        // A part of the rows, such as the first one, stays what it is if the
        // narrow pass has those rows too.
        if (!StartsBelow(t, op, a, Scaled(in.dims[a]) - out.dims[a] + 1)) {
          Fail("a slice cuts the width axis");
        }
      }
      PatchShapeVector(t, op, 2, out);
      return;
    }
    default:
      break;
  }
  if (!tagged_input) return;
  if (op.outputs.empty() || op.inputs.empty() || op.inputs[0] < 0) {
    Fail("op " + std::to_string(op.code) + " has no input or output");
    return;
  }
  const Tensor& in = t[op.inputs[0]];
  switch (op.code) {
    case kAdd:
    case kSub:
    case kMul:
    case kMaximum:
    case kFloorMod:
    case kSelectV2:
    case kNotEqual:
    case kGreaterEqual:
    case kLess:
    case kLogicalAnd:
    case kCast:
    case kQuantize:
    case kDequantize:
    case kGelu:
    case kTanh:
    case kSin:
    case kCos:
    case kRsqrt:
    case kSoftmax:
    case kConcatenation:
      Elementwise(t, op, op.inputs.size());
      return;
    case kFullyConnected:
      Elementwise(t, op, 1);
      return;
    case kDynamicUpdateSlice:
      Elementwise(t, op, 2);
      return;
    case kTranspose: {
      Tensor& out = t[op.outputs[0]];
      if (op.inputs.size() < 2 || op.inputs[1] < 0 ||
          !t[op.inputs[1]].constant ||
          t[op.inputs[1]].values != out.dims.size() ||
          in.dims.size() != out.dims.size()) {
        Fail("a transpose has no constant permutation");
        return;
      }
      for (size_t a = 0; a < out.dims.size(); ++a) {
        const int32_t from = r_.Get<int32_t>(t[op.inputs[1]].values_at + 4 * a);
        if (from < 0 || from >= static_cast<int32_t>(in.dims.size())) {
          Fail("a transpose has a bad permutation");
          return;
        }
        if (in.tags[from] != 0) Tag(out, a, in.tags[from]);
      }
      return;
    }
    case kSum:
    case kReduceMax: {
      Tensor& out = t[op.outputs[0]];
      if (op.inputs.size() < 2 || op.inputs[1] < 0 ||
          !t[op.inputs[1]].constant) {
        Fail("a reduction has no constant axes");
        return;
      }
      std::vector<bool> reduced(in.dims.size(), false);
      for (size_t i = 0; i < t[op.inputs[1]].values; ++i) {
        int32_t axis = r_.Get<int32_t>(t[op.inputs[1]].values_at + 4 * i);
        if (axis < 0) axis += static_cast<int32_t>(in.dims.size());
        if (axis >= 0 && axis < static_cast<int32_t>(in.dims.size())) {
          reduced[axis] = true;
        }
      }
      const size_t options = r_.Table(op.table, 4);
      const bool keep = options != 0 && r_.Scalar<uint8_t>(options, 0) != 0;
      size_t b = 0;
      for (size_t a = 0; a < in.dims.size(); ++a) {
        if (reduced[a]) {
          if (in.tags[a] != 0) Fail("a reduction over the width");
          if (keep) ++b;
          continue;
        }
        if (in.tags[a] != 0) Tag(out, b, in.tags[a]);
        ++b;
      }
      return;
    }
    case kStridedSlice: {
      Tensor& out = t[op.outputs[0]];
      const size_t options = r_.Table(op.table, 4);
      const int32_t end_mask = r_.Scalar<int32_t>(options, 1);
      const int32_t ellipsis = r_.Scalar<int32_t>(options, 2);
      const int32_t new_axis = r_.Scalar<int32_t>(options, 3);
      const int32_t shrink = r_.Scalar<int32_t>(options, 4);
      if (ellipsis != 0 || new_axis != 0) {
        Fail("a strided slice with an ellipsis or a new axis");
        return;
      }
      size_t b = 0;
      for (size_t a = 0; a < in.dims.size(); ++a) {
        if (shrink & (1 << a)) {
          // One row, which the narrow pass has to have too.
          if (in.tags[a] != 0 && !StartsBelow(t, op, a, Scaled(in.dims[a]))) {
            Fail("a strided slice takes a row that the narrow pass lacks");
          }
          continue;
        }
        if (in.tags[a] != 0) {
          if (b >= out.dims.size() || out.dims[b] != in.dims[a]) {
            Fail("a strided slice cuts the width axis");
          } else {
            Tag(out, b, in.tags[a]);
          }
          if (!(end_mask & (1 << a))) {
            Fail("a strided slice ends the width axis at a fixed size");
          }
        }
        ++b;
      }
      return;
    }
    case kPack:
    case kUnpack: {
      const size_t options = r_.Table(op.table, 4);
      int32_t axis = r_.Scalar<int32_t>(options, 1);
      if (op.code == kPack) {
        Tensor& out = t[op.outputs[0]];
        if (axis < 0) axis += static_cast<int32_t>(out.dims.size());
        for (int32_t i : op.inputs) {
          const Tensor& from = t[i];
          for (size_t a = 0; a < from.dims.size(); ++a) {
            if (from.tags[a] != 0) {
              Tag(out, a < static_cast<size_t>(axis) ? a : a + 1, from.tags[a]);
            }
          }
        }
        return;
      }
      if (axis < 0) axis += static_cast<int32_t>(in.dims.size());
      for (int32_t o : op.outputs) {
        for (size_t a = 0; a < in.dims.size(); ++a) {
          if (in.tags[a] == 0) continue;
          if (a == static_cast<size_t>(axis)) {
            Fail("the width is unpacked");
            continue;
          }
          Tag(t[o], a < static_cast<size_t>(axis) ? a : a - 1, in.tags[a]);
        }
      }
      return;
    }
    case kOneHot: {
      // The depth is a new last axis.
      Tensor& out = t[op.outputs[0]];
      if (out.dims.size() != in.dims.size() + 1 ||
          !std::equal(in.dims.begin(), in.dims.end(), out.dims.begin())) {
        Fail("a one-hot along an axis other than the last");
        return;
      }
      for (size_t a = 0; a < in.dims.size(); ++a) {
        if (in.tags[a] != 0) Tag(out, a, in.tags[a]);
      }
      return;
    }
    case kBatchMatmul: {
      Tensor& out = t[op.outputs[0]];
      if (op.inputs.size() < 2 || op.inputs[1] < 0) {
        Fail("a matrix product has one input");
        return;
      }
      const Tensor& rhs = t[op.inputs[1]];
      const size_t rank = out.dims.size();
      if (rank < 2 || in.dims.size() < 2 || rhs.dims.size() < 2) {
        Fail("a matrix product of vectors");
        return;
      }
      const size_t options = r_.Table(op.table, 4);
      const bool adj_x = options != 0 && r_.Scalar<uint8_t>(options, 0) != 0;
      const bool adj_y = options != 0 && r_.Scalar<uint8_t>(options, 1) != 0;
      const size_t row = in.dims.size() - (adj_x ? 1 : 2);
      const size_t col = rhs.dims.size() - (adj_y ? 2 : 1);
      const size_t inner_x = in.dims.size() - (adj_x ? 2 : 1);
      const size_t inner_y = rhs.dims.size() - (adj_y ? 1 : 2);
      if (in.tags[row] != 0) Tag(out, rank - 2, in.tags[row]);
      if (rhs.tags[col] != 0) Tag(out, rank - 1, rhs.tags[col]);
      if ((in.tags[inner_x] != 0) != (rhs.tags[inner_y] != 0)) {
        Fail("a matrix product sums over the width on one side only");
      }
      for (const Tensor* side : {&in, &rhs}) {
        for (size_t from_end = 3; from_end <= std::min(rank, side->dims.size());
             ++from_end) {
          const size_t a = side->dims.size() - from_end;
          if (side->tags[a] != 0) Tag(out, rank - from_end, side->tags[a]);
        }
      }
      return;
    }
    default:
      Fail("op " + std::to_string(op.code) + " reads the width and is unknown");
  }
}

std::vector<Tags> Patcher::Process(size_t subgraph,
                                   const std::vector<Tags>& inputs,
                                   int depth) {
  if (depth > 4) {
    Fail("composite ops nest too deeply");
    return {};
  }
  std::vector<Tensor> t;
  for (size_t table : r_.Tables(subgraph, 0)) {
    Tensor tensor;
    const Reader::Vector shape = r_.VectorField(table, 0, 4);
    tensor.shape_at = shape.at;
    tensor.dims = r_.Ints(table, 0);
    tensor.tags.assign(tensor.dims.size(), 0);
    const Reader::Vector signature = r_.VectorField(table, 7, 4);
    tensor.signature_at = signature.at;
    tensor.signature = r_.Ints(table, 7);
    const uint32_t buffer = r_.Scalar<uint32_t>(table, 2);
    if (buffer != 0 && buffer < buffers_.size()) {
      const Reader::Vector bytes = r_.VectorField(buffers_[buffer], 0, 1);
      uint64_t at = bytes.at;
      uint64_t length = bytes.count;
      if (length == 0) {
        at = r_.Scalar<uint64_t>(buffers_[buffer], 1);
        length = r_.Scalar<uint64_t>(buffers_[buffer], 2);
        if (at <= 1 || at > r_.size || length > r_.size - at) length = 0;
      }
      if (length != 0) {
        tensor.constant = true;
        // TensorType INT32.
        if (r_.Scalar<int8_t>(table, 1) == 2) {
          tensor.values_at = at;
          tensor.values = length / 4;
        }
      }
    }
    t.push_back(std::move(tensor));
  }

  const int32_t count = static_cast<int32_t>(t.size());
  auto valid = [count](const std::vector<int32_t>& indices) {
    return std::all_of(indices.begin(), indices.end(),
                       [count](int32_t i) { return i >= -1 && i < count; });
  };
  const std::vector<int32_t> graph_inputs = r_.Ints(subgraph, 1);
  const std::vector<int32_t> graph_outputs = r_.Ints(subgraph, 2);
  if (!valid(graph_inputs) || !valid(graph_outputs)) {
    Fail("the model is malformed");
    return {};
  }
  for (size_t i = 0; i < std::min(inputs.size(), graph_inputs.size()); ++i) {
    if (graph_inputs[i] < 0) continue;
    Tensor& in = t[graph_inputs[i]];
    for (size_t a = 0; a < std::min(inputs[i].size(), in.dims.size()); ++a) {
      if (inputs[i][a] != 0) Tag(in, a, inputs[i][a]);
    }
  }

  int index = -1;
  for (size_t table : r_.Tables(subgraph, 3)) {
    ++index;
    Operator op;
    const uint32_t code = r_.Scalar<uint32_t>(table, 0);
    if (code >= codes_.size()) {
      Fail("the model is malformed");
      break;
    }
    op.code = codes_[code];
    op.inputs = r_.Ints(table, 1);
    op.outputs = r_.Ints(table, 2);
    op.table = table;
    if (!valid(op.inputs) || !valid(op.outputs) ||
        std::any_of(op.outputs.begin(), op.outputs.end(),
                    [](int32_t i) { return i < 0; })) {
      Fail("the model is malformed");
      break;
    }
    const bool failed = !error_.empty();
    Apply(t, op, depth);
    if (!failed && !error_.empty()) {
      error_ += " (op " + std::to_string(index) + " of " +
                (depth == 0 ? "verify" : "a composite") + ")";
    }
    if (!error_.empty() || !r_.ok) break;
  }

  for (const Tensor& tensor : t) {
    const std::vector<int32_t> dims = NewDims(tensor);
    for (size_t a = 0; a < dims.size(); ++a) {
      Want(tensor.shape_at + 4 * a, dims[a]);
    }
    if (tensor.signature.size() == tensor.dims.size()) {
      for (size_t a = 0; a < dims.size(); ++a) {
        Want(tensor.signature_at + 4 * a,
             tensor.tags[a] != 0 && tensor.signature[a] == tensor.dims[a]
                 ? dims[a]
                 : tensor.signature[a]);
      }
    }
  }

  std::vector<Tags> result;
  for (int32_t o : graph_outputs) {
    result.push_back(o >= 0 ? t[o].tags : Tags());
  }
  return result;
}

std::string Patcher::Run() {
  // The root table.
  const size_t model = r_.Get<uint32_t>(0);
  if (r_.size < 8 || std::memcmp(data_ + 4, "TFL3", 4) != 0) {
    return "the data is not a TFLite model";
  }
  for (size_t code : r_.Tables(model, 1)) {
    codes_.push_back(std::max<int>(r_.Scalar<int8_t>(code, 0),
                                   r_.Scalar<int32_t>(code, 3)));
  }
  subgraphs_ = r_.Tables(model, 2);
  buffers_ = r_.Tables(model, 4);

  // The signature, and the tags of its inputs.
  for (size_t signature : r_.Tables(model, 7)) {
    if (r_.String(signature, 2) != "verify") continue;
    const uint32_t index = r_.Scalar<uint32_t>(signature, 4);
    if (index >= subgraphs_.size()) return "the model is malformed";
    const size_t subgraph = subgraphs_[index];
    const std::vector<size_t> tensors = r_.Tables(subgraph, 0);
    const std::vector<int32_t> graph_inputs = r_.Ints(subgraph, 1);
    std::map<int32_t, std::string> names;
    for (size_t map : r_.Tables(signature, 0)) {
      names[r_.Scalar<uint32_t>(map, 1)] = r_.String(map, 0);
    }
    auto dims_of = [&](int32_t tensor) {
      return tensor >= 0 && tensor < static_cast<int32_t>(tensors.size())
                 ? r_.Ints(tensors[tensor], 0)
                 : std::vector<int32_t>();
    };
    for (const auto& [tensor, name] : names) {
      if (name.find("input_pos") != std::string::npos) {
        const auto dims = dims_of(tensor);
        if (dims.size() == 1) width_ = dims[0];
      }
    }
    if (width_ < 2 || new_width_ < 1 || new_width_ >= width_ ||
        width_ % new_width_ != 0) {
      return "verify has no positions input of a width that " +
             std::to_string(new_width_) + " divides";
    }
    std::vector<Tags> tags;
    for (int32_t tensor : graph_inputs) {
      const std::string& name = names[tensor];
      const auto dims = dims_of(tensor);
      Tags t(dims.size(), 0);
      int axis = -1;
      if (name.find("input_pos") != std::string::npos) {
        axis = 0;
      } else if (name.find("embeddings") != std::string::npos ||
                 name == "input_ids" || name == "tokens") {
        axis = 1;
      } else if (name.find("mask") != std::string::npos) {
        axis = 2;
      }
      if (axis >= 0) {
        if (axis >= static_cast<int>(dims.size()) || dims[axis] != width_) {
          return "the input " + name + " of verify does not have the width";
        }
        t[axis] = 1;
      }
      tags.push_back(std::move(t));
    }
    const std::vector<Tags> outputs = Process(subgraph, tags, 0);
    const std::vector<int32_t> graph_outputs = r_.Ints(subgraph, 2);
    for (size_t i = 0; i < std::min(outputs.size(), graph_outputs.size());
         ++i) {
      const std::string& name = names[graph_outputs[i]];
      const bool per_row = name.find("logits") != std::string::npos ||
                           name.find("activations") != std::string::npos;
      if (per_row && !Any(outputs[i])) {
        Fail("the output " + name + " did not get the width");
      }
    }
    if (!r_.ok) return "the model is malformed";
    if (!error_.empty()) return error_;
    for (const auto& [at, value] : wanted_) {
      if (at == 0 || at > r_.size - 4) return "the model is malformed";
      std::memcpy(data_ + at, &value, sizeof(value));
    }
    return "";
  }
  return "the model has no verify signature";
}

}  // namespace

std::string PatchVerifyWidth(uint8_t* data, size_t size, int new_width) {
  return Patcher(data, size, new_width).Run();
}

}  // namespace litert::lm
