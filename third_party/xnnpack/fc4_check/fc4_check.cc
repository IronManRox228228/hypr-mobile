// Checks third_party/xnnpack/fc4.patch through XNNPACK's operator interface.
//
//   fc4_check original|patched
//
// Run it once against XNNPACK without the patch and once with it, on an arm64
// machine with dot product and with i8mm switched off at build time, which is
// what a Cortex-A78 runs.
//
// Each run checks that a batch of N rows gives the same bytes as N batches of
// one row, and that the kernel chosen at reshape time has the expected number
// of rows. It prints what must not differ between the two runs: output hashes,
// weight cache fingerprints, cache seeds and packed weight hashes. Only the
// lines that start with "rows" may differ.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <pthreadpool.h>

#include "include/experimental.h"
#include "include/xnnpack.h"
#include "src/xnnpack/operator.h"

namespace {

enum class Kind { kQs8Qc2w, kQs8Qc4w, kQd8Qc2w, kQd8Qc2wInline };

constexpr size_t kMaxBatch = 12;

void Check(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what.c_str());
    std::exit(1);
  }
}

uint64_t Hash(const void* data, size_t size) {
  const uint8_t* bytes = static_cast<const uint8_t*>(data);
  uint64_t hash = UINT64_C(0xcbf29ce484222325);
  for (size_t i = 0; i < size; ++i) {
    hash = (hash ^ bytes[i]) * UINT64_C(0x100000001b3);
  }
  return hash;
}

uint32_t Random() {
  static uint32_t state = 2463534242u;
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

// A weights cache that records what the operator stores in it.
struct RecordingCache {
  std::vector<uint8_t> buffer;
  std::string label;
};

size_t LookUp(void*, const xnn_weights_cache_look_up_key*) { return SIZE_MAX; }

void* ReserveSpace(void* context, size_t n) {
  RecordingCache* cache = static_cast<RecordingCache*>(context);
  cache->buffer.assign(n + 64, 0);
  return cache->buffer.data();
}

size_t Insert(void* context, const xnn_weights_cache_look_up_key* key,
              void* ptr, size_t size) {
  RecordingCache* cache = static_cast<RecordingCache*>(context);
  std::printf("pack %s seed %08x size %zu hash %016llx\n",
              cache->label.c_str(), key->seed, size,
              static_cast<unsigned long long>(Hash(ptr, size)));
  return 0;
}

bool IsFinalized(void*) { return true; }

void* OffsetToAddr(void* context, size_t offset) {
  return static_cast<RecordingCache*>(context)->buffer.data() + offset;
}

struct Case {
  Kind kind;
  size_t input_channels;
  size_t output_channels;
};

const char* Name(Kind kind) {
  switch (kind) {
    case Kind::kQs8Qc2w:
      return "qs8_qc2w";
    case Kind::kQs8Qc4w:
      return "qs8_qc4w";
    case Kind::kQd8Qc2w:
      return "qd8_f32_qc2w";
    case Kind::kQd8Qc2wInline:
      return "qd8_f32_qc2w_inline";
  }
  return "";
}

// The rows of the kernel that a reshape to `batch` rows must choose.
size_t ExpectedRows(Kind kind, size_t batch, bool patched) {
  const size_t full = kind == Kind::kQs8Qc4w ? 5 : 8;
  if (batch == 1) return 1;
  if (patched && batch == 2) return 2;
  if (patched && batch <= 4) return 4;
  return full;
}

size_t ChosenRows(const xnn_operator* op, bool inline_packing) {
  // Inline packing is one compute over the batch, tiled by the kernel's rows.
  if (inline_packing && op->num_compute_invocations == 1) {
    return op->compute[0].tile[0];
  }
  return op->compute[op->num_compute_invocations - 1].tile[1];
}

void Run(const Case& c, pthreadpool_t threadpool, size_t threads,
         bool patched) {
  const size_t ic = c.input_channels;
  const size_t oc = c.output_channels;
  const bool is_float = c.kind == Kind::kQd8Qc2w ||
                        c.kind == Kind::kQd8Qc2wInline;
  const bool inline_packing = c.kind == Kind::kQd8Qc2wInline;
  const size_t output_element = is_float ? sizeof(float) : sizeof(int8_t);

  const std::string label = std::string(Name(c.kind)) + " " +
                            std::to_string(ic) + "x" + std::to_string(oc) +
                            " threads " + std::to_string(threads);

  std::vector<uint8_t> weights(ic * oc + XNN_EXTRA_BYTES);
  for (uint8_t& w : weights) w = static_cast<uint8_t>(Random());
  std::vector<float> kernel_scale(oc), kernel_zero(oc, 1.5f), float_bias(oc);
  std::vector<int32_t> bias(oc);
  for (size_t i = 0; i < oc; ++i) {
    kernel_scale[i] = 0.001f * (1 + Random() % 100);
    bias[i] = static_cast<int32_t>(Random() % 2001) - 1000;
    float_bias[i] = 0.01f * bias[i];
  }

  RecordingCache recording;
  recording.label = label;
  xnn_weights_cache_provider cache = {};
  cache.context = &recording;
  cache.look_up = LookUp;
  cache.reserve_space = ReserveSpace;
  cache.look_up_or_insert = Insert;
  cache.is_finalized = IsFinalized;
  cache.offset_to_addr = OffsetToAddr;

  xnn_operator_t op = nullptr;
  xnn_status status = xnn_status_invalid_parameter;
  switch (c.kind) {
    case Kind::kQs8Qc2w:
      status = xnn_create_fully_connected_nc_qs8_qc2w(
          ic, oc, ic, oc, /*input_zero_point=*/3, /*input_scale=*/0.02f,
          kernel_scale.data(), weights.data(), bias.data(),
          /*output_zero_point=*/-2, /*output_scale=*/0.5f, -128, 127,
          /*flags=*/0, &cache, &op);
      break;
    case Kind::kQs8Qc4w:
      status = xnn_create_fully_connected_nc_qs8_qc4w(
          ic, oc, ic, oc, /*input_zero_point=*/3, /*input_scale=*/0.02f,
          /*kernel_zero_point=*/0, kernel_scale.data(), weights.data(),
          bias.data(), /*output_zero_point=*/-2, /*output_scale=*/0.5f, -128,
          127, /*flags=*/0, &cache, &op);
      break;
    case Kind::kQd8Qc2w:
    case Kind::kQd8Qc2wInline:
      status = xnn_create_fully_connected_nc_qd8_f32_qc2w(
          ic, oc, ic, oc, kernel_zero.data(), kernel_scale.data(),
          weights.data(), float_bias.data(), -1e30f, 1e30f,
          inline_packing ? XNN_FLAG_INLINE_LHS_PACKING : 0, &cache, &op);
      break;
  }
  Check(status == xnn_status_success, label + ": create");

  // Rows of input. The quantized forms also need a row sum and quantization
  // parameters for each row, followed by the padding XNNPACK asks for.
  std::vector<int8_t> quantized(kMaxBatch * ic + XNN_EXTRA_BYTES);
  std::vector<float> floats(kMaxBatch * ic + XNN_EXTRA_BYTES);
  for (int8_t& x : quantized) x = static_cast<int8_t>(Random());
  for (float& x : floats) x = 0.01f * (static_cast<int>(Random() % 601) - 300);

  auto run = [&](size_t first_row, size_t batch, std::vector<uint8_t>* out) {
    std::vector<xnn_quantization_params> params(batch +
                                                XNN_EXTRA_QUANTIZATION_PARAMS);
    std::vector<float> row_sum(batch + XNN_EXTRA_QUANTIZATION_PARAMS);
    for (size_t i = 0; i < params.size(); ++i) {
      const size_t row = first_row + (i < batch ? i : batch - 1);
      params[i].zero_point = static_cast<int32_t>(row) - 4;
      params[i].scale = 0.01f * (row + 1);
      int32_t sum = 0;
      for (size_t k = 0; k < ic; ++k) sum += quantized[row * ic + k];
      row_sum[i] = static_cast<float>(sum);
    }

    size_t workspace_size = 0;
    xnn_status reshaped = xnn_status_invalid_parameter;
    switch (c.kind) {
      case Kind::kQs8Qc2w:
        reshaped = xnn_reshape_fully_connected_nc_qs8_qc2w(op, batch,
                                                           threadpool);
        break;
      case Kind::kQs8Qc4w:
        reshaped = xnn_reshape_fully_connected_nc_qs8_qc4w(op, batch,
                                                           threadpool);
        break;
      case Kind::kQd8Qc2w:
      case Kind::kQd8Qc2wInline:
        reshaped = xnn_reshape_fully_connected_nc_qd8_f32_qc2w(
            op, batch, &workspace_size, threadpool);
        break;
    }
    Check(reshaped == xnn_status_success, label + ": reshape");
    std::vector<uint64_t> workspace(workspace_size / 8 + XNN_EXTRA_BYTES);

    // Filled, so that a write past the last row shows.
    out->assign((batch + 1) * oc * output_element, 0xA5);
    xnn_status set_up = xnn_status_invalid_parameter;
    const int8_t* input = quantized.data() + first_row * ic;
    switch (c.kind) {
      case Kind::kQs8Qc2w:
        set_up = xnn_setup_fully_connected_nc_qs8_qc2w(
            op, input, reinterpret_cast<int8_t*>(out->data()));
        break;
      case Kind::kQs8Qc4w:
        set_up = xnn_setup_fully_connected_nc_qs8_qc4w(
            op, input, reinterpret_cast<int8_t*>(out->data()));
        break;
      case Kind::kQd8Qc2w:
        set_up = xnn_setup_fully_connected_nc_qd8_f32_qc2w(
            op, input, reinterpret_cast<float*>(out->data()), workspace.data(),
            row_sum.data(), params.data());
        break;
      case Kind::kQd8Qc2wInline:
        set_up = xnn_setup_fully_connected_nc_qd8_f32_qc2w(
            op, reinterpret_cast<const int8_t*>(floats.data() + first_row * ic),
            reinterpret_cast<float*>(out->data()), workspace.data(), nullptr,
            nullptr);
        break;
    }
    Check(set_up == xnn_status_success, label + ": setup");
    Check(xnn_run_operator(op, threadpool) == xnn_status_success,
          label + ": run");
  };

  std::vector<uint8_t> single[kMaxBatch];
  for (size_t row = 0; row < kMaxBatch; ++row) run(row, 1, &single[row]);

  // Largest first and then down, so a reshape also shrinks the kernel.
  for (size_t batch : {12, 9, 8, 7, 6, 5, 4, 3, 2, 1, 4, 8, 4}) {
    std::vector<uint8_t> out;
    run(0, batch, &out);
    const std::string where = label + " batch " + std::to_string(batch);
    const size_t rows = ChosenRows(op, inline_packing);
    std::printf("rows %s: %zu\n", where.c_str(), rows);
    Check(rows == ExpectedRows(c.kind, batch, patched),
          where + ": unexpected kernel rows");
    const size_t row_bytes = oc * output_element;
    for (size_t row = 0; row < batch; ++row) {
      Check(std::memcmp(out.data() + row * row_bytes, single[row].data(),
                        row_bytes) == 0,
            where + ": row " + std::to_string(row) + " differs");
    }
    for (size_t i = batch * row_bytes; i < out.size(); ++i) {
      Check(out[i] == 0xA5, where + ": wrote past the last row");
    }
    std::printf("out %s hash %016llx\n", where.c_str(),
                static_cast<unsigned long long>(
                    Hash(out.data(), batch * row_bytes)));
  }

  Check(xnn_delete_operator(op) == xnn_status_success, label + ": delete");
}

}  // namespace

int main(int argc, char** argv) {
  Check(argc == 2 && (std::strcmp(argv[1], "original") == 0 ||
                      std::strcmp(argv[1], "patched") == 0),
        "usage: fc4_check original|patched");
  const bool patched = std::strcmp(argv[1], "patched") == 0;
  Check(xnn_initialize(nullptr) == xnn_status_success, "initialize");

  for (xnn_fingerprint_id id :
       {xnn_fingerprint_id_fully_connected_nc_qs8_qs8_qc2w,
        xnn_fingerprint_id_fully_connected_nc_qs8_qs8_qc4w,
        xnn_fingerprint_id_fully_connected_nc_qd8_f32_qc2w}) {
    // Checking against 0 makes XNNPACK compute the fingerprint.
    xnn_check_fingerprint({static_cast<uint32_t>(id), 0});
    const xnn_fingerprint* fingerprint = xnn_get_fingerprint(id);
    Check(fingerprint != nullptr, "fingerprint");
    std::printf("fingerprint %08x value %08x\n", fingerprint->id,
                fingerprint->value);
  }

  const Case cases[] = {
      {Kind::kQs8Qc2w, 1536, 40},       {Kind::kQs8Qc2w, 48, 1001},
      {Kind::kQs8Qc4w, 1536, 40},       {Kind::kQs8Qc4w, 33, 1001},
      {Kind::kQd8Qc2w, 1536, 40},       {Kind::kQd8Qc2w, 48, 1001},
      {Kind::kQd8Qc2wInline, 1536, 40}, {Kind::kQd8Qc2wInline, 1536, 20000},
  };
  for (size_t threads : {1, 4}) {
    pthreadpool_t threadpool = pthreadpool_create(threads);
    Check(threadpool != nullptr, "threadpool");
    for (const Case& c : cases) Run(c, threadpool, threads, patched);
    pthreadpool_destroy(threadpool);
  }
  std::printf("all checks passed (%s)\n", argv[1]);
  return 0;
}
