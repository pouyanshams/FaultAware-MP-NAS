#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <vector>

#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/conv.h"
#include "tensorflow/lite/micro/kernels/fully_connected.h"
#include "tensorflow/lite/micro/kernels/quantize.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#if TFLITE_SINGLE_ROUNDING
#error "TinyFault requires double rounding"
#endif

namespace {

bool trace_enabled = true;
bool trace_parameters = true;
bool valid_trace = true;
alignas(16) uint8_t tensor_arena[16 * 1024 * 1024];

void Header(int32_t op, int32_t index, uint32_t rank, uint32_t bytes) {
  const uint32_t words[] = {static_cast<uint32_t>(op),
                            static_cast<uint32_t>(index), rank, bytes};
  std::cout.write(reinterpret_cast<const char*>(words), sizeof(words));
}

void Tensor(int32_t op, int32_t index, TfLiteType type,
            const TfLiteIntArray* dims, const int8_t* codes) {
  if (type != kTfLiteInt8 || !dims || !codes || dims->size < 1 || dims->size > 4) {
    valid_trace = false;
    return;
  }
  uint32_t bytes = 1;
  for (int i = 0; i < dims->size; ++i) {
    if (dims->data[i] <= 0 || bytes > sizeof(tensor_arena) / dims->data[i]) {
      valid_trace = false;
      return;
    }
    bytes *= dims->data[i];
  }
  // Snapshot before the interpreter advances to an op that reuses this arena.
  const std::vector<int8_t> snapshot(codes, codes + bytes);
  Header(op, index, dims->size, bytes);
  std::cout.write(reinterpret_cast<const char*>(dims->data),
                  dims->size * sizeof(int32_t));
  std::cout.write(reinterpret_cast<const char*>(snapshot.data()), snapshot.size());
}

void Parameters(int op, const TfLiteNode& node, int builtin, int channels) {
  std::vector<int32_t> words;
  if (builtin == tflite::BuiltinOperator_CONV_2D ||
      builtin == tflite::BuiltinOperator_DEPTHWISE_CONV_2D) {
    const auto& data = *static_cast<const tflite::OpDataConv*>(node.user_data);
    words.insert(words.end(), data.per_channel_output_multiplier,
                 data.per_channel_output_multiplier + channels);
    words.insert(words.end(), data.per_channel_output_shift,
                 data.per_channel_output_shift + channels);
  } else if (builtin == tflite::BuiltinOperator_FULLY_CONNECTED) {
    const auto& data =
        *static_cast<const tflite::OpDataFullyConnected*>(node.user_data);
    if (data.is_per_channel) {
      words.insert(words.end(), data.per_channel_output_multiplier,
                   data.per_channel_output_multiplier + channels);
      words.insert(words.end(), data.per_channel_output_shift,
                   data.per_channel_output_shift + channels);
    } else {
      words = {data.output_multiplier, data.output_shift};
    }
  } else if (builtin == tflite::BuiltinOperator_ADD) {
    const auto& data = *static_cast<const tflite::OpDataAdd*>(node.user_data);
    words = {data.left_shift, data.input1_multiplier, data.input1_shift,
             data.input2_multiplier, data.input2_shift,
             data.output_multiplier, data.output_shift};
  } else if (builtin == tflite::BuiltinOperator_QUANTIZE) {
    const auto& data =
        *static_cast<const tflite::OpDataQuantizeReference*>(node.user_data);
    words = {data.requantize_output_multiplier, data.requantize_output_shift};
  } else {
    return;
  }
  const int32_t length = words.size();
  Header(op, -1, 1, length * sizeof(int32_t));
  std::cout.write(reinterpret_cast<const char*>(&length), sizeof(length));
  std::cout.write(reinterpret_cast<const char*>(words.data()),
                  length * sizeof(int32_t));
}

}  // namespace

extern "C" void TinyFaultAfterOp(int subgraph, int op, const TfLiteNode* node,
                                TfLiteContext* context, int builtin) {
  if (!trace_enabled) return;
  if (subgraph != 0 || node->outputs->size != 1) {
    valid_trace = false;
    return;
  }
  const int index = node->outputs->data[0];
  const TfLiteEvalTensor* output = context->GetEvalTensor(context, index);
  if (!output || !output->dims || output->dims->size < 1) {
    valid_trace = false;
    return;
  }
  if (trace_parameters) {
    Parameters(op, *node, builtin, output->dims->data[output->dims->size - 1]);
  }
  Tensor(op, index, output->type, output->dims, output->data.int8);
}

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3 || (argc == 3 && std::strcmp(argv[2], "--no-trace"))) {
    std::cerr << "usage: tflm-reference MODEL.tflite [--no-trace]\n";
    return 2;
  }
  trace_enabled = argc == 2;
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);
  std::ifstream file(argv[1], std::ios::binary);
  const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)),
                                   std::istreambuf_iterator<char>());
  flatbuffers::Verifier verifier(bytes.data(), bytes.size());
  if (!tflite::VerifyModelBuffer(verifier)) {
    std::cerr << "Invalid TFLite FlatBuffer\n";
    return 2;
  }
  const tflite::Model* model = tflite::GetModel(bytes.data());
  if (model->version() != 3 || !model->subgraphs() || model->subgraphs()->size() != 1) {
    std::cerr << "Expected one schema-v3 graph\n";
    return 2;
  }
  const auto* subgraph = model->subgraphs()->Get(0);
  if (!subgraph->inputs() || !subgraph->outputs() ||
      subgraph->inputs()->size() != 1 || subgraph->outputs()->size() != 1) {
    std::cerr << "Expected one schema-v3 graph with one input and output\n";
    return 2;
  }
  tflite::MicroMutableOpResolver<8> ops;
  if (ops.AddConv2D() != kTfLiteOk || ops.AddDepthwiseConv2D() != kTfLiteOk ||
      ops.AddFullyConnected() != kTfLiteOk || ops.AddAdd() != kTfLiteOk ||
      ops.AddAveragePool2D() != kTfLiteOk || ops.AddMaxPool2D() != kTfLiteOk ||
      ops.AddQuantize() != kTfLiteOk || ops.AddReshape() != kTfLiteOk) {
    return 2;
  }
  tflite::MicroInterpreter interpreter(model, ops, tensor_arena, sizeof(tensor_arena));
  if (interpreter.AllocateTensors() != kTfLiteOk) return 2;
  TfLiteTensor* input = interpreter.input(0);
  if (input->type != kTfLiteInt8 || input->bytes == 0) return 2;
  while (std::cin.read(reinterpret_cast<char*>(input->data.int8), input->bytes)) {
    Tensor(-1, subgraph->inputs()->Get(0), input->type, input->dims, input->data.int8);
    if (interpreter.Invoke() != kTfLiteOk || !valid_trace) return 2;
    const TfLiteTensor* output = interpreter.output(0);
    Tensor(-2, subgraph->outputs()->Get(0), output->type, output->dims, output->data.int8);
    if (!valid_trace) return 2;
    trace_parameters = false;
    std::cout.flush();
  }
  if (std::cin.gcount() != 0 || !std::cin.eof()) {
    std::cerr << "Truncated input code frame\n";
    return 2;
  }
  return 0;
}
