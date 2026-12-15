"""Install the host-only post-invocation trace hook into a fresh pinned tree."""

from pathlib import Path
import sys


path = Path(sys.argv[1]) / "tensorflow/lite/micro/micro_interpreter_graph.cc"
source = path.read_text()
namespace = "namespace tflite {"
invoke = "    invoke_status = registration->invoke(context_, node);"
if source.count(namespace) != 1 or source.count(invoke) != 1 or "TinyFaultAfterOp" in source:
    raise SystemExit("Pinned TFLM trace anchors differ or were already patched")
source = source.replace(namespace, """#ifdef TINYFAULT_HOST_TRACE
extern "C" void TinyFaultAfterOp(int, int, const TfLiteNode*, TfLiteContext*, int);
#endif

""" + namespace, 1)
source = source.replace(invoke, invoke + """
#ifdef TINYFAULT_HOST_TRACE
    if (invoke_status == kTfLiteOk) {
      TinyFaultAfterOp(subgraph_idx, current_operator_index_, node, context_,
                       registration->builtin_code);
    }
#endif""", 1)
path.write_text(source)
