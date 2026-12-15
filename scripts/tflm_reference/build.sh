#!/usr/bin/env bash
# Run in the pinned Debian Linux amd64 image, mounting scratch at /work.
set -euo pipefail
test "$(uname -s)/$(uname -m)" = Linux/x86_64
test "$(dpkg --print-architecture)" = amd64
pin=330b1747c9d51c0e394f51a2a34ff42deb9b95f5
archive_sha=838dfbd686fb7f94c47a5997738cca66ab26c7782dfff41d4442cf31e1a76fb9
cd /work
printf '%s  %s\n' "$archive_sha" tflm-source.tar.gz | sha256sum -c -
test ! -e reference-source
mkdir reference-source
tar -xzf tflm-source.tar.gz --strip-components=1 -C reference-source

if [[ ${TFLM_PREINSTALLED_TOOLCHAIN:-0} != 1 ]]; then
    apt-get update -qq
    apt-get install -y --no-install-recommends g++ make python3 curl ca-certificates unzip git patch
fi
test "$(g++ -dumpfullversion)" = 12.2.0
test "$(make --version | head -n1)" = 'GNU Make 4.3'
if [[ -d dependency-archives ]]; then
    python3 /d3/prepare_dependencies.py dependency-archives reference-source > dependency-archives.sha256
fi
{
    printf 'tflm_commit=%s\nsource_sha256=%s\n' "$pin" "$archive_sha"
    uname -sm
    g++ --version
    make --version
    dpkg-query -W -f='${Package}=${Version}\n'
    sha256sum /d3/{build.sh,instrument.py,prepare_dependencies.py,runner.cc}
} > build-environment.txt
python3 /d3/instrument.py reference-source
cd reference-source
makefile=tensorflow/lite/micro/tools/make/Makefile
defines="-DTFLITE_SINGLE_ROUNDING=0 -DTINYFAULT_HOST_TRACE"
# The pinned Makefile expands example test fixtures at parse time. This
# disables only example/test rule generation, not the reference library.
make -j "${TFLM_BUILD_JOBS:-4}" -f "$makefile" TARGET=linux TARGET_ARCH=x86_64 \
    OPTIMIZED_KERNEL_DIR= CO_PROCESSOR= ADDITIONAL_DEFINES="$defines" microlite_test= V=1 microlite
archive=$(find gen -name libtensorflow-microlite.a -print -quit)
test -n "$archive"
downloads=tensorflow/lite/micro/tools/make/downloads
g++ -std=c++17 -O2 -DTF_LITE_STATIC_MEMORY -DTFLITE_SINGLE_ROUNDING=0 \
    -I. -I"$downloads/flatbuffers/include" -I"$downloads/gemmlowp" -I"$downloads/ruy" \
    /d3/runner.cc "$archive" -lm -o /work/tflm-reference
find "$downloads" -type f ! -path '*/.git/*' -print0 | sort -z | \
    xargs -0 sha256sum > /work/dependency-files.sha256
{
    printf 'target=linux/x86_64\noptimized_kernel_dir=\nco_processor=\nmake_defines=%s\nmicrolite_test=\n' "$defines"
    sha256sum "$archive" /work/tflm-reference tensorflow/lite/micro/micro_interpreter_graph.cc
} >> /work/build-environment.txt
