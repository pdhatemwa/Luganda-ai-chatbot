#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ "$(uname -s)" != Darwin || "$(uname -m)" != x86_64 ]]; then
  echo 'This setup targets macOS Intel x86_64 only.' >&2; exit 1
fi
if ! xcrun --find clang >/dev/null 2>&1; then
  echo 'Install Xcode Command Line Tools with xcode-select --install, then retry.' >&2; exit 1
fi
if ! sysctl -n machdep.cpu.leaf7_features | tr ' ' '\n' | grep -qx AVX2; then
  echo 'AVX2 CPU support is required.' >&2; exit 1
fi
python3 -c 'import sys; assert (3,10) <= sys.version_info < (3,15), "Use Python 3.10–3.14 x86_64"'
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
# Native builds use this Intel CPU's AVX2/FMA. Disable every GPU backend.
export CMAKE_ARGS='-DGGML_NATIVE=ON -DGGML_METAL=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_BLAS=OFF'
export FORCE_CMAKE=1
export CMAKE_BUILD_PARALLEL_LEVEL=4
# Upstream 0.3.36 forcibly enables Metal on Apple and disables explicit x86 flags.
# Patch only these verified CMake cache settings in the pinned source distribution.
mkdir -p .build
.venv/bin/python -m pip download --no-deps --no-binary llama-cpp-python -r requirements.txt -d .build
.venv/bin/python - <<'PYBUILD'
from pathlib import Path
import tarfile
archive = next(Path('.build').glob('llama_cpp_python-0.3.36.tar.gz'))
with tarfile.open(archive) as tar:
    tar.extractall('.build', filter='data')
source = Path('.build/llama_cpp_python-0.3.36/CMakeLists.txt')
text = source.read_text()
for name, old, new in [('GGML_METAL', 'ON', 'OFF'), ('GGML_METAL_EMBED_LIBRARY', 'ON', 'OFF'),
                       ('GGML_AVX', 'OFF', 'ON'), ('GGML_AVX2', 'OFF', 'ON'),
                       ('GGML_FMA', 'OFF', 'ON'), ('GGML_F16C', 'OFF', 'ON')]:
    before = f'set({name} "{old}" CACHE BOOL'
    after = f'set({name} "{new}" CACHE BOOL'
    if text.count(before) != 1:
        raise SystemExit(f'Unexpected upstream CMake configuration for {name}')
    text = text.replace(before, after)
source.write_text(text)
PYBUILD
.venv/bin/python -m pip install --force-reinstall --no-deps .build/llama_cpp_python-0.3.36
# Install the dependency set from the same pinned package without rebuilding.
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python - <<'PYCHECK'
from pathlib import Path
import llama_cpp
info = llama_cpp.llama_print_system_info().decode()
libraries = Path(llama_cpp.__file__).parent / 'lib'
if 'MTL' in info or list(libraries.glob('*metal*')):
    raise SystemExit('Metal was unexpectedly built; refusing to declare CPU-only setup ready')
if 'AVX2 = 1' not in info or 'FMA = 1' not in info:
    raise SystemExit('AVX2/FMA was not enabled')
print(info)
PYCHECK
echo 'Ready. See README.md for downloading a Q4_K_M model and starting Zeus.'
