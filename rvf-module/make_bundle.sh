#!/usr/bin/env bash
#
# Assemble an RVF external-module bundle from a built librvf_module.so:
#
#   <out-dir>/                e.g. /opt/rvf-modules/lf-depth
#     librvf_module.so
#     module.yaml
#     lib/                    ldd closure (OpenCV, pugixml, cudart, ...)
#
# usage: make_bundle.sh <path-to-librvf_module.so> <out-dir>
#
# System libs (libc, libstdc++, ...) and the CUDA *driver* lib (libcuda.so,
# which must come from the host/driver install) are NOT bundled. The plugin is
# linked with RPATH $ORIGIN/lib, and RVF dlopens with RTLD_LOCAL, so the
# bundled closure never contaminates the host process or other bundles.
set -euo pipefail

if [ $# -ne 2 ]; then
    echo "usage: $0 <path-to-librvf_module.so> <out-dir>" >&2
    exit 2
fi

SO="$1"
OUT="$2"
HERE="$(cd "$(dirname "$0")" && pwd)"

[ -f "$SO" ] || { echo "error: $SO not found" >&2; exit 1; }

mkdir -p "$OUT/lib"
cp -f "$SO" "$OUT/"
cp -f "$HERE/module.yaml" "$OUT/"

EXCLUDE='libc\.so|libm\.so|libpthread\.so|libdl\.so|librt\.so|ld-linux|libgcc_s\.so|libstdc\+\+\.so|libcuda\.so'
ldd "$SO" | awk '/=> \//{print $3}' | grep -Ev "$EXCLUDE" | sort -u | while read -r dep; do
    cp -uL "$dep" "$OUT/lib/"
done

echo "Bundle assembled at $OUT:"
ls -l "$OUT" | sed 's/^/  /'
echo "  lib/: $(ls "$OUT/lib" | wc -l) runtime libraries"
