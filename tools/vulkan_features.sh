#!/bin/sh
# Records one device for docs/devices/README.md: vulkaninfo's output, what
# tools/vulkan_features.rb makes of it, and the versions of the system.
#
#   MRUBY=/path/to/mruby RUNTIME_DIR=/path/to/mruby-gpu-runtime \
#     tools/vulkan_features.sh docs/devices/<device>
#
# Run it on the device. MRUBY is an mruby built with mruby-gpu-runtime and this
# gem (mruby on PATH if it is not set), and vulkaninfo must be on PATH.
# RUNTIME_DIR, if it is set, is the checkout of mruby-gpu-runtime that the
# mruby was built with, for its commit. The script writes three files into the
# directory, and prints the last one:
#
#   system.txt      the date, the system, and the versions of the Vulkan loader,
#                   glslangValidator, mruby and the gems
#   vulkaninfo.txt  vulkaninfo's text output, as it is
#   probe.txt       what tools/vulkan_features.rb prints
#
# vulkaninfo's messages on stderr, if any, go to vulkaninfo.stderr.txt. The
# files name no path of this machine, so they can be committed as they are.
set -eu

dir=${1:?usage: MRUBY=/path/to/mruby tools/vulkan_features.sh DIRECTORY}
here=$(cd "$(dirname "$0")" && pwd)
mruby=${MRUBY:-mruby}
case $mruby in
  /*) ;;
  */*) mruby="$(pwd)/$mruby" ;;
esac

commit() {   # the commit of a checkout, or why there is none
  git -C "$1" log -1 --format='%h %cs' 2> /dev/null || echo "not a git checkout"
}
narray=$(commit "$here")
if ! git -C "$here" diff --quiet HEAD -- . 2> /dev/null; then
  narray="$narray, with uncommitted changes in tools/"
fi
runtime="not given (RUNTIME_DIR)"
if [ -n "${RUNTIME_DIR:-}" ]; then
  runtime=$(commit "$RUNTIME_DIR")
fi

if [ "$(uname -s)" = Darwin ]; then
  os="macOS $(sw_vers -productVersion)"
elif [ -r /etc/os-release ]; then
  os=$(. /etc/os-release && echo "$PRETTY_NAME")
else
  os=$(uname -s)
fi
system="$os, $(uname -s) $(uname -r), $(uname -m)"

if command -v glslangValidator > /dev/null; then
  glslang=$(glslangValidator --version | head -n 1)
else
  glslang="not on PATH"
fi

mkdir -p "$dir"
cd "$dir"
{
  echo "date: $(date -u '+%Y-%m-%d %H:%M UTC')"
  echo "system: $system"
  echo "Vulkan loader: $(vulkaninfo --summary 2> /dev/null | grep -m 1 'Vulkan Instance Version' | sed 's/.*: *//')"
  echo "glslangValidator: $glslang"
  echo "mruby: $("$mruby" --version)"
  echo "mruby-gpu-runtime: $runtime"
  echo "mruby-gpu-narray: $narray"
} > system.txt

if ! vulkaninfo > vulkaninfo.txt 2> vulkaninfo.stderr.txt; then
  cat vulkaninfo.stderr.txt >&2
  echo "vulkaninfo failed" >&2
  exit 1
fi
[ -s vulkaninfo.stderr.txt ] || rm -f vulkaninfo.stderr.txt
"$mruby" "$here/vulkan_features.rb" vulkaninfo.txt "$system" > probe.txt
cat probe.txt
