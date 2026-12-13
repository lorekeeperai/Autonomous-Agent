#!/bin/sh
# Builds and loads a minimal native Node module. Run INSIDE an image, on stdin, by every build
# script whose image installs Node dependencies - the arm image, the developer image (the AgentCore
# orchestrator is a layer on it and runs the Node gate in-process) - and by hand against the pulled
# gate image:
#
#   docker run --rm -i --user 1000:1000 <image> sh -s < autonomous_agent/harness/native_module_smoke.sh
#
# What it proves: the image carries the toolchain node-gyp needs (`node_gate.NATIVE_BUILD_PACKAGES`:
# python3, make, a C++ compiler, which) and Node's own headers, so an `npm ci` of a repository with a
# native dependency can compile it - the gate and the arms can then make the same installs. Offline:
# node-gyp is npm's bundled copy and `--nodedir` points at the headers the Node distribution ships,
# so nothing is downloaded. Node 24 at /opt/node24 when the image has it (the Node toolchain's PATH),
# else the `node` on PATH. Prints `native-module-smoke: ok <node version>` and exits 0, or names the
# step that failed and exits 1. Writes only under a temporary directory it removes.
set -eu

if [ -x /opt/node24/bin/node ]; then
    PATH="/opt/node24/bin:$PATH"
    export PATH
fi
fail() {
    echo "native-module-smoke: FAILED: $1" >&2
    exit 1
}
for tool in node npm python3 make g++ which; do
    command -v "$tool" >/dev/null 2>&1 || fail "\`$tool\` is not on PATH ($PATH)"
done
prefix="$(dirname "$(dirname "$(command -v node)")")"
[ -f "$prefix/include/node/node_api.h" ] || fail "Node's headers are missing under $prefix/include/node"
node_gyp="$prefix/lib/node_modules/npm/node_modules/node-gyp/bin/node-gyp.js"
[ -f "$node_gyp" ] || fail "npm's bundled node-gyp is missing at $node_gyp"

work="$(mktemp -d "${TMPDIR:-/tmp}/aa-native-smoke.XXXXXX")"
trap 'rm -rf "$work"' EXIT
cd "$work"
HOME="$work"
export HOME
cat > binding.gyp <<'GYP'
{"targets": [{"target_name": "aa_smoke", "sources": ["aa_smoke.cc"]}]}
GYP
cat > aa_smoke.cc <<'CC'
#include <node_api.h>
#include <string>

static napi_value Answer(napi_env env, napi_callback_info info) {
  std::string text = "built";
  napi_value result;
  napi_create_string_utf8(env, text.c_str(), text.size(), &result);
  return result;
}

static napi_value Init(napi_env env, napi_value exports) {
  napi_value fn;
  napi_create_function(env, "answer", NAPI_AUTO_LENGTH, Answer, nullptr, &fn);
  napi_set_named_property(env, exports, "answer", fn);
  return exports;
}

NAPI_MODULE(NODE_GYP_MODULE_NAME, Init)
CC
node "$node_gyp" rebuild --nodedir="$prefix" > build.log 2>&1 \
    || { tail -n 40 build.log >&2; fail "node-gyp rebuild of a minimal module"; }
answer="$(node -e 'process.stdout.write(require("./build/Release/aa_smoke.node").answer())')" \
    || fail "loading the module it built"
[ "$answer" = "built" ] || fail "the module answered \`$answer\`"
echo "native-module-smoke: ok $(node --version)"
