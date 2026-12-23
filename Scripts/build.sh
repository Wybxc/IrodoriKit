#!/bin/bash
# Use Xcode so the MLX Metal library is compiled and included in the product.
set -euo pipefail
cd "$(dirname "$0")/.."
build="${IRODORI_BUILD_DIR:-$PWD/.build/xcode}"
config="${CONFIGURATION:-Release}"
opts=(-destination 'platform=macOS,arch=arm64' -derivedDataPath "$build"
      -xcconfig Config/MLX.xcconfig -configuration "$config" -jobs "${JOBS:-8}"
      COMPILER_INDEX_STORE_ENABLE=NO CODE_SIGNING_ALLOWED=NO
      CLANG_ENABLE_CODE_COVERAGE=NO GCC_GENERATE_TEST_COVERAGE_FILES=NO GCC_INSTRUMENT_PROGRAM_FLOW_ARCS=NO)
if [[ -n "${IRODORI_PACKAGES:-}" ]]; then
    opts+=(-clonedSourcePackagesDirPath "$IRODORI_PACKAGES" -disableAutomaticPackageResolution)
fi
case "${1:-build}" in
    test) xcodebuild test -scheme IrodoriKit-Package "${opts[@]}" -parallel-testing-enabled NO ENABLE_TESTABILITY=YES ;;
    build) for product in irodori irodori-mcp; do
        xcodebuild build -scheme "$product" "${opts[@]}"
    done ;;
    *) xcodebuild build -scheme "$1" "${opts[@]}" ;;
esac
