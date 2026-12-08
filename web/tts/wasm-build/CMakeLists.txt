# WASM build of the espeak-ng fork (arz voice) for the DocuMind website.
# Scratch build dir — the fork source and the Phase C wrapper are only READ,
# never modified. Mirrors ~/workspace/flutter-tiny-voca/native/build/CMakeLists.txt
# (same fork options: phonemization only, no audio backends, USE_SPEECHPLAYER=OFF
# so libespeak-ng is pure C), but produces a MAIN_MODULE executable
# (espeak.js + espeak.wasm) instead of a .so, exporting the tv_espeak_* API.
#
# Configure:
#   source ~/emsdk/emsdk_env.sh
#   emcmake cmake -B /tmp/wasm-espeak/build -S /tmp/wasm-espeak \
#       -DCMAKE_BUILD_TYPE=Release
# Build:
#   cmake --build /tmp/wasm-espeak/build -j2 --target espeak_wasm
# Output: /tmp/wasm-espeak/build/espeak.js + espeak.wasm
# The voice data is NOT preloaded: the JS glue (web/tts/espeak.js) fetches the
# staged files from /tts/assets/espeak/ into MEMFS before calling tv_espeak_init.

cmake_minimum_required(VERSION 3.14)
project(tinyvoca_espeak_wasm C)

set(ESPEAK_ROOT "$ENV{HOME}/workspace/flutter-tiny-voca/native/src/espeak-ng-arz"
    CACHE PATH "Path to the extracted espeak-ng-arz fork source")
set(WRAPPER_ROOT "$ENV{HOME}/workspace/flutter-tiny-voca/native/src"
    CACHE PATH "Path to tinyvoca_espeak.c/.h (Phase C wrapper)")

if(NOT EXISTS "${ESPEAK_ROOT}/CMakeLists.txt")
  message(FATAL_ERROR "ESPEAK_ROOT not found: ${ESPEAK_ROOT}")
endif()

option(USE_MBROLA "mbrola (unused: phonemization only)" OFF)
option(USE_LIBSONIC "libsonic (unused: phonemization only)" OFF)
option(USE_LIBPCAUDIO "libpcaudio (unused: phonemization only)" OFF)
option(USE_ASYNC "async audio (unused: phonemization only)" OFF)
option(USE_SPEECHPLAYER "speech-player audio sink (unused: phonemization only)" OFF)
option(ENABLE_TESTS "fork tests (off: wrapper build only)" OFF)
option(COMPILE_INTONATIONS "intonation compilation (off: data already staged)" OFF)

add_subdirectory(${ESPEAK_ROOT} espeakng)

add_executable(espeak_wasm
  ${WRAPPER_ROOT}/tinyvoca_espeak.c
)
target_include_directories(espeak_wasm PRIVATE
  ${WRAPPER_ROOT}
  ${ESPEAK_ROOT}/src/include
)
target_link_libraries(espeak_wasm PRIVATE espeak-ng m)

# Emscripten link flags: export the tv_espeak_* API + ccall/cwrap helpers,
# growable memory (arz_dict alone is 41 MB), no main() entry point.
set_target_properties(espeak_wasm PROPERTIES
  LINK_FLAGS "-s EXPORTED_FUNCTIONS=_tv_espeak_init,_tv_espeak_shutdown,_tv_espeak_is_initialized,_tv_espeak_phonemize,_tv_espeak_free,_tv_espeak_last_error,_tv_espeak_version -s EXPORTED_RUNTIME_METHODS=ccall,cwrap,UTF8ToString,stringToUTF8,lengthBytesUTF8,FS -s ALLOW_MEMORY_GROWTH=1 -s INITIAL_MEMORY=134217728 -s NO_EXIT_RUNTIME=1 -s FORCE_FILESYSTEM=1"
)
