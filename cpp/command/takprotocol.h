// Tak's engine protocol, Takumi's (the engine repository's docs/design/04-notation-and-protocol.md, with Tak's fields:
// its games/tak/docs/design/12-browser-module.md). The same code runs in the WebAssembly module (core/wasm/engine.cpp,
// built for Tak by core/wasm/build_engine.sh) and in the native command (command/takengine.cpp, `katago tak-engine`);
// each gives it a transport. No exceptions leave it: a bad request gets an error reply. It has the interface of
// Blueprints' protocol (command/blueprintsprotocol.h), so the transport of the CPU module and of the GPU module serves
// it.
//
// One engine (one search, its tree, its search in slices) for the process: the WebAssembly module and the native
// command each have one thread that calls handle().
#ifndef COMMAND_TAKPROTOCOL_H_
#define COMMAND_TAKPROTOCOL_H_

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace TakProtocol {
  // The base settings (an analysis config's text, e.g. configs/analysis_tak.cfg with any overrides appended) and the
  // build's name, given before the first request.
  void setup(const std::string& configText, const std::string& build);
  // A buffer for a network's bytes (a .bin model, as model-float16.bin); the load_model action without a path then
  // loads it, and frees it once loaded. The buffer stays valid until the next call or that load.
  char* modelBuffer(size_t len);
  // In place of the buffer: a network of `len` bytes that the caller holds, with its SHA-256 (hex), read in chunks
  // through read(offset, dst, n) -> bytes copied, so that the engine never holds a copy of it (the GPU module's page).
  // The load_model action without a path then loads it.
  void modelReader(size_t len, const std::string& sha256, const std::function<size_t(size_t, char*, size_t)>& read);
  // One request (a JSON object, as text) -> its reply (a JSON object on one line, no newline).
  std::string handle(const std::string& request);
  // The settings of the last load_model that no part of the load read: a typo, or a setting of another command. Empty
  // before the first load.
  std::vector<std::string> unusedSettings();
}

#endif  // COMMAND_TAKPROTOCOL_H_
