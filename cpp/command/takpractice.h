// Tak's practice bot (the engine repository's games/tak/docs/design/12-browser-module.md, "The practice bot"): KataGo's
// GTP engine with Tak's play settings, behind the practice bots' interface, in PTN's moves and TPS's positions. One
// session code for two hosts: the browser modules (the engine repository's games/tak/wasm/practice.cpp), and the native
// engine (command/takpracticeengine.cpp, katago tak-practice). The host gives the network, the build's name, the most
// search threads and whether GTP's clock is on. The commands: command/takpractice.cpp.
#ifndef COMMAND_TAKPRACTICE_H_
#define COMMAND_TAKPRACTICE_H_

#include <cstdint>
#include <map>
#include <string>

class GTPSession;

namespace TakPractice {

struct Network {
  std::string name;
  std::string sha256;
  uint64_t bytes = 0;
};

class Host {
 public:
  virtual ~Host() {}
  // The build's name, for tak-bot-info.
  virtual std::string build() const = 0;
  // The most search threads that tak-start takes: 1 in the one-thread browser module.
  virtual int maxThreads() const = 0;
  // Whether the host takes GTP's clock: kata-time_settings and time_left (the native engine). The browser modules
  // refuse them: KataGo's handlers of the time commands throw on some arguments, and a throw stops a module with no
  // WebAssembly exceptions.
  virtual bool clock() const = 0;
  // Why tak-start cannot start the session now (the browser module: no network yet), or "".
  virtual std::string notReady() const { return ""; }
  // KataGo's GTP session: the host's settings with `settings` over them (each key of `settings` wins).
  virtual GTPSession* startEngine(const std::map<std::string, std::string>& settings) = 0;
  // The network of the session that startEngine gave.
  virtual Network network(GTPSession* session) const = 0;
};

void setHost(Host* host);

// One command line: its response, "= TEXT\n\n" or "? ERROR\n\n". quit is true after quit.
std::string handle(const std::string& line, bool& quit);

// Ends the session.
void finish();

}  // namespace TakPractice

#endif  // COMMAND_TAKPRACTICE_H_
