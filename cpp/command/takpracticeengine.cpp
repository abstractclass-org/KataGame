// Tak's practice bot as a native GTP engine (command/takpractice.h; the engine repository's
// games/tak/docs/design/12-browser-module.md, "The practice bot"): the session of the browser modules, tak-bot.wasm,
// with the CUDA or Eigen backend, search threads, the network from a file and GTP's clock. One command a line on
// standard input, its GTP response on standard output, until quit or the end of standard input.
//
//   katago tak-practice -config configs/gtp_tak.cfg -model MODEL [-override-config "k=v,k=v"] [-build NAME]
//
// The engine loads the network at tak-start SEED [THREADS], with the config's settings and the session's over them
// (GTP's rules, the search threads, the seed and one network for both sizes). THREADS goes up to KataGo's 4096. The
// config's logs are KataGo's GTP logs (logDir, logSearchInfo, logAllGTPCommunication), the commands that the session
// sends GTP among them.
#include "../command/takpractice.h"
#include "../command/commandline.h"
#include "../command/gtpsession.h"
#include "../core/config_parser.h"
#include "../core/fileutils.h"
#include "../core/global.h"
#include "../game/board.h"
#include "../main.h"
#include "../neuralnet/nninterface.h"
#include "../neuralnet/nninputs.h"
#include "../external/nlohmann_json/json.hpp"

#include <iostream>
#include <map>
#include <string>
#include <vector>

using namespace std;

namespace {

// The most search threads, as KataGo's config reader takes numSearchThreads (Setup::loadParams).
const int MAX_THREADS = 4096;

class NativeHost : public TakPractice::Host {
 public:
  NativeHost(ConfigParser& cfg_, const string& modelFile_, const string& build_)
    : cfg(cfg_), modelFile(modelFile_), buildName(build_) {}

  string build() const override { return buildName; }
  int maxThreads() const override { return MAX_THREADS; }
  bool clock() const override { return true; }

  GTPSession* startEngine(const map<string, string>& settings) override {
    cfg.overrideKeys(settings);
    return GTPSessions::start(cfg, modelFile);
  }

  // The network's name as the engine read it (kata-get-models), and the file's SHA-256 and bytes.
  TakPractice::Network network(GTPSession* session) const override {
    TakPractice::Network n;
    bool quit = false;
    const string models = GTPSessions::handle(session, "kata-get-models", quit);
    const nlohmann::json list =
      nlohmann::json::parse(models.size() > 1 && models[0] == '=' ? models.substr(1) : "null", nullptr, false);
    if(list.is_array() && !list.empty() && list[0].contains("internalName") && list[0]["internalName"].is_string())
      n.name = list[0]["internalName"].get<string>();
    string bytes;
    FileUtils::loadFileIntoString(modelFile, "", bytes, &n.sha256);
    n.bytes = bytes.size();
    return n;
  }

 private:
  ConfigParser& cfg;
  string modelFile;
  string buildName;
};

int takPractice(const vector<string>& args) {
  Board::initHash();
  ScoreValue::initTables();

  ConfigParser cfg;
  string modelFile, build;
  KataGoCommandLine cmd("Run Tak's practice bot as a GTP engine, in PTN's moves and TPS's positions.");
  try {
    cmd.addConfigFileArg("", "gtp_tak.cfg");
    cmd.addModelFileArg();
    cmd.addOverrideConfigArg();
    TCLAP::ValueArg<string> buildArg("", "build", "The build's name in tak-bot-info (default: native)", false,
                                     "native", "NAME");
    cmd.add(buildArg);
    cmd.parseArgs(args);
    modelFile = cmd.getModelFile();
    build = buildArg.getValue();
    cmd.getConfig(cfg);
  }
  catch(TCLAP::ArgException& e) {
    cerr << "Error: " << e.error() << " for argument " << e.argId() << endl;
    return 1;
  }

  NativeHost host(cfg, modelFile, build);
  TakPractice::setHost(&host);
  for(string line; getline(cin, line);) {
    if(Global::trim(line).empty())
      continue;
    bool quit = false;
    cout << TakPractice::handle(line, quit) << flush;
    if(quit)
      break;
  }
  TakPractice::finish();
  NeuralNet::globalCleanup();
  ScoreValue::freeTables();
  return 0;
}

//Tak's own command (game/tak/ownfiles.txt): only Tak's binary has it.
const MainCmds::GameCommand TAK_PRACTICE(
  "tak-practice", "Tak's practice bot: GTP in PTN's moves and TPS's positions, with GTP's clock", takPractice);

}  // namespace
