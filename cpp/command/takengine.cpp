// Tak's engine protocol, Takumi's (command/takprotocol.cpp), as a native command, the same code as the WebAssembly
// module (core/wasm/engine.cpp, built for Tak): one JSON request a line on standard input, one JSON reply a line on
// standard output, in the order of the requests, until standard input closes.
//
//   katago tak-engine -config configs/analysis_tak.cfg [-model MODEL] [-override-config "k=v,k=v"]
//                     [-build NAME]
//
// -model loads a network at start (as {"action": "load_model", "path": MODEL}); its reply is the first line. With
// -model, an -override-config key that the load does not read ends the command with an error, before any request.
#include "../command/takprotocol.h"
#include "../command/commandline.h"
#include "../core/global.h"
#include "../game/board.h"
#include "../main.h"
#include "../neuralnet/nninputs.h"
#include "../external/nlohmann_json/json.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace std;

namespace {

int takEngine(const vector<string>& args) {
  Board::initHash();
  ScoreValue::initTables();

  string configFile, modelFile, overrides, build;
  KataGoCommandLine cmd("Run Tak's engine protocol: JSON lines on standard input and output.");
  try {
    TCLAP::ValueArg<string> configArg("", "config", "The analysis settings (configs/analysis_tak.cfg)", true, "", "FILE");
    TCLAP::ValueArg<string> modelArg("", "model", "A network to load at start", false, "", "FILE");
    TCLAP::ValueArg<string> overrideArg("", "override-config", "Settings over the config: k=v,k=v", false, "", "KEYVALUEPAIRS");
    TCLAP::ValueArg<string> buildArg("", "build", "The build's name in replies (default: native)", false, "native", "NAME");
    cmd.add(configArg);
    cmd.add(modelArg);
    cmd.add(overrideArg);
    cmd.add(buildArg);
    cmd.parseArgs(args);
    configFile = configArg.getValue();
    modelFile = modelArg.getValue();
    overrides = overrideArg.getValue();
    build = buildArg.getValue();
  }
  catch(TCLAP::ArgException& e) {
    cerr << "Error: " << e.error() << " for argument " << e.argId() << endl;
    return 1;
  }

  ifstream in(configFile);
  if(!in) {
    cerr << "Error: cannot read " << configFile << endl;
    return 1;
  }
  stringstream text;
  text << in.rdbuf() << "\n";
  stringstream pairs(overrides);
  vector<string> overrideKeys;
  for(string kv; getline(pairs, kv, ',');) {
    const size_t eq = kv.find('=');
    if(eq != string::npos) {
      overrideKeys.push_back(Global::trim(kv.substr(0, eq)));
      text << overrideKeys.back() << " = " << Global::trim(kv.substr(eq + 1)) << "\n";
    }
  }
  TakProtocol::setup(text.str(), build);

  if(!modelFile.empty()) {
    const nlohmann::json load = {{"id", "start"}, {"action", "load_model"}, {"path", modelFile}};
    cout << TakProtocol::handle(load.dump()) << endl;
    // The load reads every setting that the engine uses. An override that it did not read would leave a run without
    // its setting, with no sign of it: refuse it.
    const vector<string> unused = TakProtocol::unusedSettings();
    for(const string& key: overrideKeys) {
      if(std::find(unused.begin(), unused.end(), key) != unused.end()) {
        cerr << "Error: -override-config sets " << key << ", which the engine does not read" << endl;
        return 1;
      }
    }
  }
  for(string line; getline(cin, line);) {
    if(Global::trim(line).empty())
      continue;
    cout << TakProtocol::handle(line) << endl;
  }
  return 0;
}

//Tak's own command (game/tak/ownfiles.txt): only Tak's binary has it.
const MainCmds::GameCommand TAK_ENGINE(
  "tak-engine", "Tak's engine protocol (design 04): JSON lines on standard input and output",
  takEngine);

}  // namespace
