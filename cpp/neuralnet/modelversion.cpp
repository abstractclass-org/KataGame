#include "../neuralnet/nninputs.h"
#include "../neuralnet/modelversion.h"

//Old model versions, no longer supported:
//0 = V1 features, with old head architecture using crelus (no longer supported)
//1 = V1 features, with new head architecture, no crelus
//2 = V2 features, no internal architecture change.

//Supported model versions:
//3 = V3 features, many architecture changes for new selfplay loop, including multiple board sizes
//4 = V3 features, scorebelief head
//5 = V4 features, changed current territory feature to just indicate pass-alive
//6 = V5 features, disable fancy features
//7 = V6 features, support new rules configurations
//8 = V7 features, unbalanced training, button go, lead and variance time
//9 = V7 features, shortterm value error
//10 = V7 features, shortterm value error done more properly
//11 = V7 features, supports mish activations by desc actually reading the activations
//12 = V7 features, optimisic policy head
//13 = V7 features, Adjusted scaling on shortterm score variance, and made C++ side read in scalings.
//14 = V7 features, Squared softplus for error variance predictions
//15 = V7 features, Extra nonlinearity for pass output
//16 = V7 features, Q value predictions in the policy head
//17 = V7 features, dropped Q value predictions, introduced transformers and added guards to unused params

//Enclosure fork: model versions 8-17 keep their architecture meanings, but all read the game's
//inputs (V8, NNInputs::NUM_FEATURES_SPATIAL_V8, from GameEncoding). Versions 3-7 (and Go networks) are refused.
//18 = version 17's format with the V9 inputs: V8 and the playout doubling advantage (2026-10-13).
//19 = version 17's format with the V10 inputs: V9 and the game's extended inputs (2026-10-26).
//20 = version 17's format with the V11 inputs: V10 with the history of the game's turns and its turn inputs
//(2026-10-27).
//21 = version 17's format with the V12 inputs: V11 and the game's planes of closed areas (2026-10-27).
//22 = version 17's format with the V13 inputs: V12 with the game's labels in their canonical order (2026-10-29).
//23 = version 17's format with the V14 inputs: V13 and AZdb's latent, the member's one-hot (2026-10-29).
//KataGame fork (2026-11-03, the engine repository's abscls-ra93.3): 24 = version 23's format and inputs, whose trunk
//may hold hybrid3's patch block (desc.h, PatchTransformerBlockDesc), which an older binary cannot read.
//KataGame fork (2026-11-03, the engine repository's abscls-gml5.4): 25 = version 24's format with the V15 inputs: V14
//and the game's planes of reach.
//KataGame fork (2026-12-11, the engine repository's abscls-gml5.8): 26 = version 25's format with the V16 inputs: V15
//and the game's planes of far reach.

static void fail(int modelVersion) {
  throw StringError("NNModelVersion: Model version not currently implemented or supported: " + Global::intToString(modelVersion));
}

static_assert(NNModelVersion::oldestModelVersionImplemented == 8, "");
static_assert(NNModelVersion::oldestInputsVersionImplemented == 8, "");
static_assert(NNModelVersion::latestModelVersionImplemented == 26, "");
static_assert(NNModelVersion::latestInputsVersionImplemented == 16, "");

int NNModelVersion::getInputsVersion(int modelVersion) {
  if(modelVersion >= 8 && modelVersion <= 17)
    return 8;
  if(modelVersion == 18)
    return 9;
  if(modelVersion == 19)
    return 10;
  if(modelVersion == 20)
    return 11;
  if(modelVersion == 21)
    return 12;
  if(modelVersion == 22)
    return 13;
  if(modelVersion == 23 || modelVersion == 24)
    return 14;
  if(modelVersion == 25)
    return 15;
  if(modelVersion == 26)
    return 16;

  fail(modelVersion);
  return -1;
}

int NNModelVersion::getNumSpatialFeatures(int modelVersion) {
  if(modelVersion >= 8 && modelVersion <= 17)
    return NNInputs::NUM_FEATURES_SPATIAL_V8;
  if(modelVersion == 18)
    return NNInputs::NUM_FEATURES_SPATIAL_V9;
  if(modelVersion == 19)
    return NNInputs::NUM_FEATURES_SPATIAL_V10;
  if(modelVersion == 20)
    return NNInputs::NUM_FEATURES_SPATIAL_V11;
  if(modelVersion == 21)
    return NNInputs::NUM_FEATURES_SPATIAL_V12;
  if(modelVersion == 22)
    return NNInputs::NUM_FEATURES_SPATIAL_V13;
  if(modelVersion == 23 || modelVersion == 24)
    return NNInputs::NUM_FEATURES_SPATIAL_V14;
  if(modelVersion == 25)
    return NNInputs::NUM_FEATURES_SPATIAL_V15;
  if(modelVersion == 26)
    return NNInputs::NUM_FEATURES_SPATIAL_V16;

  fail(modelVersion);
  return -1;
}

int NNModelVersion::getNumGlobalFeatures(int modelVersion) {
  if(modelVersion >= 8 && modelVersion <= 17)
    return NNInputs::NUM_FEATURES_GLOBAL_V8;
  if(modelVersion == 18)
    return NNInputs::NUM_FEATURES_GLOBAL_V9;
  if(modelVersion == 19)
    return NNInputs::NUM_FEATURES_GLOBAL_V10;
  if(modelVersion == 20)
    return NNInputs::NUM_FEATURES_GLOBAL_V11;
  if(modelVersion == 21)
    return NNInputs::NUM_FEATURES_GLOBAL_V12;
  if(modelVersion == 22)
    return NNInputs::NUM_FEATURES_GLOBAL_V13;
  if(modelVersion == 23 || modelVersion == 24)
    return NNInputs::NUM_FEATURES_GLOBAL_V14;
  if(modelVersion == 25)
    return NNInputs::NUM_FEATURES_GLOBAL_V15;
  if(modelVersion == 26)
    return NNInputs::NUM_FEATURES_GLOBAL_V16;

  fail(modelVersion);
  return -1;
}

int NNModelVersion::getNumInputMetaChannels(int metaEncoderVersion) {
  if(metaEncoderVersion == 0)
    return 0;
  if(metaEncoderVersion == 1)
    return 192;
  throw StringError("NNModelVersion: metaEncoderVersion not currently implemented or supported: " + Global::intToString(metaEncoderVersion));
}
