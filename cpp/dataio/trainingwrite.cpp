#include "../dataio/trainingwrite.h"

#include "../core/fileutils.h"
#include "../core/test.h"
#include "../neuralnet/modelversion.h"
#include "../program/rootviews.h"

using namespace std;

ValueTargets::ValueTargets()
  :win(0),
   loss(0),
   noResult(0),
   score(0),
   hasLead(false),
   lead(0)
{}
ValueTargets::~ValueTargets()
{}

float leadTargetOfRow(float lead) {
  //Enclosure fork: the cap is in the game's points (SCORE_SCALE). KataGame fork (abscls-shfz.48): the game's.
  const float leadTargetCap = (float)GameInterface::leadTargetCap<GameEncoding>(NNPos::SCORE_TARGET_CAP);
  if(lead > leadTargetCap)
    lead = leadTargetCap;
  if(lead < -leadTargetCap)
    lead = -leadTargetCap;
  return lead;
}

//-------------------------------------------------------------------------------------

SidePosition::SidePosition()
  :board(),
   hist(),
   pla(P_BLACK),
   unreducedNumVisits(),
   policyTarget(),
   policySurprise(),
   policyEntropy(),
   searchEntropy(),
   whiteValueTargets(),
   whiteQValueTargets(),
   targetWeight(),
   targetWeightUnrounded(),
   numNeuralNetChangesSoFar(),
   playoutDoublingAdvantagePla(C_EMPTY),
   playoutDoublingAdvantage(0.0)
{}

SidePosition::SidePosition(const Board& b, const BoardHistory& h, Player p, int numNNChangesSoFar)
  :board(b),
   hist(h),
   pla(p),
   unreducedNumVisits(),
   policyTarget(),
   policySurprise(),
   policyEntropy(),
   searchEntropy(),
   whiteValueTargets(),
   whiteQValueTargets(),
   targetWeight(1.0f),
   targetWeightUnrounded(1.0f),
   numNeuralNetChangesSoFar(numNNChangesSoFar),
   playoutDoublingAdvantagePla(C_EMPTY),
   playoutDoublingAdvantage(0.0)
{}

SidePosition::~SidePosition()
{}

//-------------------------------------------------------------------------------------

FinishedGameData::FinishedGameData()
  :bName(),
   wName(),
   bIdx(0),
   wIdx(0),

   startBoard(),
   startHist(),
   endHist(),
   startPla(P_BLACK),
   gameHash(),

   drawEquivalentWinsForWhite(0.0),
   playoutDoublingAdvantagePla(P_BLACK),
   playoutDoublingAdvantage(0.0),

   hitTurnLimit(false),

   numExtraBlack(0),
   mode(0),
   beganInEncorePhase(0),
   usedInitialPosition(0),

   hasFullData(false),
   targetWeightByTurn(),
   targetWeightByTurnUnrounded(),
   policyTargetsByTurn(),
   whiteValueTargetsByTurn(),
   whiteQValueTargetsByTurn(),
   nnRawStatsByTurn(),
   reanalysisByTurn(),
   finalFullArea(NULL),
   finalOwnership(NULL),
   finalSekiAreas(NULL),
   finalWhiteScoring(NULL),

   trainingWeight(1.0),

   sidePositions(),
   changedNeuralNets(),
   bTimeUsed(0.0),
   wTimeUsed(0.0),
   bMoveCount(0),
   wMoveCount(0)
{
}

FinishedGameData::~FinishedGameData() {
  for(size_t i = 0; i<policyTargetsByTurn.size(); i++)
    delete policyTargetsByTurn[i].policyTargets;

  if(finalFullArea != NULL)
    delete[] finalFullArea;
  if(finalOwnership != NULL)
    delete[] finalOwnership;
  if(finalSekiAreas != NULL)
    delete[] finalSekiAreas;
  if(finalWhiteScoring != NULL)
    delete[] finalWhiteScoring;

  for(size_t i = 0; i<sidePositions.size(); i++)
    delete sidePositions[i];

  for(size_t i = 0; i<changedNeuralNets.size(); i++)
    delete changedNeuralNets[i];
}

void FinishedGameData::setBoardView(Board& board, const string& view) {
  string why;
  const bool suc = RootViews::setBoardView(board, view, why);
  testAssert(suc);
}

void FinishedGameData::setMoveView(size_t moveIdx, Board& board) const {
  setBoardView(board, moveView(moveIdx));
}

void FinishedGameData::playMove(size_t moveIdx, Board& board, BoardHistory& hist) const {
  const Move& move = endHist.moveHistory[moveIdx];
  setMoveView(moveIdx, board);
  hist.makeBoardMoveAssumeLegal(board, move.loc, move.pla, NULL);
}

void FinishedGameData::printDebug(ostream& out) const {
  out << "bName " << bName << endl;
  out << "wName " << wName << endl;
  out << "bIdx " << bIdx << endl;
  out << "wIdx " << wIdx << endl;
  out << "startPla " << PlayerIO::colorToChar(startPla) << endl;
  out << "start" << endl;
  startHist.printDebugInfo(out,startBoard);
  out << "end" << endl;
  endHist.printDebugInfo(out,endHist.getRecentBoard(0));
  out << "gameHash " << gameHash << endl;
  out << "hitTurnLimit " << hitTurnLimit << endl;
  out << "numExtraBlack " << numExtraBlack << endl;
  out << "mode " << mode << endl;
  out << "beganInEncorePhase " << beganInEncorePhase << endl;
  out << "usedInitialPosition " << usedInitialPosition << endl;
  out << "hasFullData " << hasFullData << endl;
  for(int i = 0; i<targetWeightByTurn.size(); i++)
    out << "targetWeightByTurn " << i << " " << targetWeightByTurn[i] << " " << "unrounded" << " " << targetWeightByTurnUnrounded[i] << endl;
  for(int i = 0; i<policyTargetsByTurn.size(); i++) {
    out << "policyTargetsByTurn " << i << " ";
    out << "unreducedNumVisits " << policyTargetsByTurn[i].unreducedNumVisits << " ";
    if(policyTargetsByTurn[i].policyTargets != NULL) {
      const vector<PolicyTargetMove>& target = *(policyTargetsByTurn[i].policyTargets);
      for(int j = 0; j<target.size(); j++)
        out << Location::toString(target[j].loc,startBoard) << " " << target[j].policyTarget << " ";
    }
    out << endl;
  }
  for (int i = 0; i < policySurpriseByTurn.size(); i++)
    out << "policySurpriseByTurn " << i << " " << policySurpriseByTurn[i] << endl;
  for (int i = 0; i < policyEntropyByTurn.size(); i++)
    out << "policyEntropyByTurn " << i << " " << policyEntropyByTurn[i] << endl;
  for (int i = 0; i < searchEntropyByTurn.size(); i++)
    out << "searchEntropyByTurn " << i << " " << searchEntropyByTurn[i] << endl;

  for(int i = 0; i<whiteValueTargetsByTurn.size(); i++) {
    out << "whiteValueTargetsByTurn " << i << " ";
    out << whiteValueTargetsByTurn[i].win << " ";
    out << whiteValueTargetsByTurn[i].loss << " ";
    out << whiteValueTargetsByTurn[i].noResult << " ";
    out << whiteValueTargetsByTurn[i].score << " ";
    if(whiteValueTargetsByTurn[i].hasLead)
      out << whiteValueTargetsByTurn[i].lead << " ";
    else
      out << "-" << " ";
    out << endl;
  }

  for(int i = 0; i<whiteQValueTargetsByTurn.size(); i++) {
    out << "whiteQValueTargetsByTurn " << i << " ";
    const vector<QValueTargetMove>& target = whiteQValueTargetsByTurn[i].targets;
    for(int j = 0; j<target.size(); j++)
      out << Location::toString(target[j].loc,startBoard) << " " << target[j].winLoss << " " << target[j].score << " " << target[j].visits << " ";
    out << endl;
  }

  for(int i = 0; i<nnRawStatsByTurn.size(); i++) {
    out << "Raw Stats " << nnRawStatsByTurn[i].whiteWinLoss << " " << nnRawStatsByTurn[i].whiteScoreMean << " " << nnRawStatsByTurn[i].policyEntropy << endl;
  }

  for(int i = 0; i<reanalysisByTurn.size(); i++) {
    if(reanalysisByTurn[i].wasReanalyzed) {
      out << "reanalysisByTurn " << i << " ";
      out << "usedOutcomeTargets " << reanalysisByTurn[i].usedOutcomeTargets << " ";
      out << "selectionPolicySurprise " << reanalysisByTurn[i].selectionPolicySurprise << " ";
      out << "selectionValueSurprise " << reanalysisByTurn[i].selectionValueSurprise << " ";
      out << "originalNumVisits " << reanalysisByTurn[i].originalNumVisits << " ";
      out << endl;
    }
  }
  if(finalFullArea != NULL) {
    for(int y = 0; y<startBoard.y_size; y++) {
      for(int x = 0; x<startBoard.x_size; x++) {
        Loc loc = Location::getLoc(x,y,startBoard.x_size);
        out << PlayerIO::colorToChar(finalFullArea[loc]);
      }
      out << endl;
    }
  }
  if(finalOwnership != NULL) {
    for(int y = 0; y<startBoard.y_size; y++) {
      for(int x = 0; x<startBoard.x_size; x++) {
        Loc loc = Location::getLoc(x,y,startBoard.x_size);
        out << PlayerIO::colorToChar(finalOwnership[loc]);
      }
      out << endl;
    }
  }
  if(finalSekiAreas != NULL) {
    for(int y = 0; y<startBoard.y_size; y++) {
      for(int x = 0; x<startBoard.x_size; x++) {
        Loc loc = Location::getLoc(x,y,startBoard.x_size);
        out << (int)finalSekiAreas[loc];
      }
      out << endl;
    }
  }
  if(finalWhiteScoring != NULL) {
    for(int y = 0; y<startBoard.y_size; y++) {
      for(int x = 0; x<startBoard.x_size; x++) {
        Loc loc = Location::getLoc(x,y,startBoard.x_size);
        out << Global::strprintf(" %.3f",finalWhiteScoring[loc]);
      }
      out << endl;
    }
  }
  out << "trainingWeight " << trainingWeight << endl;
  for(int i = 0; i<sidePositions.size(); i++) {
    SidePosition* sp = sidePositions[i];
    out << "Side position " << i << endl;
    out << "targetWeight " << sp->targetWeight << " " << "unrounded" << " " << sp->targetWeightUnrounded << endl;
    sp->hist.printDebugInfo(out,sp->board);
    {
      out << "Side position policyTarget ";
      out << "unreducedNumVisits " << sp->unreducedNumVisits << " ";
      const vector<PolicyTargetMove>& target = sp->policyTarget;
      for(int j = 0; j<target.size(); j++)
        out << Location::toString(target[j].loc,startBoard) << " " << target[j].policyTarget << " ";
      out << endl;
    }
    out << "Side position whiteValueTargets ";
    out << sp->whiteValueTargets.win << " ";
    out << sp->whiteValueTargets.loss << " ";
    out << sp->whiteValueTargets.noResult << " ";
    out << sp->whiteValueTargets.score << " ";
    if(sp->whiteValueTargets.hasLead)
      out << sp->whiteValueTargets.lead << " ";
    else
      out << "-" << " ";
    out << endl;
    {
      out << "Side position whiteQValueTargets ";
      const vector<QValueTargetMove>& target = sp->whiteQValueTargets.targets;
      for(int j = 0; j<target.size(); j++)
        out << Location::toString(target[j].loc,startBoard) << " " << target[j].winLoss << " " << target[j].score << " " << target[j].visits << " ";
      out << endl;
    }
  }
}

//-------------------------------------------------------------------------------------


//Don't forget to update everything else in the header file and the code below too if changing any of these
//And update the python code
static const int POLICY_TARGET_NUM_CHANNELS = 2;
static const int GLOBAL_TARGET_NUM_CHANNELS = 80;
//KataGame fork (2026-10-29): the rows of the inputs version 14 add AZdb's 4 targets of the intrinsic value head after
//those (C80-83, setLastRowIntrinsic). Only those rows: the rows of earlier versions keep their 80, so that a run's rows
//and the trainers that read them do not change.
static const int GLOBAL_TARGET_NUM_CHANNELS_V14 = GLOBAL_TARGET_NUM_CHANNELS + 4;
static_assert(AZdb::NUM_MEMBERS == NNInputs::NUM_DIVERSITY_MEMBERS, "AZdb's members are the latent's");

static int numGlobalTargetChannelsOf(int inputsVersion) {
  return inputsVersion >= 14 ? GLOBAL_TARGET_NUM_CHANNELS_V14 : GLOBAL_TARGET_NUM_CHANNELS;
}
//Enclosure fork: KataGo's 5, the territory income (C5-6), the next mover's points (C7). KataGame fork: the slots of
//GameInterface::TargetValues.
static const int VALUE_SPATIAL_TARGET_NUM_CHANNELS = GameInterface::TargetValues::NUM_CHANNELS;
static const int QVALUE_SPATIAL_TARGET_NUM_CHANNELS = 3;
//KataGame fork: a game's global targets (GameInterface::TargetValues) are the last ones of the rows before the inputs
//version 14, whose AZdb targets follow them.
static_assert(GameInterface::TargetValues::FIRST_GLOBAL + GameInterface::TargetValues::NUM_GLOBALS ==
              GLOBAL_TARGET_NUM_CHANNELS, "a game's global targets are C76-79, the last before AZdb's");

TrainingWriteBuffers::TrainingWriteBuffers(int iVersion, int maxRws, int numBChannels, int numFChannels, int xLen, int yLen, bool includeMetadata)
  :inputsVersion(iVersion),
   maxRows(maxRws),
   numBinaryChannels(numBChannels),
   numGlobalChannels(numFChannels),
   numGlobalTargetChannels(numGlobalTargetChannelsOf(iVersion)),
   dataXLen(xLen),
   dataYLen(yLen),
   packedBoardArea((xLen*yLen + 7)/8),
   packedPolicyLen((NNPos::getPolicySize(xLen,yLen) + 7)/8),
   hasMetadataInput(includeMetadata),
   curRows(0),
   binaryInputNCHWUnpacked(NULL),
   binaryInputNCHWPacked({maxRws, numBChannels, packedBoardArea}),
   globalInputNC({maxRws, numFChannels}),
   policyTargetsNCMove({maxRws, POLICY_TARGET_NUM_CHANNELS, NNPos::getPolicySize(xLen,yLen)}),
   globalTargetsNC({maxRws, numGlobalTargetChannels}),
   scoreDistrN({maxRws, xLen*yLen*2+NNPos::EXTRA_SCORE_DISTR_RADIUS*2}),
   valueTargetsNCHW({maxRws, VALUE_SPATIAL_TARGET_NUM_CHANNELS, yLen, xLen}),
   qValueTargetsNCMove({maxRws, QVALUE_SPATIAL_TARGET_NUM_CHANNELS, NNPos::getPolicySize(xLen,yLen)}),
   legalMovesNCMovePacked({(HAS_LEGAL_MOVES ? maxRws : 1), 2, packedPolicyLen}),
   metadataInputNC({(includeMetadata ? maxRws : 1), SGFMetadata::METADATA_INPUT_NUM_CHANNELS})
{
  binaryInputNCHWUnpacked = new float[numBChannels * xLen * yLen];
}

TrainingWriteBuffers::~TrainingWriteBuffers()
{
  delete[] binaryInputNCHWUnpacked;
}

void TrainingWriteBuffers::clear() {
  curRows = 0;
}

//Copy floats that are all 0-1 into bits, packing 8 to a byte, big-endian-style within each byte.
static void packBits(const float* binaryFloats, int len, uint8_t* bits) {
  for(int i = 0; i < len; i += 8) {
    if(i + 8 <= len) {
      bits[i >> 3] =
        ((uint8_t)binaryFloats[i + 0] << 7) |
        ((uint8_t)binaryFloats[i + 1] << 6) |
        ((uint8_t)binaryFloats[i + 2] << 5) |
        ((uint8_t)binaryFloats[i + 3] << 4) |
        ((uint8_t)binaryFloats[i + 4] << 3) |
        ((uint8_t)binaryFloats[i + 5] << 2) |
        ((uint8_t)binaryFloats[i + 6] << 1) |
        ((uint8_t)binaryFloats[i + 7] << 0);
    }
    else {
      bits[i >> 3] = 0;
      for(int di = 0; i + di < len; di++) {
        bits[i >> 3] |= ((uint8_t)binaryFloats[i + di] << (7-di));
      }
    }
  }
}

static void zeroPolicyTarget(int policySize, int16_t* target) {
  for(int pos = 0; pos<policySize; pos++)
    target[pos] = 0;
}

static void uniformPolicyTarget(int policySize, int16_t* target) {
  for(int pos = 0; pos<policySize; pos++)
    target[pos] = 1;
}

//KataGame fork (2026-10-29): the network's frame of a position's moves in the rows of the inputs version 13
//(GameInterface::CanonicalActions), or none (NULL) in the rows before.
typedef GameInterface::CanonicalActions<GameEncoding> RowLabels;

//A move's index in the row's policy arrays: its policy index, and with labels that index in the network's frame of the
//game's labels. The policy targets, the q-value targets and the legal moves (KataGame fork, abscls-shfz.9) share it.
static int policyIndexOfMove(Loc loc, int policySize, int dataXLen, int dataYLen, int boardXSize, const RowLabels* labels) {
  const int pos = NNPos::locToPos(loc, boardXSize, dataXLen, dataYLen);
  testAssert(pos >= 0 && pos < policySize);
  return labels == NULL ? pos : (*labels)(pos);
}

//Copy playouts into target, expanding out the sparse representation into a full plane.
//KataGame fork (2026-10-29): with labels, each move at its index in the network's frame of the game's labels, where
//the moves that give the same position up to the labels add up (a search lists one of them from V13).
static void fillPolicyTarget(const vector<PolicyTargetMove>& policyTargetMoves, int policySize, int dataXLen, int dataYLen, int boardXSize, const RowLabels* labels, int16_t* target) {
  zeroPolicyTarget(policySize,target);
  size_t size = policyTargetMoves.size();
  for(size_t i = 0; i<size; i++) {
    const PolicyTargetMove& move = policyTargetMoves[i];
    const int pos = policyIndexOfMove(move.loc, policySize, dataXLen, dataYLen, boardXSize, labels);
    if(labels == NULL)
      target[pos] = move.policyTarget;
    else
      target[pos] = (int16_t)std::min(32767, (int)target[pos] + (int)move.policyTarget);
  }
}

//KataGame fork (abscls-shfz.9): a plane of the row's legal moves (TrainingWriteBuffers::legalMovesNCMovePacked), a bit
//for each policy index: the moves of the board's position. The rules' own list, not the board's cache of it
//(Board::legalActions). It stops, with the position's name, at a position without legal moves and at a visited move
//of the position's policy target (policyTarget, can be null) that is not legal, whose visits would silently drop from
//the loss.
static void fillLegalMoves(const Board& board, const vector<PolicyTargetMove>* policyTarget, int policySize, int dataXLen, int dataYLen, const RowLabels* labels, const string& rowName, uint8_t* bits) {
  auto indexOf = [&](Loc loc) { return policyIndexOfMove(loc, policySize, dataXLen, dataYLen, board.x_size, labels); };
  std::fill(bits, bits + (policySize + 7) / 8, (uint8_t)0);
  vector<int> legalActions;
  GameRules::legal_actions(board.pos, legalActions);
  if(legalActions.empty())
    throw StringError(rowName + " has a position without legal moves");
  for(const int action : legalActions) {
    const int pos = indexOf(Board::moveLocOfAction(action));
    bits[pos >> 3] |= (uint8_t)(0x80 >> (pos & 7));
  }
  if(policyTarget == NULL)
    return;
  for(const PolicyTargetMove& move : *policyTarget) {
    const int pos = indexOf(move.loc);
    if(move.policyTarget > 0 && (bits[pos >> 3] & (0x80 >> (pos & 7))) == 0)
      throw StringError(rowName + " has visits on the move " + Location::toString(move.loc, board) +
                        ", which is not legal in its position");
  }
}

//Clamps a value to integer in [-120,120] to pack down to 8 bits.
//Randomizes to make sure the expectation is exactly correct.
static int8_t clampToRadius120(float x, Rand& rand) {
  //We need to pack this down to 8 bits, so map into [-120,120].
  //Randomize to ensure the expectation is exactly correct.
  int low = (int)floor(x);
  int high = low+1;
  if(low < -120) return -120;
  if(high > 120) return 120;

  float lambda = (float)(x-low);
  if(lambda == 0.0f) return (int8_t)low;
  else return (int8_t)(rand.nextBool(lambda) ? high : low);
}
static int16_t clampToRadius32000(float x, Rand& rand) {
  //We need to pack this down to 16 bits, so clamp into an integer [-32000,32000].
  //Randomize to ensure the expectation is exactly correct.
  int low = (int)floor(x);
  int high = low+1;
  if(low < -32000) return -32000;
  if(high > 32000) return 32000;

  float lambda = (float)(x-low);
  if(lambda == 0.0f) return (int16_t)low;
  else return (int16_t)(rand.nextBool(lambda) ? high : low);
}

//KataGame fork (2026-10-29): with labels, as fillPolicyTarget, the moves in the order of their visits, so that of the
//moves at one index the one with the most visits stays.
static void fillQValueTarget(const vector<QValueTargetMove>& whiteQValueTargets, Player nextPlayer, int policySize, int dataXLen, int dataYLen, int boardXSize, const RowLabels* labels, int16_t* cPosTarget, Rand& rand) {
  for(int i = 0; i < QVALUE_SPATIAL_TARGET_NUM_CHANNELS * policySize; i++) {
    cPosTarget[i] = 0;
  }

  float scoreTargetCap = (float)NNPos::SCORE_TARGET_CAP;  //Enclosure fork: SCORE_SCALE

  const vector<QValueTargetMove>* entries = &whiteQValueTargets;
  static thread_local vector<QValueTargetMove> byVisits;
  if(labels != NULL) {
    byVisits = whiteQValueTargets;
    std::stable_sort(byVisits.begin(), byVisits.end(),
                     [](const QValueTargetMove& a, const QValueTargetMove& b) { return a.visits < b.visits; });
    entries = &byVisits;
  }
  size_t size = entries->size();
  for(size_t i = 0; i<size; i++) {
    const QValueTargetMove& entry = (*entries)[i];
    const int pos = policyIndexOfMove(entry.loc, policySize, dataXLen, dataYLen, boardXSize, labels);

    float winLoss = nextPlayer == P_WHITE ? entry.winLoss : -entry.winLoss;
    float score = nextPlayer == P_WHITE ? entry.score : -entry.score;
    if(score > scoreTargetCap)
      score = scoreTargetCap;
    if(score < -scoreTargetCap)
      score = -scoreTargetCap;

    cPosTarget[pos] = clampToRadius32000(winLoss*32000.0f,rand);
    //Enclosure fork: stored as score * 60 / SCORE_SCALE, so the capped range still fits the int16 (KataGo: score * 60).
    cPosTarget[pos+policySize] = clampToRadius32000(score*(float)(60.0 / NNPos::SCORE_SCALE),rand);
    cPosTarget[pos+policySize*2] = (int16_t)(std::max((int64_t)0,std::min(entry.visits,(int64_t)32000)));
  }
}

static void fillValueTDTargets(const vector<ValueTargets>& whiteValueTargetsByTurn, int idx, Player nextPlayer, double nowFactor, float* buf) {
  double winValue = 0.0;
  double lossValue = 0.0;
  double noResultValue = 0.0;
  double score = 0.0;

  double weightLeft = 1.0;
  for(int i = idx; i<whiteValueTargetsByTurn.size(); i++) {
    double weightNow;
    if(i == whiteValueTargetsByTurn.size() - 1) {
      weightNow = weightLeft;
      weightLeft = 0.0;
    }
    else {
      weightNow = weightLeft * nowFactor;
      weightLeft *= (1.0 - nowFactor);
    }

    //Training rows need things from the perspective of the player to move, so we flip as appropriate.
    const ValueTargets& targets = whiteValueTargetsByTurn[i];
    winValue += weightNow * (nextPlayer == P_WHITE ? targets.win : targets.loss);
    lossValue += weightNow * (nextPlayer == P_WHITE ? targets.loss : targets.win);
    noResultValue += weightNow * targets.noResult;
    score += weightNow * (nextPlayer == P_WHITE ? targets.score : -targets.score);
  }
  double scoreTargetCap = NNPos::SCORE_TARGET_CAP;  //Enclosure fork: SCORE_SCALE
  if(score > scoreTargetCap)
    score = scoreTargetCap;
  if(score < -scoreTargetCap)
    score = -scoreTargetCap;

  buf[0] = (float)winValue;
  buf[1] = (float)lossValue;
  buf[2] = (float)noResultValue;
  buf[3] = (float)score;
}

void TrainingWriteBuffers::setLastRowRegret(float regret) {
  testAssert(curRows > 0);
  float* rowGlobal = globalTargetsNC.data + (curRows - 1) * numGlobalTargetChannels;
  rowGlobal[70] = regret;
  rowGlobal[71] = 1.0f;
}

void TrainingWriteBuffers::setLastRowSwing(float swing) {
  testAssert(curRows > 0);
  float* rowGlobal = globalTargetsNC.data + (curRows - 1) * numGlobalTargetChannels;
  rowGlobal[72] = swing;
  rowGlobal[73] = 1.0f;
}

void TrainingWriteBuffers::setLastRowRgscSource(int source) {
  testAssert(curRows > 0);
  float* rowGlobal = globalTargetsNC.data + (curRows - 1) * numGlobalTargetChannels;
  rowGlobal[74] = (float)source;
}

void TrainingWriteBuffers::setLastRowIntrinsic(float aTarget, float aWeight, float bTarget, float bWeight) {
  testAssert(curRows > 0 && numGlobalTargetChannels == GLOBAL_TARGET_NUM_CHANNELS_V14);
  float* rowGlobal = globalTargetsNC.data + (curRows - 1) * numGlobalTargetChannels;
  rowGlobal[80] = aTarget;
  rowGlobal[81] = aWeight;
  rowGlobal[82] = bTarget;
  rowGlobal[83] = bWeight;
}

void TrainingWriteBuffers::addRow(
  const Board& board, const BoardHistory& hist, Player nextPlayer,
  const BoardHistory& startHist,
  const BoardHistory& actualGameEndHist,
  int turnIdx,
  float targetWeight,
  int64_t unreducedNumVisits,
  const vector<PolicyTargetMove>* policyTarget0, //can be null
  const vector<PolicyTargetMove>* policyTarget1, //can be null
  double policySurprise,
  double policyEntropy,
  double searchEntropy,
  const vector<ValueTargets>& whiteValueTargets,
  const vector<QValueTargets>& whiteQValueTargets,
  int whiteValueTargetsIdx, //index in whiteValueTargets corresponding to this turn.
  float valueTargetWeight,
  float tdValueTargetWeight,
  float leadTargetWeightFactor,
  const NNRawStats& nnRawStats,
  const Board* finalBoard,
  Color* finalFullArea,
  Color* finalOwnership,
  float* finalWhiteScoring,
  const vector<Board>* posHistForFutureBoards, //can be null
  bool isSidePosition,
  int numNeuralNetsBehindLatest,
  double drawEquivalentWinsForWhite,
  Player playoutDoublingAdvantagePla,
  double playoutDoublingAdvantage,
  Hash128 gameHash,
  const std::vector<ChangedNeuralNet*>& changedNeuralNets,
  bool hitTurnLimit,
  int numExtraBlack,
  int mode,
  SGFMetadata* sgfMeta,
  Rand& rand,
  const ReanalysisData& reanalysisData,
  int diversityMember,
  const Board* nextFrame
) {
  static_assert(NNModelVersion::latestInputsVersionImplemented == 16, "");
  if(inputsVersion < 3 || inputsVersion > 16)
    throw StringError("Training write buffers: Does not support input version: " + Global::intToString(inputsVersion));

  int posArea = dataXLen*dataYLen;
  testAssert(curRows < maxRows);

  {
    MiscNNInputParams nnInputParams;
    nnInputParams.drawEquivalentWinsForWhite = drawEquivalentWinsForWhite;
    //Note: this is coordinated with the fact that selfplay does not use this feature on side positions
    if(!isSidePosition)
      nnInputParams.playoutDoublingAdvantage = getOpp(nextPlayer) == playoutDoublingAdvantagePla ? -playoutDoublingAdvantage : playoutDoublingAdvantage;
    else {
      testAssert(playoutDoublingAdvantagePla == C_EMPTY);
      testAssert(playoutDoublingAdvantage == 0.0);
    }
    //KataGame fork (2026-10-29): the latent of the row's player's member, from the inputs version 14.
    testAssert(diversityMember >= 0 && diversityMember < NNInputs::NUM_DIVERSITY_MEMBERS);
    testAssert(diversityMember == 0 || inputsVersion >= 14);
    nnInputParams.diversityMember = diversityMember;

    bool inputsUseNHWC = false;
    float* rowBin = binaryInputNCHWUnpacked;
    float* rowGlobal = globalInputNC.data + curRows * numGlobalChannels;
    static_assert(NNModelVersion::latestInputsVersionImplemented == 16, "");
    if(inputsVersion == 16) {
      testAssert(NNInputs::NUM_FEATURES_SPATIAL_V16 == numBinaryChannels);
      testAssert(NNInputs::NUM_FEATURES_GLOBAL_V16 == numGlobalChannels);
      NNInputs::fillRowV16(board, hist, nextPlayer, nnInputParams, dataXLen, dataYLen, inputsUseNHWC, rowBin, rowGlobal);
    }
    else if(inputsVersion == 15) {
      testAssert(NNInputs::NUM_FEATURES_SPATIAL_V15 == numBinaryChannels);
      testAssert(NNInputs::NUM_FEATURES_GLOBAL_V15 == numGlobalChannels);
      NNInputs::fillRowV15(board, hist, nextPlayer, nnInputParams, dataXLen, dataYLen, inputsUseNHWC, rowBin, rowGlobal);
    }
    else if(inputsVersion == 14) {
      testAssert(NNInputs::NUM_FEATURES_SPATIAL_V14 == numBinaryChannels);
      testAssert(NNInputs::NUM_FEATURES_GLOBAL_V14 == numGlobalChannels);
      NNInputs::fillRowV14(board, hist, nextPlayer, nnInputParams, dataXLen, dataYLen, inputsUseNHWC, rowBin, rowGlobal);
    }
    else if(inputsVersion == 13) {
      testAssert(NNInputs::NUM_FEATURES_SPATIAL_V13 == numBinaryChannels);
      testAssert(NNInputs::NUM_FEATURES_GLOBAL_V13 == numGlobalChannels);
      NNInputs::fillRowV13(board, hist, nextPlayer, nnInputParams, dataXLen, dataYLen, inputsUseNHWC, rowBin, rowGlobal);
    }
    else if(inputsVersion == 12) {
      testAssert(NNInputs::NUM_FEATURES_SPATIAL_V12 == numBinaryChannels);
      testAssert(NNInputs::NUM_FEATURES_GLOBAL_V12 == numGlobalChannels);
      NNInputs::fillRowV12(board, hist, nextPlayer, nnInputParams, dataXLen, dataYLen, inputsUseNHWC, rowBin, rowGlobal);
    }
    else if(inputsVersion == 11) {
      testAssert(NNInputs::NUM_FEATURES_SPATIAL_V11 == numBinaryChannels);
      testAssert(NNInputs::NUM_FEATURES_GLOBAL_V11 == numGlobalChannels);
      NNInputs::fillRowV11(board, hist, nextPlayer, nnInputParams, dataXLen, dataYLen, inputsUseNHWC, rowBin, rowGlobal);
    }
    else if(inputsVersion == 10) {
      testAssert(NNInputs::NUM_FEATURES_SPATIAL_V10 == numBinaryChannels);
      testAssert(NNInputs::NUM_FEATURES_GLOBAL_V10 == numGlobalChannels);
      NNInputs::fillRowV10(board, hist, nextPlayer, nnInputParams, dataXLen, dataYLen, inputsUseNHWC, rowBin, rowGlobal);
    }
    else if(inputsVersion == 9) {
      testAssert(NNInputs::NUM_FEATURES_SPATIAL_V9 == numBinaryChannels);
      testAssert(NNInputs::NUM_FEATURES_GLOBAL_V9 == numGlobalChannels);
      NNInputs::fillRowV9(board, hist, nextPlayer, nnInputParams, dataXLen, dataYLen, inputsUseNHWC, rowBin, rowGlobal);
    }
    else if(inputsVersion == 8) {
      testAssert(NNInputs::NUM_FEATURES_SPATIAL_V8 == numBinaryChannels);
      testAssert(NNInputs::NUM_FEATURES_GLOBAL_V8 == numGlobalChannels);
      NNInputs::fillRowV8(board, hist, nextPlayer, nnInputParams, dataXLen, dataYLen, inputsUseNHWC, rowBin, rowGlobal);
    }
    else if(inputsVersion == 3) {
      testAssert(NNInputs::NUM_FEATURES_SPATIAL_V3 == numBinaryChannels);
      testAssert(NNInputs::NUM_FEATURES_GLOBAL_V3 == numGlobalChannels);
      NNInputs::fillRowV3(board, hist, nextPlayer, nnInputParams, dataXLen, dataYLen, inputsUseNHWC, rowBin, rowGlobal);
    }
    else if(inputsVersion == 4) {
      testAssert(NNInputs::NUM_FEATURES_SPATIAL_V4 == numBinaryChannels);
      testAssert(NNInputs::NUM_FEATURES_GLOBAL_V4 == numGlobalChannels);
      NNInputs::fillRowV4(board, hist, nextPlayer, nnInputParams, dataXLen, dataYLen, inputsUseNHWC, rowBin, rowGlobal);
    }
    else if(inputsVersion == 5) {
      testAssert(NNInputs::NUM_FEATURES_SPATIAL_V5 == numBinaryChannels);
      testAssert(NNInputs::NUM_FEATURES_GLOBAL_V5 == numGlobalChannels);
      NNInputs::fillRowV5(board, hist, nextPlayer, nnInputParams, dataXLen, dataYLen, inputsUseNHWC, rowBin, rowGlobal);
    }
    else if(inputsVersion == 6) {
      testAssert(NNInputs::NUM_FEATURES_SPATIAL_V6 == numBinaryChannels);
      testAssert(NNInputs::NUM_FEATURES_GLOBAL_V6 == numGlobalChannels);
      NNInputs::fillRowV6(board, hist, nextPlayer, nnInputParams, dataXLen, dataYLen, inputsUseNHWC, rowBin, rowGlobal);
    }
    else if(inputsVersion == 7) {
      testAssert(NNInputs::NUM_FEATURES_SPATIAL_V7 == numBinaryChannels);
      testAssert(NNInputs::NUM_FEATURES_GLOBAL_V7 == numGlobalChannels);
      NNInputs::fillRowV7(board, hist, nextPlayer, nnInputParams, dataXLen, dataYLen, inputsUseNHWC, rowBin, rowGlobal);
    }
    else
      ASSERT_UNREACHABLE;

    //Pack bools bitwise into uint8_t
    uint8_t* rowBinPacked = binaryInputNCHWPacked.data + curRows * numBinaryChannels * packedBoardArea;
    for(int c = 0; c<numBinaryChannels; c++)
      packBits(rowBin + c * posArea, posArea, rowBinPacked + c * packedBoardArea);
  }

  //Vector for global targets and metadata
  float* rowGlobal = globalTargetsNC.data + curRows * numGlobalTargetChannels;

  //Target weight for the whole row
  rowGlobal[25] = targetWeight;

  //Fill policy
  const int policySize = NNPos::getPolicySize(dataXLen,dataYLen);
  int16_t* rowPolicy = policyTargetsNCMove.data + curRows * POLICY_TARGET_NUM_CHANNELS * policySize;
  //KataGame fork (2026-10-29): from the inputs version 13, the policy targets in the network's frame of the game's
  //labels: the row's moves in the row's position's (labels, which the q-value targets read too), and the next move's
  //in the next position's (nextLabels), as the trainer reads that target with the frames of the next mover
  //(katago/train/games). The game's order makes the next position's order of the next mover's labels the row's
  //wherever the trainer weighs that target (GameInterface: CanonicalActionMap). A game without the order writes V12's
  //targets.
  //KataGame fork (abscls-shfz.33): the position of the second policy target, whose search gave it: the next turn's
  //position, in the view of that target (nextFrame) when the writer gave one (abscls-il4e.11). Its labels and its legal
  //moves read it.
  auto nextPosition = [&]() -> const Board& {
    testAssert(posHistForFutureBoards != NULL && whiteValueTargetsIdx + 1 < (int)posHistForFutureBoards->size());
    return nextFrame != NULL ? *nextFrame : (*posHistForFutureBoards)[whiteValueTargetsIdx + 1];
  };
  std::optional<RowLabels> labels, nextLabels;
  if(inputsVersion >= 13 && GameInterface::hasCanonicalActions<GameEncoding>()) {
    labels.emplace(board.pos);
    if(policyTarget1 != NULL)
      nextLabels.emplace(nextPosition().pos);
  }

  if(policyTarget0 != NULL) {
    fillPolicyTarget(*policyTarget0, policySize, dataXLen, dataYLen, board.x_size, labels ? &*labels : NULL, rowPolicy + 0 * policySize);
    rowGlobal[26] = 1.0f;
  }
  else {
    uniformPolicyTarget(policySize, rowPolicy + 0 * policySize);
    rowGlobal[26] = 0.0f;
  }

  if(policyTarget1 != NULL) {
    fillPolicyTarget(*policyTarget1, policySize, dataXLen, dataYLen, board.x_size, nextLabels ? &*nextLabels : NULL, rowPolicy + 1 * policySize);
    rowGlobal[28] = 1.0f;
  }
  else {
    uniformPolicyTarget(policySize, rowPolicy + 1 * policySize);
    rowGlobal[28] = 0.0f;
  }

  //KataGame fork (abscls-shfz.9, abscls-shfz.33): for a game whose rows hold the legal moves, plane 0 holds the row's
  //position's, in the frame of the row's moves, and plane 1 the next position's (nextPosition), in the frame of the
  //next move's, for the floor of the next mover's soft policy target. A row without a second policy target has 0 bits
  //in plane 1: no mask.
  if constexpr(HAS_LEGAL_MOVES) {
    const string rowName = string(isSidePosition ? "side position" : "row") + " of turn " +
      Global::intToString(turnIdx) + " of the game " + gameHash.toString();
    uint8_t* rowLegal = legalMovesNCMovePacked.data + curRows * 2 * packedPolicyLen;
    fillLegalMoves(board, policyTarget0, policySize, dataXLen, dataYLen, labels ? &*labels : NULL, "The " + rowName,
                   rowLegal);
    if(policyTarget1 != NULL)
      fillLegalMoves(nextPosition(), policyTarget1, policySize, dataXLen, dataYLen, nextLabels ? &*nextLabels : NULL,
                     "The next position of the " + rowName, rowLegal + packedPolicyLen);
    else
      std::fill(rowLegal + packedPolicyLen, rowLegal + 2 * packedPolicyLen, (uint8_t)0);
  }

  //Fill td-like value targets
  //Enclosure fork: look-ahead horizons count decisions (edges), so KataGo's 19x19 formula stands: about 6,
  //20 and 64 edges (see Board::TIME_SCALE for the split). KataGame fork: on the game's look-ahead area.
  int boardArea = board.x_size * board.y_size;
  const double lookaheadArea = board.lookaheadArea();
  testAssert(whiteValueTargetsIdx >= 0 && whiteValueTargetsIdx < whiteValueTargets.size());
  fillValueTDTargets(whiteValueTargets, whiteValueTargetsIdx, nextPlayer, 0.0, rowGlobal);
  //These three constants used to be 'nicer' numbers 0.18, 0.06, 0.02, but we screwed up the functional form
  //by omitting the "1.0 +" at the front (breaks scaling to small board sizes), so when we fixed this we also
  //decreased the other numbers slightly to try to maximally limit the impact of the fix on the numerical values
  //on the actual board sizes 9-19, since it would be costly to retest.
  fillValueTDTargets(whiteValueTargets, whiteValueTargetsIdx, nextPlayer, 1.0/(1.0 + lookaheadArea * 0.176), rowGlobal+4);
  fillValueTDTargets(whiteValueTargets, whiteValueTargetsIdx, nextPlayer, 1.0/(1.0 + lookaheadArea * 0.056), rowGlobal+8);
  fillValueTDTargets(whiteValueTargets, whiteValueTargetsIdx, nextPlayer, 1.0/(1.0 + lookaheadArea * 0.016), rowGlobal+12);
  fillValueTDTargets(whiteValueTargets, whiteValueTargetsIdx, nextPlayer, 1.0, rowGlobal+16);

  //Lead
  rowGlobal[21] = 0.0f;
  rowGlobal[29] = 0.0f;
  const ValueTargets& thisTargets = whiteValueTargets[whiteValueTargetsIdx];
  //If the actual game ended in a no-result, we don't use lead for any position during the game
  //including side positions, just in case.
  if(thisTargets.hasLead && !(actualGameEndHist.isGameFinished && actualGameEndHist.isNoResult)) {
    //Flip based on next player for training
    float lead = nextPlayer == P_WHITE ? thisTargets.lead : -thisTargets.lead;
    rowGlobal[21] = leadTargetOfRow(lead);
    //Lead weight scales by how much we trust value in general
    rowGlobal[29] = valueTargetWeight * leadTargetWeightFactor;
  }

  //Expected time of arrival of winloss variance, in turns
  {
    double sum = 0.0;
    for(int i = whiteValueTargetsIdx+1; i<whiteValueTargets.size(); i++) {
      int turnsFromNow = i-whiteValueTargetsIdx;
      const ValueTargets& prevTargets = whiteValueTargets[i-1];
      const ValueTargets& targets = whiteValueTargets[i];
      double prevWL = prevTargets.win - prevTargets.loss;
      double nextWL = targets.win - targets.loss;
      double variance = (nextWL - prevWL) * (nextWL - prevWL);
      sum += turnsFromNow * variance;
    }
    rowGlobal[22] = (float)sum;
  }

  //Unused
  rowGlobal[23] = 0.0f;
  rowGlobal[24] = (float)(1.0f - tdValueTargetWeight);
  rowGlobal[30] = (float)policySurprise;
  rowGlobal[31] = (float)policyEntropy;
  rowGlobal[32] = (float)searchEntropy;
  // Value weight
  rowGlobal[35] = (float)(1.0f - valueTargetWeight);

  //Fill in whether we should use history or not
  bool useHist0 = rand.nextDouble() < 0.98;
  bool useHist1 = useHist0 && rand.nextDouble() < 0.98;
  bool useHist2 = useHist1 && rand.nextDouble() < 0.98;
  bool useHist3 = useHist2 && rand.nextDouble() < 0.98;
  bool useHist4 = useHist3 && rand.nextDouble() < 0.98;
  rowGlobal[36] = useHist0 ? 1.0f : 0.0f;
  rowGlobal[37] = useHist1 ? 1.0f : 0.0f;
  rowGlobal[38] = useHist2 ? 1.0f : 0.0f;
  rowGlobal[39] = useHist3 ? 1.0f : 0.0f;
  rowGlobal[40] = useHist4 ? 1.0f : 0.0f;

  //Fill in hash of game
  rowGlobal[41] = (float)(gameHash.hash0 & 0x3FFFFF);
  rowGlobal[42] = (float)((gameHash.hash0 >> 22) & 0x3FFFFF);
  rowGlobal[43] = (float)((gameHash.hash0 >> 44) & 0xFFFFF);
  rowGlobal[44] = (float)(gameHash.hash1 & 0x3FFFFF);
  rowGlobal[45] = (float)((gameHash.hash1 >> 22) & 0x3FFFFF);
  rowGlobal[46] = (float)((gameHash.hash1 >> 44) & 0xFFFFF);

  //Various other data
  rowGlobal[47] = hist.currentSelfKomi(nextPlayer,drawEquivalentWinsForWhite);
  rowGlobal[48] = (hist.encorePhase == 2 || hist.rules.scoringRule == Rules::SCORING_AREA) ? 1.0f : 0.0f;

  //Earlier neural net metadata
  rowGlobal[49] = changedNeuralNets.size() > 0 ? 1.0f : 0.0f;
  rowGlobal[50] = (float)numNeuralNetsBehindLatest;

  //Some misc metadata
  rowGlobal[51] = (float)turnIdx;
  rowGlobal[52] = hitTurnLimit ? 1.0f : 0.0f;
  rowGlobal[53] = (float)startHist.moveHistory.size();
  rowGlobal[54] = (float)numExtraBlack;

  //Metadata about how the game was initialized
  rowGlobal[55] = (float)mode;
  rowGlobal[56] = (float)hist.initialTurnNumber;

  //Some stats
  rowGlobal[57] = (float)(nextPlayer == P_WHITE ? nnRawStats.whiteWinLoss : -nnRawStats.whiteWinLoss);
  rowGlobal[58] = (float)(nextPlayer == P_WHITE ? nnRawStats.whiteScoreMean : -nnRawStats.whiteScoreMean);
  rowGlobal[59] = (float)nnRawStats.policyEntropy;

  //Original number of visits
  rowGlobal[60] = (float)unreducedNumVisits;

  //Bonus points
  if(!isSidePosition) {
    //Possibly this should count whiteHandicapBonusScore too, but in selfplay this never changes
    //after the start of a game
    float whiteBonusPoints = actualGameEndHist.whiteBonusScore - hist.whiteBonusScore;
    float selfBonusPoints = (nextPlayer == P_WHITE ? whiteBonusPoints : -whiteBonusPoints);
    //Note: we have a lot of data where this isn't reliable for side positions
    rowGlobal[61] = selfBonusPoints != 0 ? selfBonusPoints : 0.0f; //Conditional avoids negative zero
  }
  else {
    rowGlobal[61] = 0.0f;
  }

  //Game finished
  rowGlobal[62] = (!isSidePosition && actualGameEndHist.isGameFinished && !hitTurnLimit) ? 1.0f : 0.0f;

  //Version
  rowGlobal[63] = 3.0f;

  //Reanalysis info - whether this position originally got only a cheap search and was redone with a full
  //search after the game, and if so, the original cheap search's surprise stats that drove its selection
  //and its visit count.
  rowGlobal[64] = reanalysisData.wasReanalyzed ? 1.0f : 0.0f;
  rowGlobal[65] = reanalysisData.wasReanalyzed ? reanalysisData.selectionPolicySurprise : 0.0f;
  rowGlobal[66] = reanalysisData.wasReanalyzed ? reanalysisData.selectionValueSurprise : 0.0f;
  rowGlobal[67] = reanalysisData.wasReanalyzed ? (float)reanalysisData.originalNumVisits : 0.0f;

  //Whether pass-alive areas for this game's adjudication and featurization were being computed as if
  //multi-stone suicide were always legal regardless of the actual suicide rule.
  rowGlobal[68] = hist.modes.alwaysComputePassAliveUnderSuicideRules ? 1.0f : 0.0f;

  //Whether territory scoring with TaxRule NONE for this game's adjudication and featurization was
  //excluding empty points adjacent to chains in atari (rules version 3).
  rowGlobal[69] = hist.modes.excludeTerritoryAdjacentToAtari ? 1.0f : 0.0f;

  //RGSC's targets and restart source (C70-74, set after the row by setLastRowRegret, setLastRowSwing and
  //setLastRowRgscSource), and the unused rest, then from the inputs version 14 AZdb's targets (C80-83, set after the
  //row by setLastRowIntrinsic)
  for(int i = 70; i<numGlobalTargetChannels; i++)
    rowGlobal[i] = 0.0f;

  testAssert(80 == GLOBAL_TARGET_NUM_CHANNELS);

  int scoreDistrLen = posArea*2 + NNPos::EXTRA_SCORE_DISTR_RADIUS*2;
  int scoreDistrMid = posArea + NNPos::EXTRA_SCORE_DISTR_RADIUS;
  int8_t* rowScoreDistr = scoreDistrN.data + curRows * scoreDistrLen;
  int8_t* rowOwnership = valueTargetsNCHW.data + curRows * VALUE_SPATIAL_TARGET_NUM_CHANNELS * posArea;

  //KataGame fork: the slots that the game's own training targets hold in this row (GameInterface::trainingTargets),
  //all 0 until the game writes them. The front computes the slots of FRONT_TARGETS that the game leaves to it.
  constexpr unsigned ownTargets = GameInterface::ownTargets<GameEncoding>();
  constexpr unsigned frontTargets = GameEncoding::TARGETS & GameInterface::FRONT_TARGETS & ~ownTargets;
  unsigned gameTargets = 0;
  std::fill(rowOwnership, rowOwnership + VALUE_SPATIAL_TARGET_NUM_CHANNELS * posArea, (int8_t)0);
  //KataGame fork (abscls-shfz.8): the row's targets of the game's outcome. KataGo's rule: the score's targets and the
  //game's own come together, on the rows with the game's end, and a no result has none. In a game with ending classes
  //(GameInterface: ENDING_CLASSES) a drawn game's rows hold the game's own targets too, and the score's targets are on
  //the rows of a game that its rules ended by the score alone.
  constexpr int numEndingClasses = GameInterface::endingClasses<GameEncoding>();
  const GameInterface::GameEnd& rulesEnd = actualGameEndHist.rulesEnd;
  const bool endedByRules = actualGameEndHist.isGameFinished && rulesEnd.kind >= 0;
  const bool isNoResult = actualGameEndHist.isGameFinished && actualGameEndHist.isNoResult;
  const bool hasGameTargets = finalOwnership != NULL && (numEndingClasses > 0 || !isNoResult);
  const bool hasScoreTargets = hasGameTargets && (numEndingClasses == 0 || (endedByRules && rulesEnd.scored));
  if(!hasGameTargets) {
    rowGlobal[69] = 0.0f;  //KataGame fork: no game targets either
    //The trainer weighs C1 by C68 without C27 in a game with ending classes, so KataGo's mode flag goes too.
    if(numEndingClasses > 0)
      rowGlobal[68] = 0.0f;
  }
  else {
    testAssert(finalFullArea != NULL);
    testAssert(finalBoard != NULL);
    //KataGame fork: KataGo's final scoring of Go is no game's target (C4 is the game's own).
    (void)finalWhiteScoring;

    //KataGame fork: the game's own targets (GameInterface::ownTargets: Enclosure's C0-1, C4 and C5-6), from the
    //game's positions from this row on (posHistForFutureBoards, one move apart), and its global targets C76-79.
    //Enclosure's: ENCLOSURE.md, "Spatial targets". The front stores each slot as GameInterface::TargetValues gives,
    //and writes 0 where the game writes nothing. C68 and C69 flag the rows whose C1 and C5-6 hold a target, and C33
    //and C34 weigh C2-3 and C4 (below).
    testAssert(posHistForFutureBoards != NULL);
    {
      const vector<Board>& boards = *posHistForFutureBoards;
      testAssert(whiteValueTargetsIdx >= 0 && whiteValueTargetsIdx < (int)boards.size());
      vector<float> values(GameInterface::TargetValues::size(boardArea), 0.0f);
      //KataGame fork (abscls-il4e.11): the row's position as the row has it (board, in the view of its search), and
      //the next one in the view of the second policy target (nextFrame) when the writer gave one. The others are the
      //game's positions, each in the rules' view.
      gameTargets = GameInterface::trainingTargets<GameEncoding>(
        [&](int j) -> const GameRules::Position& {
          return j == whiteValueTargetsIdx ? board.pos
            : j == whiteValueTargetsIdx + 1 && nextFrame != NULL ? nextFrame->pos : boards[j].pos;
        }, (int)boards.size(), whiteValueTargetsIdx, Board::indexOfPlayer(nextPlayer), values.data());
      testAssert((gameTargets & ~ownTargets) == 0);
      //C0, C4 and C5-6 times 120, rounded at random (the expected value is exact), and the others as they are. The
      //random rounding goes slot by slot, point by point.
      for(int c = 0; c < GameInterface::TargetValues::NUM_CHANNELS; c++)
        for(int y = 0; y < board.y_size; y++)
          for(int x = 0; x < board.x_size; x++) {
            const float v = values[c * boardArea + y * board.x_size + x];
            rowOwnership[c * posArea + NNPos::xyToPos(x,y,dataXLen)] =
              GameInterface::TargetValues::storedAsIs(c) ? (int8_t)v
              : clampToRadius120(v * GameInterface::TargetValues::STORAGE_SCALE, rand);
          }
      for(int i = 0; i < GameInterface::TargetValues::NUM_GLOBALS; i++)
        rowGlobal[GameInterface::TargetValues::FIRST_GLOBAL + i] =
          values[GameInterface::TargetValues::NUM_CHANNELS * boardArea + i];
      rowGlobal[68] = (gameTargets & GameInterface::TARGET_SEKI) ? 1.0f : 0.0f;
      rowGlobal[69] = (gameTargets & GameInterface::TARGET_INCOME) ? 1.0f : 0.0f;
      if(numEndingClasses > 0) {
        //The ending and its weight. C27 weighs the game's C0 with the score's targets, so C0 is on the same rows. A
        //game that its rules ended has a kind of ending: without one its rows would lose both without a word.
        testAssert(endedByRules || !actualGameEndHist.isGameFinished || actualGameEndHist.isResignation);
        testAssert(rowGlobal[GameInterface::TargetValues::ENDING_CLASS] == 0.0f &&
                   rowGlobal[GameInterface::TargetValues::ENDING_WEIGHT] == 0.0f);
        testAssert((ownTargets & GameInterface::TARGET_OWNERSHIP) == 0 ||
                   ((gameTargets & GameInterface::TARGET_OWNERSHIP) != 0) == hasScoreTargets);
        if(endedByRules) {
          const int endingClass = GameInterface::endingClass<GameEncoding>(rulesEnd, Board::indexOfPlayer(nextPlayer));
          testAssert(endingClass >= 0 && endingClass < numEndingClasses);
          rowGlobal[GameInterface::TargetValues::ENDING_CLASS] = (float)endingClass;
          rowGlobal[GameInterface::TargetValues::ENDING_WEIGHT] = valueTargetWeight;
        }
      }
    }
  }
  if(!hasScoreTargets) {
    rowGlobal[27] = 0.0f;
    rowGlobal[20] = 0.0f;
    for(int i = 0; i<scoreDistrLen; i++)
      rowScoreDistr[i] = 0;
    //Dummy value, to make sure it still sums to 100
    rowScoreDistr[scoreDistrMid-1] = 50;
    rowScoreDistr[scoreDistrMid] = 50;
  }
  else {
    //Ownership weight scales by value weight
    rowGlobal[27] = valueTargetWeight;
    //Fill score info
    const ValueTargets& lastTargets = whiteValueTargets[whiteValueTargets.size()-1];
    float score = nextPlayer == P_WHITE ? lastTargets.score : -lastTargets.score;
    rowGlobal[20] = score;
    //Fill score vector "onehot"-like
    //Enclosure fork (D1): bins SCORE_SCALE points wide; in bin units the split between the two nearest bin
    //centres is KataGo's.
    for(int i = 0; i<scoreDistrLen; i++)
      rowScoreDistr[i] = 0;
    float binScore = (float)(score / NNPos::SCORE_SCALE);
    int centerScore = (int)round(binScore);
    int lowerIdx = centerScore+scoreDistrMid-1;
    int upperIdx = centerScore+scoreDistrMid;
    if(upperIdx <= 0)
      rowScoreDistr[0] = 100;
    else if(lowerIdx >= scoreDistrLen-1)
      rowScoreDistr[scoreDistrLen-1] = 100;
    else {
      float lambda = binScore - (centerScore-0.5f);
      int upperProp = (int)round(lambda*100.0f);
      rowScoreDistr[lowerIdx] = 100-upperProp;
      rowScoreDistr[upperIdx] = upperProp;
    }
  }

  //Enclosure fork (owner, 2026-10-03): future nodes, KataGo's future-position target as it is: board.colors marks
  //each player's points and the boards are one edge apart, so C2-3 hold the points 8 and 32 edges later (KataGo's
  //19x19 numbers, kept as decisions: games/enclosure/docs/decisions/build.md, "Time constants split"). ENCLOSURE.md, 1.
  //KataGame fork: for a game whose TARGETS have them and that leaves them to the front (C2-3, from pieces(), 0 until
  //here). A game's own C2-3 are stored above, and C33 weighs them as KataGo's.
  rowGlobal[33] = (gameTargets & GameInterface::TARGET_FUTURE_PIECES) ? 1.0f : 0.0f;
  if((frontTargets & GameInterface::TARGET_FUTURE_PIECES) != 0 && posHistForFutureBoards != NULL) {
    const vector<Board>& boards = *posHistForFutureBoards;
    testAssert(boards.size() == whiteValueTargets.size());
    testAssert(boards.size() > 0);

    // Future position weight
    rowGlobal[33] = 1.0f;
    int endIdx = (int)boards.size()-1;
    const Board& board2 = boards[std::min(whiteValueTargetsIdx+8,endIdx)];
    const Board& board3 = boards[std::min(whiteValueTargetsIdx+32,endIdx)];
    testAssert(board2.y_size == board.y_size && board2.x_size == board.x_size);
    testAssert(board3.y_size == board.y_size && board3.x_size == board.x_size);

    Player pla = nextPlayer;
    Player opp = getOpp(nextPlayer);
    for(int y = 0; y<board.y_size; y++) {
      for(int x = 0; x<board.x_size; x++) {
        int pos = NNPos::xyToPos(x,y,dataXLen);
        Loc loc = Location::getLoc(x,y,board.x_size);
        if(board2.colors[loc] == pla) rowOwnership[pos+posArea*2] = 1;
        else if(board2.colors[loc] == opp) rowOwnership[pos+posArea*2] = -1;
        if(board3.colors[loc] == pla) rowOwnership[pos+posArea*3] = 1;
        else if(board3.colors[loc] == opp) rowOwnership[pos+posArea*3] = -1;
      }
    }
  }

  //Enclosure fork (2026-10-14): C7, not a target: the next mover's points in the position after this row's move
  //(boards[t+1], where policy channel 1's search ran), flagged by C75. The trainer's symmetries need them to list
  //channel 1's moves between two of that player's points from their lower end (games/enclosure/docs/decisions/build.md, "The
  //training's symmetry handling"): the row's own inputs hold the mover's points before the move. KataGame fork: for a
  //game whose TARGETS have it and that leaves it to the front (C7, from pieces(), 0 until here). A game's own C7 is
  //stored above.
  rowGlobal[75] = (gameTargets & GameInterface::TARGET_NEXT_PIECES) ? 1.0f : 0.0f;
  if((frontTargets & GameInterface::TARGET_NEXT_PIECES) != 0 && policyTarget1 != NULL &&
     posHistForFutureBoards != NULL && whiteValueTargetsIdx+1 < (int)posHistForFutureBoards->size()) {
    const Board& nextBoard = (*posHistForFutureBoards)[whiteValueTargetsIdx+1];
    const Player nextMover = nextBoard.nextPla();
    for(int y = 0; y<board.y_size; y++) {
      for(int x = 0; x<board.x_size; x++) {
        if(nextBoard.colors[Location::getLoc(x,y,board.x_size)] == nextMover)
          rowOwnership[NNPos::xyToPos(x,y,dataXLen)+posArea*7] = 1;
      }
    }
    rowGlobal[75] = 1.0f;
  }

  //KataGame fork: C34 weighs the game's C4 (KataGo's scoring weight).
  rowGlobal[34] = (gameTargets & GameInterface::TARGET_SCORING) ? valueTargetWeight : 0.0f;

  //Q values
  {
    testAssert(whiteValueTargetsIdx < whiteQValueTargets.size());
    int16_t* rowQValues = qValueTargetsNCMove.data + curRows * QVALUE_SPATIAL_TARGET_NUM_CHANNELS * policySize;
    fillQValueTarget(whiteQValueTargets[whiteValueTargetsIdx].targets, nextPlayer, policySize, dataXLen, dataYLen, board.x_size, labels ? &*labels : NULL, rowQValues, rand);
  }

  if(hasMetadataInput) {
    testAssert(sgfMeta != NULL);
    float* rowMetadata = metadataInputNC.data + curRows * SGFMetadata::METADATA_INPUT_NUM_CHANNELS;
    SGFMetadata::fillMetadataRow(sgfMeta, rowMetadata, nextPlayer, board.x_size * board.y_size);
  }

  curRows++;
}

void TrainingWriteBuffers::writeToZipFile(const string& fileName) {
  ZipFile zipFile(fileName);

  uint64_t numBytes;

  numBytes = binaryInputNCHWPacked.prepareHeaderWithNumRows(curRows);
  zipFile.writeBuffer("binaryInputNCHWPacked", binaryInputNCHWPacked.dataIncludingHeader, numBytes);

  numBytes = globalInputNC.prepareHeaderWithNumRows(curRows);
  zipFile.writeBuffer("globalInputNC", globalInputNC.dataIncludingHeader, numBytes);

  numBytes = policyTargetsNCMove.prepareHeaderWithNumRows(curRows);
  zipFile.writeBuffer("policyTargetsNCMove", policyTargetsNCMove.dataIncludingHeader, numBytes);

  numBytes = globalTargetsNC.prepareHeaderWithNumRows(curRows);
  zipFile.writeBuffer("globalTargetsNC", globalTargetsNC.dataIncludingHeader, numBytes);

  numBytes = scoreDistrN.prepareHeaderWithNumRows(curRows);
  zipFile.writeBuffer("scoreDistrN", scoreDistrN.dataIncludingHeader, numBytes);

  numBytes = valueTargetsNCHW.prepareHeaderWithNumRows(curRows);
  zipFile.writeBuffer("valueTargetsNCHW", valueTargetsNCHW.dataIncludingHeader, numBytes);

  numBytes = qValueTargetsNCMove.prepareHeaderWithNumRows(curRows);
  zipFile.writeBuffer("qValueTargetsNCMove", qValueTargetsNCMove.dataIncludingHeader, numBytes);

  if(HAS_LEGAL_MOVES) {
    numBytes = legalMovesNCMovePacked.prepareHeaderWithNumRows(curRows);
    zipFile.writeBuffer("legalMovesNCMovePacked", legalMovesNCMovePacked.dataIncludingHeader, numBytes);
  }

  if(hasMetadataInput) {
    numBytes = metadataInputNC.prepareHeaderWithNumRows(curRows);
    zipFile.writeBuffer("metadataInputNC", metadataInputNC.dataIncludingHeader, numBytes);
  }

  zipFile.close();
}

void TrainingWriteBuffers::writeToTextOstream(ostream& out) {
  int64_t len;

  auto printHeader = [&out](const char* dataIncludingHeader) {
    //In actuality our headers aren't that long, so we cut it off at half the total header bytes
    for(int i = 0; i<10; i++)
      out << (int)dataIncludingHeader[i] << " ";
    for(int i = 10; i<NumpyBuffer<int>::TOTAL_HEADER_BYTES/2; i++)
      out << dataIncludingHeader[i];
    out << endl;
  };

  out << "binaryInputNCHWPacked" << endl;
  binaryInputNCHWPacked.prepareHeaderWithNumRows(curRows);
  char buf[32];
  printHeader((const char*)binaryInputNCHWPacked.dataIncludingHeader);
  len = binaryInputNCHWPacked.getActualDataLen(curRows);
  for(int i = 0; i<len; i++) {
    sprintf(buf,"%02X",binaryInputNCHWPacked.data[i]);
    out << buf;
    if((i+1) % (len/curRows) == 0) out << endl;
  }
  out << endl;

  out << "globalInputNC" << endl;
  globalInputNC.prepareHeaderWithNumRows(curRows);
  printHeader((const char*)globalInputNC.dataIncludingHeader);
  len = globalInputNC.getActualDataLen(curRows);
  for(int i = 0; i<len; i++) {
    out << globalInputNC.data[i] << " ";
    if((i+1) % (len/curRows) == 0) out << endl;
  }
  out << endl;

  out << "policyTargetsNCMove" << endl;
  policyTargetsNCMove.prepareHeaderWithNumRows(curRows);
  printHeader((const char*)policyTargetsNCMove.dataIncludingHeader);
  len = policyTargetsNCMove.getActualDataLen(curRows);
  for(int i = 0; i<len; i++) {
    out << policyTargetsNCMove.data[i] << " ";
    if((i+1) % (len/curRows) == 0) out << endl;
  }
  out << endl;

  out << "globalTargetsNC" << endl;
  globalTargetsNC.prepareHeaderWithNumRows(curRows);
  printHeader((const char*)globalTargetsNC.dataIncludingHeader);
  len = globalTargetsNC.getActualDataLen(curRows);
  for(int i = 0; i<len; i++) {
    out << globalTargetsNC.data[i] << " ";
    if((i+1) % (len/curRows) == 0) out << endl;
  }
  out << endl;

  out << "scoreDistrN" << endl;
  scoreDistrN.prepareHeaderWithNumRows(curRows);
  printHeader((const char*)scoreDistrN.dataIncludingHeader);
  len = scoreDistrN.getActualDataLen(curRows);
  for(int i = 0; i<len; i++) {
    out << (int)scoreDistrN.data[i] << " ";
    if((i+1) % (len/curRows) == 0) out << endl;
  }
  out << endl;

  out << "valueTargetsNCHW" << endl;
  valueTargetsNCHW.prepareHeaderWithNumRows(curRows);
  printHeader((const char*)valueTargetsNCHW.dataIncludingHeader);
  len = valueTargetsNCHW.getActualDataLen(curRows);
  for(int i = 0; i<len; i++) {
    out << (int)valueTargetsNCHW.data[i] << " ";
    if((i+1) % (len/curRows) == 0) out << endl;
  }
  out << endl;

  out << "qValueTargetsNCMove" << endl;
  qValueTargetsNCMove.prepareHeaderWithNumRows(curRows);
  printHeader((const char*)qValueTargetsNCMove.dataIncludingHeader);
  len = qValueTargetsNCMove.getActualDataLen(curRows);
  for(int i = 0; i<len; i++) {
    out << (int)qValueTargetsNCMove.data[i] << " ";
    if((i+1) % (len/curRows) == 0) out << endl;
  }
  out << endl;

  if(HAS_LEGAL_MOVES) {
    out << "legalMovesNCMovePacked" << endl;
    legalMovesNCMovePacked.prepareHeaderWithNumRows(curRows);
    printHeader((const char*)legalMovesNCMovePacked.dataIncludingHeader);
    len = legalMovesNCMovePacked.getActualDataLen(curRows);
    for(int i = 0; i<len; i++) {
      sprintf(buf,"%02X",legalMovesNCMovePacked.data[i]);
      out << buf;
      if((i+1) % (len/curRows) == 0) out << endl;
    }
    out << endl;
  }

  if(hasMetadataInput) {
    out << "metadataInputNC" << endl;
    metadataInputNC.prepareHeaderWithNumRows(curRows);
    printHeader((const char*)metadataInputNC.dataIncludingHeader);
    len = metadataInputNC.getActualDataLen(curRows);
    for(int i = 0; i<len; i++) {
      out << (int)metadataInputNC.data[i] << " ";
      if((i+1) % (len/curRows) == 0) out << endl;
    }
    out << endl;
  }
}

//-------------------------------------------------------------------------------------

TrainingDataWriter::TrainingDataWriter(const string& outDir, int iVersion, int maxRowsPerFile, double firstFileMinRandProp, int dataXLen, int dataYLen, const string& randSeed)
  : TrainingDataWriter(outDir,NULL,iVersion,maxRowsPerFile,firstFileMinRandProp,dataXLen,dataYLen,1,randSeed)
{}
TrainingDataWriter::TrainingDataWriter(ostream* dbgOut, int iVersion, int maxRowsPerFile, double firstFileMinRandProp, int dataXLen, int dataYLen, int onlyEvery, const string& randSeed)
  : TrainingDataWriter(string(),dbgOut,iVersion,maxRowsPerFile,firstFileMinRandProp,dataXLen,dataYLen,onlyEvery,randSeed)
{}

TrainingDataWriter::TrainingDataWriter(const string& outDir, ostream* dbgOut, int iVersion, int maxRowsPerFile, double firstFileMinRandProp, int dataXLen, int dataYLen, int onlyEvery, const string& randSeed)
  :outputDir(outDir),inputsVersion(iVersion),rand(randSeed),writeBuffers(NULL),debugOut(dbgOut),debugOnlyWriteEvery(onlyEvery),rowCount(0),
   nextPolicyTranslatedCount(0),nextPolicyLostCount(0)
{
  int numBinaryChannels;
  int numGlobalChannels;
  //Note that this inputsVersion is for data writing, it might be different than the inputsVersion used
  //to feed into a model during selfplay
  static_assert(NNModelVersion::latestInputsVersionImplemented == 16, "");
  if(inputsVersion == 16) {
    numBinaryChannels = NNInputs::NUM_FEATURES_SPATIAL_V16;
    numGlobalChannels = NNInputs::NUM_FEATURES_GLOBAL_V16;
  }
  else if(inputsVersion == 15) {
    numBinaryChannels = NNInputs::NUM_FEATURES_SPATIAL_V15;
    numGlobalChannels = NNInputs::NUM_FEATURES_GLOBAL_V15;
  }
  else if(inputsVersion == 14) {
    numBinaryChannels = NNInputs::NUM_FEATURES_SPATIAL_V14;
    numGlobalChannels = NNInputs::NUM_FEATURES_GLOBAL_V14;
  }
  else if(inputsVersion == 13) {
    numBinaryChannels = NNInputs::NUM_FEATURES_SPATIAL_V13;
    numGlobalChannels = NNInputs::NUM_FEATURES_GLOBAL_V13;
  }
  else if(inputsVersion == 12) {
    numBinaryChannels = NNInputs::NUM_FEATURES_SPATIAL_V12;
    numGlobalChannels = NNInputs::NUM_FEATURES_GLOBAL_V12;
  }
  else if(inputsVersion == 11) {
    numBinaryChannels = NNInputs::NUM_FEATURES_SPATIAL_V11;
    numGlobalChannels = NNInputs::NUM_FEATURES_GLOBAL_V11;
  }
  else if(inputsVersion == 10) {
    numBinaryChannels = NNInputs::NUM_FEATURES_SPATIAL_V10;
    numGlobalChannels = NNInputs::NUM_FEATURES_GLOBAL_V10;
  }
  else if(inputsVersion == 9) {
    numBinaryChannels = NNInputs::NUM_FEATURES_SPATIAL_V9;
    numGlobalChannels = NNInputs::NUM_FEATURES_GLOBAL_V9;
  }
  else if(inputsVersion == 8) {
    numBinaryChannels = NNInputs::NUM_FEATURES_SPATIAL_V8;
    numGlobalChannels = NNInputs::NUM_FEATURES_GLOBAL_V8;
  }
  else if(inputsVersion == 3) {
    numBinaryChannels = NNInputs::NUM_FEATURES_SPATIAL_V3;
    numGlobalChannels = NNInputs::NUM_FEATURES_GLOBAL_V3;
  }
  else if(inputsVersion == 4) {
    numBinaryChannels = NNInputs::NUM_FEATURES_SPATIAL_V4;
    numGlobalChannels = NNInputs::NUM_FEATURES_GLOBAL_V4;
  }
  else if(inputsVersion == 5) {
    numBinaryChannels = NNInputs::NUM_FEATURES_SPATIAL_V5;
    numGlobalChannels = NNInputs::NUM_FEATURES_GLOBAL_V5;
  }
  else if(inputsVersion == 6) {
    numBinaryChannels = NNInputs::NUM_FEATURES_SPATIAL_V6;
    numGlobalChannels = NNInputs::NUM_FEATURES_GLOBAL_V6;
  }
  else if(inputsVersion == 7) {
    numBinaryChannels = NNInputs::NUM_FEATURES_SPATIAL_V7;
    numGlobalChannels = NNInputs::NUM_FEATURES_GLOBAL_V7;
  }
  else {
    throw StringError("TrainingDataWriter: Unsupported inputs version: " + Global::intToString(inputsVersion));
  }

  const bool hasMetadataInput = false;
  writeBuffers = new TrainingWriteBuffers(
    inputsVersion,
    maxRowsPerFile,
    numBinaryChannels,
    numGlobalChannels,
    dataXLen,
    dataYLen,
    hasMetadataInput
  );

  if(firstFileMinRandProp < 0 || firstFileMinRandProp > 1)
    throw StringError("TrainingDataWriter: firstFileMinRandProp not in [0,1]: " + Global::doubleToString(firstFileMinRandProp));
  isFirstFile = true;
  if(firstFileMinRandProp >= 1.0)
    firstFileMaxRows = maxRowsPerFile;
  else
    firstFileMaxRows = maxRowsPerFile - (int)(maxRowsPerFile * (1.0-firstFileMinRandProp) * rand.nextDouble());
}



TrainingDataWriter::~TrainingDataWriter()
{
  delete writeBuffers;
}

bool TrainingDataWriter::isEmpty() const {
  return writeBuffers->curRows <= 0;
}
int64_t TrainingDataWriter::numRowsInBuffer() const {
  return writeBuffers->curRows;
}
int64_t TrainingDataWriter::numRowsWritten() const {
  return rowCount.load(std::memory_order_relaxed);
}
int64_t TrainingDataWriter::numRowsNextPolicyTranslated() const {
  return nextPolicyTranslatedCount.load(std::memory_order_relaxed);
}
int64_t TrainingDataWriter::numRowsNextPolicyLost() const {
  return nextPolicyLostCount.load(std::memory_order_relaxed);
}

void TrainingDataWriter::writeAndClearIfFull() {
  if(writeBuffers->curRows >= writeBuffers->maxRows || (isFirstFile && writeBuffers->curRows >= firstFileMaxRows)) {
    flushIfNonempty();
  }
}



void TrainingDataWriter::flushIfNonempty() {
  string resultingFilename;
  flushIfNonempty(resultingFilename);
}

bool TrainingDataWriter::flushIfNonempty(string& resultingFilename) {
  if(writeBuffers->curRows <= 0)
    return false;

  isFirstFile = false;
  //KataGame fork (abscls-3tbn): a test's checks of the rows (beforeWrite).
  if(beforeWrite)
    beforeWrite(*writeBuffers);

  if(debugOut != NULL) {
    writeBuffers->writeToTextOstream(*debugOut);
    writeBuffers->clear();
    resultingFilename = "";
  }
  else {
    resultingFilename = outputDir + "/" + Global::uint64ToHexString(rand.nextUInt64()) + ".npz";
    string tmpFilename = resultingFilename + ".tmp";
    writeBuffers->writeToZipFile(tmpFilename);
    writeBuffers->clear();
    FileUtils::rename(tmpFilename,resultingFilename);
  }
  return true;
}

void TrainingDataWriter::writeGame(const FinishedGameData& data) {
  int numMoves = (int)(data.endHist.moveHistory.size() - data.startHist.moveHistory.size());
  testAssert(numMoves >= 0);
  testAssert(data.startHist.moveHistory.size() <= data.endHist.moveHistory.size());
  testAssert(data.endHist.moveHistory.size() <= 100000000);
  testAssert(data.targetWeightByTurn.size() == numMoves);
  testAssert(data.targetWeightByTurnUnrounded.size() == numMoves);
  testAssert(data.policyTargetsByTurn.size() == numMoves);
  testAssert(data.policySurpriseByTurn.size() == numMoves);
  testAssert(data.policyEntropyByTurn.size() == numMoves);
  testAssert(data.searchEntropyByTurn.size() == numMoves);
  testAssert(data.whiteValueTargetsByTurn.size() == numMoves+1);
  testAssert(data.whiteQValueTargetsByTurn.size() == numMoves);
  testAssert(data.nnRawStatsByTurn.size() == numMoves);
  testAssert(data.reanalysisByTurn.size() == numMoves || data.reanalysisByTurn.size() == 0);

  //Some sanity checks
  {
    const ValueTargets& lastTargets = data.whiteValueTargetsByTurn[data.whiteValueTargetsByTurn.size()-1];
    if(!data.endHist.isGameFinished)
      testAssert(data.hitTurnLimit);
    else if(data.endHist.isNoResult)
      testAssert(lastTargets.win == 0.0f && lastTargets.loss == 0.0f && lastTargets.noResult == 1.0f);
    else if(data.endHist.winner == P_BLACK)
      testAssert(lastTargets.win == 0.0f && lastTargets.loss == 1.0f && lastTargets.noResult == 0.0f);
    else if(data.endHist.winner == P_WHITE)
      testAssert(lastTargets.win == 1.0f && lastTargets.loss == 0.0f && lastTargets.noResult == 0.0f);
    else
      testAssert(lastTargets.noResult == 0.0f);

    testAssert(data.finalFullArea != NULL);
    testAssert(data.finalOwnership != NULL);
    testAssert(data.finalSekiAreas != NULL);
    testAssert(data.finalWhiteScoring != NULL);
    testAssert(!data.endHist.isResignation);
  }

  //Play out all the moves in a single pass first to compute all the future board states
  vector<Board> posHistForFutureBoards;
  {
    Board board(data.startBoard);
    BoardHistory hist(data.startHist);
    Player nextPlayer = data.startPla;
    posHistForFutureBoards.push_back(board);

    int startTurnIdx = (int)data.startHist.moveHistory.size();
    for(int turnAfterStart = 0; turnAfterStart<numMoves; turnAfterStart++) {
      int turnIdx = turnAfterStart + startTurnIdx;

      Move move = data.endHist.moveHistory[turnIdx];
      testAssert(move.pla == nextPlayer);
      data.setMoveView(turnIdx, board);  //KataGame fork (abscls-il4e.11): the move in its view (moveViews)
      testAssert(hist.isLegal(board,move.loc,move.pla));
      hist.makeBoardMoveAssumeLegal(board, move.loc, move.pla, NULL);
      nextPlayer = hist.presumedNextMovePla;  //Enclosure fork: two-edge turns

      posHistForFutureBoards.push_back(board);
    }
  }

  testAssert(data.hasFullData);

  //KataGame fork (2026-10-29): AZdb's rows (program/azdb.h), from the inputs version 14: each row's latent is its
  //player's member, and its targets of the intrinsic value head come from the game's positions, members, state and
  //root outputs. Without a state, every row of the game has those targets at weight 0.
  const bool diversityRows = inputsVersion >= 14;
  AZdb::Targets intrinsicTargets;
  if(diversityRows && data.diversityState != nullptr) {
    testAssert(data.intrinsicAByTurn.size() == data.intrinsicBByTurn.size());
    testAssert(data.intrinsicAByTurn.empty() || (int)data.intrinsicAByTurn.size() == numMoves);
    AZdb::rowTargets<GameEncoding>(
      [&](int j) -> const GameRules::Position& { return posHistForFutureBoards[j].pos; }, numMoves,
      data.endHist.isGameFinished, data.diversityMembers, *data.diversityState,
      data.intrinsicAByTurn.empty() ? NULL : data.intrinsicAByTurn.data(),
      data.intrinsicBByTurn.empty() ? NULL : data.intrinsicBByTurn.data(), intrinsicTargets);
  }
  auto memberOf = [&](Player pla) { return diversityRows ? data.diversityMembers[Board::indexOfPlayer(pla)] : 0; };
  //KataGame fork (2026-10-29): only the rows of the players that train (AZdb::trains), main rows and side rows.
  auto trains = [&](Player pla) { return data.diversityTrains[Board::indexOfPlayer(pla)]; };

  Board board(data.startBoard);
  BoardHistory hist(data.startHist);
  Player nextPlayer = data.startPla;

  //Write main game rows
  int startTurnIdx = (int)data.startHist.moveHistory.size();
  for(int turnAfterStart = 0; turnAfterStart<numMoves; turnAfterStart++) {
    double targetWeight = trains(nextPlayer) ? data.targetWeightByTurn[turnAfterStart] : 0.0;
    int turnIdx = turnAfterStart + startTurnIdx;

    int64_t unreducedNumVisits = data.policyTargetsByTurn[turnAfterStart].unreducedNumVisits;
    const vector<PolicyTargetMove>* policyTarget0 = data.policyTargetsByTurn[turnAfterStart].policyTargets;
    const vector<PolicyTargetMove>* policyTarget1 = (turnAfterStart + 1 < numMoves) ? data.policyTargetsByTurn[turnAfterStart+1].policyTargets : NULL;
    bool isSidePosition = false;
    float valueTargetWeight = 1.0f;
    float tdValueTargetWeight = 1.0f;
    float leadTargetWeightFactor = 1.0f;

    ReanalysisData reanalysisData;
    if(turnAfterStart < data.reanalysisByTurn.size())
      reanalysisData = data.reanalysisByTurn[turnAfterStart];

    int numNeuralNetsBehindLatest = 0;
    if(reanalysisData.wasReanalyzed) {
      //Reanalysis searches happen after the game ends, so they use the net as of their creation rather than the net at this turn.
      numNeuralNetsBehindLatest = (int)data.changedNeuralNets.size() - reanalysisData.numNeuralNetChangesSoFar;
    }
    else {
      for(int i = 0; i<data.changedNeuralNets.size(); i++) {
        if(data.changedNeuralNets[i]->turnIdx > turnIdx) {
          numNeuralNetsBehindLatest = (int)data.changedNeuralNets.size()-i;
          break;
        }
      }
    }

    //If this position was reanalyzed and we're not using outcome targets for reanalyzed positions, then skip
    //the targets derived from the final board and the actual game continuation (ownership, final score,
    //future board positions, and the next-move policy target, which comes from the next turn's search along
    //the continuation the reanalysis search may not prefer). The value targets are still computed from the
    //game's value target array as normal - the entry at this turn is the reanalysis search's values, and
    //later turns and past positions read that array too.
    bool skipOutcomeDerivedTargets = reanalysisData.wasReanalyzed && !reanalysisData.usedOutcomeTargets;

    //KataGame fork (abscls-il4e.11): the row's position in the view of its turn's search (moveViews), the view of its
    //inputs and of its first policy target.
    data.setMoveView(turnIdx, board);
    //KataGame fork (abscls-il4e.11): with the root's views, the second policy target is the next search's policy, in
    //that search's view. The row gives the next position the view of GameInterface::viewInFrame (nextFrame): the next
    //mover's window in the row's frame, which is the next position's own view when the row's position has the rule's
    //view (so such rows are as without the root's views). Each move of the next policy goes into that view
    //(GameInterface::viewAction), and a move that the view does not hold drops out. A row whose next policy keeps no
    //move has no second policy target (its weight C28 is 0), and the writer counts it (numRowsNextPolicyLost).
    //KataGame fork (abscls-3tbn): so does a row whose kept moves' targets sum to 0. A search's policy lists each child
    //of its root, and a child's target can be 0: KataGo's policy target pruning (Search::getPlaySelectionValues) can
    //cut it to 0, and Play::extractPolicyTarget rounds each value to a whole target. When the view keeps only such
    //moves, the target is no distribution, and the trainer, which divides it by its sum, gets NaN. A policy that keeps
    //all its moves sums to 10 or more (extractPolicyTarget's scaleMaxToAtLeast).
    std::unique_ptr<Board> nextFrame;
    bool nextPolicyTranslated = false;
    vector<PolicyTargetMove> translatedTarget1;
    if(targetWeight > 0.0 && policyTarget1 != NULL && !skipOutcomeDerivedTargets && !data.moveViews.empty()) {
      const Board& next = posHistForFutureBoards[turnAfterStart + 1];
      const string frameView = GameInterface::viewInFrame<GameRules>(next.pos, board.pos);
      const string& searchView = data.moveView(turnIdx + 1);
      if(!frameView.empty()) {
        nextFrame.reset(new Board(next));
        FinishedGameData::setBoardView(*nextFrame, frameView);
      }
      if(frameView != searchView) {
        Board searched(next);
        FinishedGameData::setBoardView(searched, searchView);
        const Board& frame = nextFrame != nullptr ? *nextFrame : next;
        int64_t keptSum = 0;
        for(const PolicyTargetMove& move : *policyTarget1) {
          const int action = GameInterface::viewAction<GameRules>(
            searched.pos, Board::actionOfMoveLoc(move.loc), frame.pos);
          if(action >= 0) {
            translatedTarget1.emplace_back(Board::moveLocOfAction(action), move.policyTarget);
            keptSum += move.policyTarget;
          }
        }
        policyTarget1 = keptSum > 0 ? &translatedTarget1 : NULL;
        nextPolicyTranslated = true;
      }
    }

    while(targetWeight > 0.0) {
      if(targetWeight >= 1.0 || rand.nextBool(targetWeight)) {
        if(debugOut == NULL || rowCount.load(std::memory_order_relaxed) % debugOnlyWriteEvery == 0) {
          writeBuffers->addRow(
            board,hist,nextPlayer,
            data.startHist,
            data.endHist,
            turnIdx,
            (float)data.trainingWeight,
            unreducedNumVisits,
            policyTarget0,
            skipOutcomeDerivedTargets ? NULL : policyTarget1,
            data.policySurpriseByTurn[turnAfterStart],
            data.policyEntropyByTurn[turnAfterStart],
            data.searchEntropyByTurn[turnAfterStart],
            data.whiteValueTargetsByTurn,
            data.whiteQValueTargetsByTurn,
            turnAfterStart,
            valueTargetWeight,
            tdValueTargetWeight,
            leadTargetWeightFactor,
            data.nnRawStatsByTurn[turnAfterStart],
            skipOutcomeDerivedTargets ? NULL : &(data.endHist.getRecentBoard(0)),
            skipOutcomeDerivedTargets ? NULL : data.finalFullArea,
            skipOutcomeDerivedTargets ? NULL : data.finalOwnership,
            skipOutcomeDerivedTargets ? NULL : data.finalWhiteScoring,
            skipOutcomeDerivedTargets ? NULL : &posHistForFutureBoards,
            isSidePosition,
            numNeuralNetsBehindLatest,
            data.drawEquivalentWinsForWhite,
            data.playoutDoublingAdvantagePla,
            data.playoutDoublingAdvantage,
            data.gameHash,
            data.changedNeuralNets,
            data.hitTurnLimit,
            data.numExtraBlack,
            data.mode,
            NULL,
            rand,
            reanalysisData,
            memberOf(nextPlayer),
            nextFrame.get()
          );
          //KataGame fork (abscls-il4e.11): the rows whose second policy target the view of the row moved, and lost.
          if(nextPolicyTranslated) {
            nextPolicyTranslatedCount.fetch_add(1, std::memory_order_relaxed);
            if(policyTarget1 == NULL)
              nextPolicyLostCount.fetch_add(1, std::memory_order_relaxed);
          }
          //KataGame fork (2026-10-29): AZdb's targets of the intrinsic value head (0 without a state).
          if(!intrinsicTargets.aTarget.empty())
            writeBuffers->setLastRowIntrinsic(
              intrinsicTargets.aTarget[turnAfterStart], intrinsicTargets.aWeight[turnAfterStart],
              intrinsicTargets.bTarget[turnAfterStart], intrinsicTargets.bWeight[turnAfterStart]);
          //Enclosure fork (owner, 2026-10-04): RGSC's regret target, set by the self-play loop after the game.
          if(turnAfterStart < (int)data.regretByTurn.size())
            writeBuffers->setLastRowRegret(data.regretByTurn[turnAfterStart]);
          //Enclosure fork (2026-10-11): the swing regret target and the game's restart source.
          if(turnAfterStart < (int)data.swingByTurn.size())
            writeBuffers->setLastRowSwing(data.swingByTurn[turnAfterStart]);
          writeBuffers->setLastRowRgscSource(data.rgscSource);
          writeAndClearIfFull();
        }
        rowCount.fetch_add(1, std::memory_order_relaxed);
      }
      targetWeight -= 1.0;
    }


    Move move = data.endHist.moveHistory[turnIdx];
    testAssert(move.pla == nextPlayer);
    testAssert(hist.isLegal(board,move.loc,move.pla));
    hist.makeBoardMoveAssumeLegal(board, move.loc, move.pla, NULL);
    nextPlayer = hist.presumedNextMovePla;  //Enclosure fork: two-edge turns
  }

  //Write side rows
  vector<ValueTargets> whiteValueTargetsBuf(1);
  vector<QValueTargets> whiteQValueTargetsBuf(1);
  for(int i = 0; i<data.sidePositions.size(); i++) {
    SidePosition* sp = data.sidePositions[i];

    double targetWeight = trains(sp->pla) ? sp->targetWeight : 0.0;
    while(targetWeight > 0.0) {
      if(targetWeight >= 1.0 || rand.nextBool(targetWeight)) {
        if(debugOut == NULL || rowCount.load(std::memory_order_relaxed) % debugOnlyWriteEvery == 0) {

          //KataGame fork (abscls-il4e.11): the side position's index in the game's moves from its turn number. Its
          //history starts again after a move in a view (the root's views in self-play), and then holds fewer moves, but
          //the same turn number. The row's C56, its history's first turn number, stays the game's.
          int turnIdx = (int)(sp->hist.getCurrentTurnNumber() - data.endHist.initialTurnNumber);
          testAssert(turnIdx >= data.startHist.moveHistory.size());
          std::unique_ptr<BoardHistory> spHist;
          if(sp->hist.initialTurnNumber != data.endHist.initialTurnNumber) {
            spHist.reset(new BoardHistory(sp->hist));
            spHist->setInitialTurnNumber(data.endHist.initialTurnNumber);
          }
          whiteValueTargetsBuf[0] = sp->whiteValueTargets;
          whiteQValueTargetsBuf[0] = sp->whiteQValueTargets;
          bool isSidePosition = true;
          int numNeuralNetsBehindLatest = (int)data.changedNeuralNets.size() - sp->numNeuralNetChangesSoFar;
          float valueTargetWeight = 1.0f;
          float tdValueTargetWeight = 1.0f;
          float leadTargetWeightFactor = 1.0f;

          writeBuffers->addRow(
            sp->board,spHist != nullptr ? *spHist : sp->hist,sp->pla,
            data.startHist,
            data.endHist, // actual game ending hist, even for side position
            turnIdx,
            (float)data.trainingWeight,
            sp->unreducedNumVisits,
            &(sp->policyTarget),
            NULL,
            sp->policySurprise,
            sp->policyEntropy,
            sp->searchEntropy,
            whiteValueTargetsBuf,
            whiteQValueTargetsBuf,
            0,
            valueTargetWeight,
            tdValueTargetWeight,
            leadTargetWeightFactor,
            sp->nnRawStats,
            NULL,
            NULL,
            NULL,
            NULL,
            NULL,
            isSidePosition,
            numNeuralNetsBehindLatest,
            data.drawEquivalentWinsForWhite,
            sp->playoutDoublingAdvantagePla,
            sp->playoutDoublingAdvantage,
            data.gameHash,
            data.changedNeuralNets,
            data.hitTurnLimit, // actual game hit turn limit
            data.numExtraBlack,
            data.mode,
            NULL,
            rand,
            ReanalysisData(),
            memberOf(sp->pla)  //KataGame fork: the side position's player's latent, and no intrinsic targets
          );
          //Enclosure fork (2026-10-11): the game's RGSC restart source, as on its other rows.
          writeBuffers->setLastRowRgscSource(data.rgscSource);
          writeAndClearIfFull();
        }
        rowCount.fetch_add(1, std::memory_order_relaxed);
      }
      targetWeight -= 1.0;
    }

  }

}
