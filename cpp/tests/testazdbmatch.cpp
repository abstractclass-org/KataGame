// KataGame fork (abscls-hqyw.17): AZdb's match of a game by its start (program/azdbleague.h, startMatch) and the rows
// that train (trains), the same for every game. A start from people's positions or a hint position takes PSRO-NASH's
// draw with the setting diversityHumanStartsDrawMembers and is member 0 against itself without it. A restart from
// RGSC's buffer is member 0 against itself either way. A start that does not draw takes nothing from the generator, so
// the games from the normal start draw as before. Every exact start trains both players' rows, also with the
// matchmaker's members. In a game from the normal start, without diversityMember0TrainsAlways only the chooser's rows
// train, and with it member 0's rows train too where another member chose. The league's own tests (the engine
// repository's games/blueprints/tests/test_azdb_league.py, through the rules binding) check that it takes nothing
// from an exact start.

#include "../tests/tests.h"

#include "../program/azdbleague.h"

//------------------------
#include "../core/using.h"
//------------------------

namespace {

bool sameMatch(const AZdb::Match& a, const AZdb::Match& b) {
  return a.chooser == b.chooser && a.chooserPlayer == b.chooserPlayer && a.members[0] == b.members[0] &&
         a.members[1] == b.members[1];
}

bool memberZeroAlone(const AZdb::Match& m) {
  return m.chooser == 0 && m.chooserPlayer == 0 && m.members[0] == 0 && m.members[1] == 0;
}

}  // namespace

void Tests::runAZdbMatchTests() {
  cout << "Running AZdb's matches by start and the rows that train" << endl;
  // A table with results, so that the choosers meet mixtures of several members.
  AZdb::Payoff payoff;
  payoff.add(1, 0, 1.0);
  payoff.add(0, 1, 0.0);
  payoff.add(2, 1, 0.5);
  payoff.add(3, 0, 1.0);
  payoff.add(4, 2, 0.0);
  const int n = 2000;

  // Every kind of start in turn, from one generator, with the setting off and on. A start that draws takes the draw
  // that drawMatch makes from a second generator of the same seed, so a start that does not draw takes nothing from
  // the generator.
  const AZdb::Start starts[3] = {AZdb::Start::NORMAL, AZdb::Start::BUFFER, AZdb::Start::PEOPLE};
  for(bool peopleDraw : {false, true}) {
    Rand rand("azdb starts"), reference("azdb starts");
    int drawn[3] = {0, 0, 0};
    int peopleWithOtherMembers = 0;
    int peopleChoosers[AZdb::NUM_MEMBERS] = {};
    for(int k = 0; k < 3 * n; k++) {
      const AZdb::Start start = starts[k % 3];
      const AZdb::Match m = AZdb::startMatch(payoff, rand, start, peopleDraw);
      testAssert(m.exactStart == (start != AZdb::Start::NORMAL));
      const bool draws = start == AZdb::Start::NORMAL || (start == AZdb::Start::PEOPLE && peopleDraw);
      if(draws) {
        testAssert(sameMatch(m, AZdb::drawMatch(payoff, reference)));
        drawn[k % 3]++;
      }
      else
        testAssert(memberZeroAlone(m));
      if(start == AZdb::Start::PEOPLE && peopleDraw) {
        peopleWithOtherMembers += m.members[0] != 0 || m.members[1] != 0;
        peopleChoosers[m.chooser]++;
      }
    }
    testAssert(drawn[0] == n && drawn[1] == 0 && drawn[2] == (peopleDraw ? n : 0));
    if(peopleDraw) {
      testAssert(peopleWithOtherMembers > 0);
      for(int i = 0; i < AZdb::NUM_MEMBERS; i++)
        testAssert(peopleChoosers[i] > 0);
    }
    cout << (peopleDraw ? "with" : "without") << " diversityHumanStartsDrawMembers: " << drawn[0]
         << " normal starts drawn, " << drawn[2] << " of " << n << " people's starts drawn ("
         << peopleWithOtherMembers << " with another member than 0), 0 of " << n << " restarts drawn" << endl;
  }

  // The rows that train, game by game: members, chooser, its player, whether the game is from an exact start, then the
  // trainers without and with diversityMember0TrainsAlways.
  struct Case {
    int members[2];
    int chooser;
    int chooserPlayer;
    bool exactStart;
    bool without[2];
    bool with[2];
  };
  const Case cases[] = {
    {{3, 1}, 3, 0, false, {true, false}, {true, false}},  // member 0 does not play
    {{2, 0}, 2, 0, false, {true, false}, {true, true}},   // member 0 as the second player, against chooser 2
    {{0, 4}, 4, 1, false, {false, true}, {true, true}},   // member 0 as the first player, against chooser 4
    {{4, 4}, 4, 1, false, {true, true}, {true, true}},    // the chooser against itself
    {{0, 0}, 0, 0, true, {true, true}, {true, true}},     // member 0 against itself (restartMatch)
    {{3, 1}, 3, 0, true, {true, true}, {true, true}},     // a people's start with the matchmaker's members
    {{0, 4}, 4, 1, true, {true, true}, {true, true}},     // the same, with member 0 against chooser 4
  };
  for(const Case& c : cases) {
    AZdb::Match m;
    m.members[0] = c.members[0];
    m.members[1] = c.members[1];
    m.chooser = c.chooser;
    m.chooserPlayer = c.chooserPlayer;
    m.exactStart = c.exactStart;
    for(int p = 0; p < 2; p++) {
      testAssert(AZdb::trains(m, p, false) == c.without[p]);
      testAssert(AZdb::trains(m, p, true) == c.with[p]);
    }
  }
  testAssert(AZdb::trains(AZdb::restartMatch(), 0, false) && AZdb::trains(AZdb::restartMatch(), 1, false));

  // Over PSRO-NASH's draws from the normal start: the chooser's player trains either way. Without the setting the other
  // player trains only as the chooser itself, and with it also as member 0. The same draws as a start from people's
  // positions train both players either way. The draws read a table of equal results, whose mixtures over the members
  // 0 to i are uniform: in the table above, member 1 beats member 0 from either side, so no mixture holds member 0 and
  // the setting would add no row.
  AZdb::Payoff equal;
  Rand normalRand("azdb trains"), peopleRand("azdb trains");
  int member0Added = 0;
  int otherTrains = 0;
  for(int k = 0; k < n; k++) {
    const AZdb::Match m = AZdb::startMatch(equal, normalRand, AZdb::Start::NORMAL, true);
    const int other = 1 - m.chooserPlayer;
    testAssert(AZdb::trains(m, m.chooserPlayer, false) && AZdb::trains(m, m.chooserPlayer, true));
    testAssert(AZdb::trains(m, other, false) == (m.members[other] == m.chooser));
    testAssert(AZdb::trains(m, other, true) == (m.members[other] == m.chooser || m.members[other] == 0));
    member0Added += AZdb::trains(m, other, true) && !AZdb::trains(m, other, false);
    otherTrains += AZdb::trains(m, other, false);
    const AZdb::Match people = AZdb::startMatch(equal, peopleRand, AZdb::Start::PEOPLE, true);
    testAssert(sameMatch(people, m) && people.exactStart);
    for(int p = 0; p < 2; p++)
      testAssert(AZdb::trains(people, p, false) && AZdb::trains(people, p, true));
  }
  testAssert(member0Added > 0 && otherTrains < n);
  cout << "from the normal start, the other player's rows train in " << otherTrains << " of " << n
       << " drawn games, and with diversityMember0TrainsAlways in " << otherTrains + member0Added
       << "; from people's positions with the same members, both players' rows train in all " << n << endl;
}
