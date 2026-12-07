"""The table of Sequential Halving's schedule, which testrootviews checks RootViews::halvingSchedule against
(abscls-il4e.12).

The table comes from mctx's own code: get_sequence_of_considered_visits below is DeepMind's mctx
(mctx/_src/seq_halving.py, https://github.com/google-deepmind/mctx, Apache License 2.0, Copyright 2021 DeepMind
Technologies Limited), as it is there. phases() runs the same loop and records each phase's number of considered actions
and where the phase starts in the sequence. The script checks that both give the same sequence.

For each m (the candidates, 1 to 8) and n (the budget, 1 to 600), the sequence is replayed with the candidates in a
fixed rank (candidate 0 the best): each simulation goes to the best candidate whose visits are the sequence's considered visit
count, as mctx's Sequential Halving selects among the actions with that count. A line of the table is

    m n c:v0,v1,...;c:v0,...

each phase as its number of considered actions c and the new visits of each of the first c candidates in that phase.
The phases of 2 at the end form one entry: the halving's last round of two. The script prints the table's FNV-1a
digest (64 bits) and, with --table, the table itself. testrootviews computes the same table (its own copy of this
loop) and checks its digest against the one that this script prints.

    python3 tests/halvingschedule.py [--table]
"""

import math
import sys


def get_sequence_of_considered_visits(max_num_considered_actions,
                                      num_simulations):
  """Returns a sequence of visit counts considered by Sequential Halving.

  Sequential Halving is a "pure exploration" algorithm for bandits, introduced
  in "Almost Optimal Exploration in Multi-Armed Bandits":
  http://proceedings.mlr.press/v28/karnin13.pdf

  The visit counts allows to implement Sequential Halving by selecting the best
  action from the actions with the currently considered visit count.

  Args:
   max_num_considered_actions: The maximum number of considered actions.
     The `max_num_considered_actions` can be smaller than the number of
     actions.
   num_simulations: The total simulation budget.

  Returns:
    A tuple with visit counts. Length `num_simulations`.
  """
  if max_num_considered_actions <= 1:
    return tuple(range(num_simulations))
  log2max = int(math.ceil(math.log2(max_num_considered_actions)))
  sequence = []
  visits = [0] * max_num_considered_actions
  num_considered = max_num_considered_actions
  while len(sequence) < num_simulations:
    num_extra_visits = max(1, int(num_simulations / (log2max * num_considered)))
    for _ in range(num_extra_visits):
      sequence.extend(visits[:num_considered])
      for i in range(num_considered):
        visits[i] += 1
    # Halving the number of considered actions.
    num_considered = max(2, num_considered // 2)
  return tuple(sequence[:num_simulations])


def phases(m, n):
    """mctx's loop above, which also records each phase: (its considered actions, where it starts in the sequence)."""
    if m <= 1:
        return list(range(n)), [(1, 0)]
    log2max = int(math.ceil(math.log2(m)))
    sequence = []
    starts = []
    visits = [0] * m
    num_considered = m
    while len(sequence) < n:
        starts.append((num_considered, len(sequence)))
        num_extra_visits = max(1, int(n / (log2max * num_considered)))
        for _ in range(num_extra_visits):
            sequence.extend(visits[:num_considered])
            for i in range(num_considered):
                visits[i] += 1
        num_considered = max(2, num_considered // 2)
    return sequence[:n], [(c, s) for c, s in starts if s < n]


def line(m, n):
    sequence, starts = phases(m, n)
    assert tuple(sequence) == get_sequence_of_considered_visits(m, n)
    # The replay in a fixed rank: each simulation to the first candidate with the considered visit count.
    visits = [0] * m
    ends = [s for _, s in starts[1:]] + [n]
    entries = []
    for (c, start), end in zip(starts, ends):
        before = list(visits)
        for considered in sequence[start:end]:
            visits[visits.index(considered)] += 1
        new = [visits[i] - before[i] for i in range(c)]
        if c == 2 and entries and entries[-1][0] == 2:
            entries[-1] = (2, [entries[-1][1][0] + new[0], entries[-1][1][1] + new[1]])
        else:
            entries.append((c, new))
    return f"{m} {n} " + ";".join(f"{c}:" + ",".join(str(v) for v in new) for c, new in entries)


def fnv1a64(text):
    h = 0xcbf29ce484222325
    for b in text.encode():
        h ^= b
        h = (h * 0x100000001b3) & 0xffffffffffffffff
    return h


def main():
    table = "".join(line(m, n) + "\n" for m in range(1, 9) for n in range(1, 601))
    if "--table" in sys.argv[1:]:
        sys.stdout.write(table)
    print(f"{fnv1a64(table):016x}")


if __name__ == "__main__":
    main()
