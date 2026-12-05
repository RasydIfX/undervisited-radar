# Undervisited Radar

A program that reads one snapshot of Roblox game records and writes a ranked
shortlist of the games most likely to pass 100,000 total visits within the
30 days after the snapshot.

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout" ($500 USDC escrowed).

## How it works

For each game under 25,000 visits (the only eligible ones), `main.py`
computes a score from the shape of its 14-day history:

- **Sustained growth wins.** The score rewards a smooth ramp over the whole
  window (growth slope over the days the game has data for, growth holding
  up in the last five days, the share of days visits rose, trailing days
  spent elevated) and a recent daily level close to the rate the game needs
  to reach 100,000 visits.
- **Spikes and fades lose.** A game whose last day is far below its max
  (a one-day spike that already faded) and any game 120 days or older are
  rejected outright — neither ever broke out in the practice data. Fresh
  launches get a penalty, because most of them fizzle.
- **Staying power matters.** Favorites share and session length nudge the
  score up: they are the noisy signal that a game's growth will last.
- **Flat weeks answer empty.** The platform drift (log slope of total daily
  visits across all games) tells the week kind: on a week where nothing
  breaks out, an empty list scores 1 and any pick scores 0.
- **Short lists on quiet weeks.** Picks are cut off by score, so a week
  with only a couple of breakouts gets a short list and a viral week gets
  up to 10 — extra wrong picks cost points. If no game clears the cutoff
  on a breakout week, the single best-ranked game is still answered.

The weights were fitted on the 12 practice snapshots in the kit (average of
the best-scoring weight sets from a random search). On the 13 public
examples it passes every case: 100/100 points.

## Run it

```sh
python3 main.py <snapshot.json> <answer.json>   # one file
python3 main.py                                 # /input/*.in -> /output/*.out
```

Input: one JSON object `{"snapshot_date": "YYYY-MM-DD", "games": [...]}`.
Output: `{"ranked": ["g123", ...]}` — at most 10 eligible game ids,
likeliest first (or an empty list). Python 3.13, standard library only,
no network, fully deterministic, ~0.07 s per snapshot.
