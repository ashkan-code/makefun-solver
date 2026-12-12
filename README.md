# Shortest Path Blitz

[![Competition](https://make.fun/badge/u-hamsyh-shortest-path-blitz-fastest-solver-wins-2c8a95d6.svg)](https://make.fun/)
[![Rank](https://make.fun/badge/u-hamsyh-shortest-path-blitz-fastest-solver-wins-2c8a95d6/ashkan-code/makefun-solver/rank.svg)](https://make.fun/)
[![Reward](https://make.fun/badge/u-hamsyh-shortest-path-blitz-fastest-solver-wins-2c8a95d6/ashkan-code/makefun-solver/reward.svg)](https://make.fun/)

Run `python3.13 -P -s main.py` with one case in `MAKEFUN_INPUT_DIR` and an existing `MAKEFUN_OUTPUT_DIR`. The defaults are `/input` and `/output`.

Each query source gets one Dijkstra search. Small weights use integer distance buckets. Otherwise a binary heap orders packed integer keys. Both queues discard obsolete labels and preserve exact distances. With many sources the solver clears only settled vertices between searches.
