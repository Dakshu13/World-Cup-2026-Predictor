# FIFA World Cup 2026: team strength ranking

## Why I built it

I wanted to apply Python and SQL to a tournament I was curious about.


A pipeline that loads team and player data into SQLite, explores it, engineers features and ranks teams by a **hand-weighted strength score**. It was built before the tournament.

This is a ranking, not a trained prediction model. The data holds no match outcomes suitable for learning the weights, so they are chosen by hand. An earlier version trained a Random Forest on a target derived from the same score, which was circular, and it has been removed.

## Data
A small hand-built dataset: 58 teams, 69 players and 16 head-to-head records (not yet used in the score).

## Method
1. Features: FIFA ranking, qualifier points, recent form, win rate, goals per match, squad ratings and World Cup experience.
2. Score: weighted sum, scaled to 0-100 (`features.py`).
3. Stress test: each weight is varied by up to 50% over 5,000 runs to see how often a team stays in the top 16 (`rank.py`).

![Strength ranking](strength_ranking.png)

Most of the top 16 stays there under different weights. Morocco, in 16th place, does so in only 45% of runs.

## Run
```bash
pip install pandas numpy matplotlib seaborn
python setupdatabase.py
python eda.py
python features.py
python rank.py
```

## Limitations
- Weights are a judgement call and have not been validated against match results.
- Squad data covers only some players, and missing team averages are filled with the median.
