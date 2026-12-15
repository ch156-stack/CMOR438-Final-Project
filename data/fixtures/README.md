# Synthetic NBA game log

`nba-game-log.csv` contains 82 constructed regular-season games for one team.
Its first 20 games include 15 wins. The season ends with 45 wins. The NBA
fixture config uses this file to verify snapshot construction and the
win-rate baseline. Setup, smoke checks, and snapshot tests use it without
accessing downloaded data.
