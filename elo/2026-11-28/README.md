# Elo tournament 2026-11-28

Every bot model against every other, in every game mode, in the Rust engine. 38250 games, 10 agents. Made by `scripts/elo-tournament.ts` at commit 0143646; reproduce with `npm run elo-tournament -- --out <new folder>` (the same seeds give the same games).

## Method

- Round robin: every pair of agents plays the same map seeds (1800000000 upward) in every mode. Every map is played twice, the two models swapping seats. In a game the two models take alternate seats of a free-for-all and every seat plays for itself, as in training.
- Who won: the side of the seat the engine declares winner; a game still running at the turn cap goes to the side of the highest-scoring seat.
- Rating: Bradley-Terry maximum likelihood over all games of a mode at once, so the order of games does not matter. Elo scale (400 points = 10:1 odds), greedy-v1 = 1200 in every table (where data/ratings.json puts it), so a rating says how far an agent is from greedy-v1 in that mode. "Overall" is one fit over the games of all modes, every mode counting the same (a game of a mode with fewer games per pair weighs more); its other columns are averaged the same way.
- Interval: 95%, from 1000 refits on map seeds drawn with replacement (all games on a map go in or out together), each centred on the mean of the learned agents.
- Points: the agent's share of all points in its games. Finish: the finish score of training (#124). Won by the mode's rule: games it won that ended by the mode's own rule (conquest in domination), not at the turn cap, as a share of all its games.
- An agent that never won is held at a finite rating only by the fit's prior (one virtual win and one virtual loss per agent, spread over the others); its rating is an upper bound and is marked "at most".

## Setup

| mode | players | map | map type | turn cap | games per pair | games played |
|---|--:|---|---|--:|--:|--:|
| perfection | 4 | 16x16 | continents | 30 (the mode's own end) | 200 | 9000 |
| glory | 4 | 16x16 | drylands | 150 | 200 | 9000 |
| might | 4 | 16x16 | drylands | 150 | 200 | 9000 |
| domination | 4 | 16x16 | drylands | 150 | 200 | 9000 |
| creative | 8 | 20x20 | drylands | 150 | 50 | 2250 |

Left out: nobody.

## Rating by mode

Rating, with the place in that mode in brackets. Every column is its own fit with greedy-v1 at 1200: compare places and gaps across columns, not levels.

| agent | overall | perfection | glory | might | domination | creative |
|---|--:|--:|--:|--:|--:|--:|
| greedy-full-probe-perf-r15-lean | 1859 (1) | 1671 (1) | 1785 (2) | 2084 (1) | 2083 (1) | 2129 (1) |
| rl-econ-level | 1848 (2) | 1654 (2) | 1788 (1) | 2074 (2) | 2070 (2) | 2107 (3) |
| greedy-full-probe-perf-r15 | 1843 (3) | 1635 (3) | 1782 (3) | 2073 (3) | 2070 (3) | 2107 (4) |
| greedy-full-probe-perf | 1837 (4) | 1602 (5) | 1777 (4) | 2069 (4) | 2070 (4) | 2125 (2) |
| greedy-full-combo-perf | 1828 (5) | 1605 (4) | 1774 (5) | 2065 (5) | 2064 (6) | 2090 (6) |
| greedy-full-probe | 1826 (6) | 1594 (6) | 1768 (6) | 2061 (6) | 2065 (5) | 2100 (5) |
| greedy-full-combo | 1739 (7) | 1549 (7) | 1673 (7) | 1951 (7) | 1951 (7) | 2024 (7) |
| greedy-full-economy | 1699 (8) | 1501 (8) | 1667 (8) | 1918 (8) | 1920 (8) | 1942 (8) |
| greedy-v1 | 1200 (9) | 1200 (9) | 1200 (9) | 1200 (9) | 1200 (9) | 1200 (9) |
| random-v1 | 241 (10) | 455 (10) | at most 228 (10) | at most 269 (10) | at most 269 (10) | at most 514 (10) |

## Overall

| # | agent | rating | 95% interval | games | won | points | finish | won by the mode's rule | mean turns | data/ratings.json |
|--:|---|--:|---|--:|--:|--:|--:|--:|--:|--:|
| 1 | greedy-full-probe-perf-r15-lean | 1859 | 1846 to 1873 | 7650 | 66.9% | 58.7% | 62.5% | 59.9% | 50 |  |
| 2 | rl-econ-level | 1848 | 1834 to 1862 | 7650 | 65.5% | 58.1% | 61.6% | 58.2% | 51 |  |
| 3 | greedy-full-probe-perf-r15 | 1843 | 1832 to 1854 | 7650 | 64.9% | 58.0% | 61.4% | 58.1% | 50 |  |
| 4 | greedy-full-probe-perf | 1837 | 1827 to 1848 | 7650 | 64.2% | 58.0% | 60.7% | 57.2% | 50 |  |
| 5 | greedy-full-combo-perf | 1828 | 1817 to 1841 | 7650 | 63.0% | 57.3% | 60.1% | 56.8% | 50 |  |
| 6 | greedy-full-probe | 1826 | 1817 to 1838 | 7650 | 62.8% | 57.2% | 59.8% | 55.8% | 50 |  |
| 7 | greedy-full-combo | 1739 | 1725 to 1753 | 7650 | 51.8% | 52.1% | 51.5% | 47.5% | 49 |  |
| 8 | greedy-full-economy | 1699 | 1683 to 1715 | 7650 | 47.0% | 49.6% | 48.1% | 43.5% | 48 |  |
| 9 | greedy-v1 | 1200 | 1161 to 1233 | 7650 | 13.8% | 31.9% | 22.2% | 13.4% | 45 | 1147 |
| 10 | random-v1 | 241 | 55 to 353 | 7650 | 0.0% | 19.1% | 12.0% | 0.0% | 45 | 192 |

## perfection

| # | agent | rating | 95% interval | games | won | points | finish | won by the mode's rule | mean turns | data/ratings.json |
|--:|---|--:|---|--:|--:|--:|--:|--:|--:|--:|
| 1 | greedy-full-probe-perf-r15-lean | 1671 | 1649 to 1694 | 1800 | 68.9% | 55.7% | 59.5% | 68.9% | 30 |  |
| 2 | rl-econ-level | 1654 | 1639 to 1671 | 1800 | 66.9% | 55.2% | 58.4% | 66.9% | 30 |  |
| 3 | greedy-full-probe-perf-r15 | 1635 | 1621 to 1651 | 1800 | 64.4% | 54.8% | 57.2% | 64.4% | 30 |  |
| 4 | greedy-full-combo-perf | 1605 | 1589 to 1623 | 1800 | 60.6% | 54.6% | 55.3% | 60.6% | 30 |  |
| 5 | greedy-full-probe-perf | 1602 | 1588 to 1618 | 1800 | 60.2% | 54.4% | 55.1% | 60.2% | 30 |  |
| 6 | greedy-full-probe | 1594 | 1578 to 1613 | 1800 | 59.2% | 54.2% | 54.6% | 59.2% | 30 |  |
| 7 | greedy-full-combo | 1549 | 1531 to 1569 | 1800 | 53.3% | 52.7% | 51.7% | 53.3% | 30 |  |
| 8 | greedy-full-economy | 1501 | 1476 to 1523 | 1800 | 47.1% | 50.9% | 48.6% | 47.1% | 30 |  |
| 9 | greedy-v1 | 1200 | 1152 to 1241 | 1800 | 19.2% | 41.1% | 34.6% | 19.2% | 30 | 1147 |
| 10 | random-v1 | 455 | 278 to 564 | 1800 | 0.2% | 26.4% | 25.1% | 0.2% | 30 | 192 |

## glory

| # | agent | rating | 95% interval | games | won | points | finish | won by the mode's rule | mean turns | data/ratings.json |
|--:|---|--:|---|--:|--:|--:|--:|--:|--:|--:|
| 1 | rl-econ-level | 1788 | 1765 to 1811 | 1800 | 65.3% | 55.7% | 64.0% | 65.3% | 25 |  |
| 2 | greedy-full-probe-perf-r15-lean | 1785 | 1765 to 1806 | 1800 | 64.8% | 55.8% | 63.6% | 64.8% | 25 |  |
| 3 | greedy-full-probe-perf-r15 | 1782 | 1763 to 1801 | 1800 | 64.5% | 55.6% | 63.3% | 64.5% | 25 |  |
| 4 | greedy-full-probe-perf | 1777 | 1760 to 1795 | 1800 | 63.9% | 55.8% | 62.7% | 63.9% | 25 |  |
| 5 | greedy-full-combo-perf | 1774 | 1758 to 1791 | 1800 | 63.4% | 55.3% | 62.3% | 63.4% | 25 |  |
| 6 | greedy-full-probe | 1768 | 1748 to 1788 | 1800 | 62.7% | 55.2% | 61.6% | 62.7% | 25 |  |
| 7 | greedy-full-combo | 1673 | 1652 to 1694 | 1800 | 50.7% | 52.0% | 50.6% | 50.7% | 26 |  |
| 8 | greedy-full-economy | 1667 | 1648 to 1687 | 1800 | 49.9% | 51.1% | 49.9% | 49.9% | 26 |  |
| 9 | greedy-v1 | 1200 | 1129 to 1252 | 1800 | 14.7% | 38.8% | 17.6% | 14.7% | 26 | 1147 |
| 10 | random-v1 | at most 228 | never won | 1800 | 0.0% | 24.7% | 4.4% | 0.0% | 26 | 192 |

## might

| # | agent | rating | 95% interval | games | won | points | finish | won by the mode's rule | mean turns | data/ratings.json |
|--:|---|--:|---|--:|--:|--:|--:|--:|--:|--:|
| 1 | greedy-full-probe-perf-r15-lean | 2084 | 2063 to 2107 | 1800 | 66.8% | 60.0% | 64.0% | 60.6% | 51 |  |
| 2 | rl-econ-level | 2074 | 2055 to 2097 | 1800 | 65.6% | 59.3% | 63.1% | 59.4% | 51 |  |
| 3 | greedy-full-probe-perf-r15 | 2073 | 2056 to 2095 | 1800 | 65.5% | 59.0% | 63.1% | 59.8% | 51 |  |
| 4 | greedy-full-probe-perf | 2069 | 2052 to 2091 | 1800 | 64.9% | 59.0% | 62.9% | 60.1% | 50 |  |
| 5 | greedy-full-combo-perf | 2065 | 2047 to 2086 | 1800 | 64.4% | 58.7% | 62.3% | 59.2% | 50 |  |
| 6 | greedy-full-probe | 2061 | 2043 to 2083 | 1800 | 64.0% | 58.2% | 61.8% | 58.7% | 50 |  |
| 7 | greedy-full-combo | 1951 | 1928 to 1979 | 1800 | 50.4% | 51.2% | 50.9% | 47.6% | 49 |  |
| 8 | greedy-full-economy | 1918 | 1895 to 1945 | 1800 | 46.6% | 49.0% | 47.5% | 44.1% | 49 |  |
| 9 | greedy-v1 | 1200 | 1087 to 1279 | 1800 | 11.8% | 29.1% | 17.3% | 11.4% | 43 | 1147 |
| 10 | random-v1 | at most 269 | never won | 1800 | 0.0% | 16.5% | 7.1% | 0.0% | 41 | 192 |

## domination

| # | agent | rating | 95% interval | games | won | points | finish | won by the mode's rule | mean turns | data/ratings.json |
|--:|---|--:|---|--:|--:|--:|--:|--:|--:|--:|
| 1 | greedy-full-probe-perf-r15-lean | 2083 | 2060 to 2109 | 1800 | 66.7% | 60.8% | 63.9% | 59.3% | 57 |  |
| 2 | rl-econ-level | 2070 | 2048 to 2096 | 1800 | 65.2% | 59.9% | 62.4% | 57.4% | 57 |  |
| 3 | greedy-full-probe-perf-r15 | 2070 | 2052 to 2093 | 1800 | 65.2% | 60.0% | 62.8% | 58.9% | 56 |  |
| 4 | greedy-full-probe-perf | 2070 | 2054 to 2090 | 1800 | 65.1% | 59.8% | 62.3% | 57.8% | 56 |  |
| 5 | greedy-full-probe | 2065 | 2047 to 2087 | 1800 | 64.5% | 59.1% | 61.8% | 58.0% | 54 |  |
| 6 | greedy-full-combo-perf | 2064 | 2045 to 2086 | 1800 | 64.4% | 59.5% | 62.2% | 58.3% | 55 |  |
| 7 | greedy-full-combo | 1951 | 1929 to 1974 | 1800 | 50.4% | 51.0% | 50.7% | 46.1% | 54 |  |
| 8 | greedy-full-economy | 1920 | 1900 to 1945 | 1800 | 46.8% | 48.7% | 47.6% | 42.8% | 54 |  |
| 9 | greedy-v1 | 1200 | 1087 to 1280 | 1800 | 11.8% | 26.4% | 18.3% | 11.4% | 49 | 1147 |
| 10 | random-v1 | at most 269 | never won | 1800 | 0.0% | 14.9% | 8.1% | 0.0% | 47 | 192 |

## creative

| # | agent | rating | 95% interval | games | won | points | finish | won by the mode's rule | mean turns | data/ratings.json |
|--:|---|--:|---|--:|--:|--:|--:|--:|--:|--:|
| 1 | greedy-full-probe-perf-r15-lean | 2129 | 2097 to 2169 | 450 | 67.3% | 61.4% | 61.4% | 45.8% | 87 |  |
| 2 | greedy-full-probe-perf | 2125 | 2102 to 2155 | 450 | 66.9% | 61.2% | 60.7% | 44.0% | 87 |  |
| 3 | rl-econ-level | 2107 | 2078 to 2139 | 450 | 64.7% | 60.3% | 59.9% | 42.0% | 91 |  |
| 4 | greedy-full-probe-perf-r15 | 2107 | 2082 to 2136 | 450 | 64.7% | 60.5% | 60.4% | 43.1% | 88 |  |
| 5 | greedy-full-probe | 2100 | 2073 to 2133 | 450 | 63.8% | 59.5% | 59.3% | 40.2% | 92 |  |
| 6 | greedy-full-combo-perf | 2090 | 2057 to 2126 | 450 | 62.4% | 58.5% | 58.6% | 42.4% | 87 |  |
| 7 | greedy-full-combo | 2024 | 1993 to 2056 | 450 | 54.2% | 53.5% | 53.6% | 40.0% | 84 |  |
| 8 | greedy-full-economy | 1942 | 1896 to 1986 | 450 | 44.7% | 48.1% | 47.2% | 33.8% | 83 |  |
| 9 | greedy-v1 | 1200 | 1124 to 1287 | 450 | 11.3% | 24.1% | 23.4% | 10.4% | 79 | 1147 |
| 10 | random-v1 | at most 514 | never won | 450 | 0.0% | 13.0% | 15.3% | 0.0% | 82 | 192 |

The last column is the rating in data/ratings.json when this run was made (mostly 2-player games on 11x11, another method of counting; see scripts/elo.ts). The pairwise results are in ratings.json (`matrix`) and on the dashboard (`npm run elo-dashboard`).
