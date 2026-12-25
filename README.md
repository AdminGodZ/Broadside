<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
    <img src="assets/banner-light.svg" alt="Broadside, an exact Battleship engine" width="100%">
  </picture>
</p>

<p align="center">
  <b>A Battleship engine that weighs every possible fleet on every shot.</b><br>
  Rust · exact Bayesian inference · a small neural network · endgame search · learns its opponent · plays in the browser
</p>

<p align="center">
  <a href="#play-it">Play it</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#how-strong-is-it">How strong is it</a> ·
  <a href="#commands">Commands</a> ·
  <a href="#roadmap">Roadmap</a>
</p>

---

<table>
<tr>
<td align="center" width="25%"><h3>43.6</h3>mean shots to sink a random fleet</td>
<td align="center" width="25%"><h3>30,093,975,536</h3>fleet layouts, all counted on every turn</td>
<td align="center" width="25%"><h3>~47 ms</h3>the full posterior of an empty board, one core</td>
<td align="center" width="25%"><h3>1.2</h3>shots per game better than the classic density bot</td>
</tr>
</table>

## Play it

**Online:** play at [broadside.admingod.ch](https://broadside.admingod.ch), or download the command-line
engine for macOS, Windows or Linux from the [latest release](https://github.com/AdminGodZ/Broadside/releases/latest).
From version 0.4.1 on, `gh attestation verify FILE --repo AdminGodZ/Broadside` proves that a download was
built from this source.

**In the browser.** The whole engine compiles to WebAssembly and runs on your device, no server
needed. The game is the website's `/play` page; the build also folds it into one self-contained file
that works offline (the site's *Save it for offline play*):

```sh
cd site && npm ci && npm run build   # dist/play/ for the site, dist/broadside.html offline
open dist/broadside.html
```

Place your fleet (or roll a random one), win the coin toss, and fire. The engine learns through the
session where you hide ships and which waters you search last, so later games get harder.
Tick *Show where the engine expects your ships* to watch it think.

**In the terminal.**

```sh
cargo run --release -p broadside -- play --heat   # you vs the engine
cargo run --release -p broadside -- assist        # the engine calls your shots against anyone else
```

### Rules

Standard 10×10 board. Fleet: Carrier 5, Battleship 4, Cruiser 3, Submarine 3, Destroyer 2. Ships lie
horizontally or vertically, may touch, may not overlap. Each shot reports miss, hit, or *sunk* with
the ship's name. A hit alone does not say which ship it struck.

## How it works

<table>
<tr><td width="30%"><b>Exact inference</b></td><td>
Every layout consistent with the misses, hits and sinking reports (which ship sank, and when) is
counted exactly. Sunk ships are enumerated, hits are assigned to afloat ships by exact-cover search,
and ships touching no hit are counted in closed form with popcounts: all pairs minus overlapping
pairs. All 30 billion layouts of an empty board, with exact per-cell odds, take about 47 ms on one
core. Early positions are cached up to board symmetry.
</td></tr>
<tr><td><b>Shooting</b></td><td>
The likeliest cell is not always the best shot. Finding the Destroyer early can save a long hunt at
the end, and some misses teach more than others. While there are too many layouts to list, a small
convolutional network (27,458 weights, 54 KB) makes that judgement. It guesses nothing about the
fleet: it reads the exact chances of every ship on every cell and learned what to do with them by
playing (<a href="#the-hunting-network">below</a>).
<br><br>
Once the ships afloat have few enough joint placements to list (30,000 by default), the engine
searches. Each listed placement is a possible world, and a later position is just the subset
of worlds that agree with the shots since, so whole lines of play are judged by splitting lists,
with no further inference. The likeliest shots are compared by playing each to the end in every
world, thinking again along the way once at most 300 worlds are left. Positions with few worlds left
are solved outright. With the two-cell ship still afloat, those lines favour a smallest set of
cells that touches every place that ship can be (<a href="#hunting-the-smallest-ship">below</a>).
</td></tr>
<tr><td><b>A certain hit is not always right</b></td><td>
A cell can be sure to hold a ship while it is unclear which ship. Hitting it changes which later shot
announces which sinking, and that can cost information. The engine takes a certain hit without
thinking only when the same ship holds that cell in every layout; otherwise the search decides.
</td></tr>
<tr><td><b>Placement</b></td><td>
The placer keeps six players the opponent could be: copies of this engine with and without its
network, the density bot, checkerboard hunters on either colour, and one who hunts anywhere. They
see what the opponent saw and learn from the same games, and each is believed by how well it
explains the shots the opponent really fired.
<br><br>
Before a game, fleets of many kinds are drawn and played out against those copies: Destroyers
sheltered by longer ships, fleets hidden where the hunt came late, ships spread out off one
checkerboard colour, tilted and random fleets. The best are varied by moving one ship and tried
again, and one of the last five is placed. A copy that learns moves with the opponent, so a kind of
fleet it has caught on to is dropped. The first fleet of a match comes from a book of fleets chosen
the same way beforehand, so that the first game starts at once.
</td></tr>
<tr><td><b>Learning across a match</b></td><td>
The shooter learns cell preferences, repeated placements and whether the opponent hides ships
where it usually hunts late. It also watches for Destroyers on the rim, in corners or beside
longer ships. Once a guard is located, the shooter checks the strips alongside it. It estimates
the likelihood of that formation from individual ship placement counts. This approximation is
most reliable once the larger ships are pinned down.
<br><br>
A complete repeat of the previous fleet gets a separate test. Each matching observation makes
a repeat likelier in proportion to how many random layouts the observation rules out. A single
contradiction, including a different sinking report, rules it out. Both sides learn only from
the fleet revealed at the end and the shots actually fired before the game ended.
</td></tr>
<tr><td><b>How the opponent spaces ships</b></td><td>
Many players never let ships touch; some stack them on purpose. Every layout is one of three kinds:
all ships apart, some meeting at a corner only, some lying side by side. The engine counts each kind
exactly and holds a belief over the three. It starts where random placement puts them (13%, 6%,
81%), so it assumes nothing about a new opponent. Hits and misses within a game correct the belief
by exact Bayes, and revealed fleets move it from game to game. Because an opponent may notice and
place against it, the learned belief is only trusted as far as it has predicted better than assuming
nothing: an opponent that always shows the kind of fleet the engine expects least gains nothing
measurable.
</td></tr>
</table>

## How strong is it

### Version 0.4.0

Against the strategy of version 0.3.0, over matches in which both sides learn:

| | Wins | Shots needed by 0.4.0 / by 0.3.0 |
|---|---:|---:|
| matches of 10, 2,000 games | **86.8% ± 0.7** | 41.9 / 56.5 |
| matches of 50, 2,000 games | **84.3% ± 0.8** | 43.5 / 55.5 |

Most of that comes from the placement. With the new shooter on both sides and only the placement
differing, the new placer won 77.5% ± 1.0 of 2,000 games in matches of ten: its fleets took 51.6
shots to sink, the earlier ones 41.7.

Against 30,000 uniformly random fleets, a fresh opponent each game, Broadside averaged **43.551 ±
0.048 shots**, with a median of 43; the middle 80% of games took 33 to 55 shots. Version 0.3.0
needed 43.809 ± 0.047 on the same fleets. With the luck taken out of the scores the difference is
clearer. On 20,000 other fleets:

| Shooter | Mean shots | Time per game |
|---|---:|---:|
| density (the classic probability-density bot) | 44.783 ± 0.007 | 0.6 ms |
| version 0.3.0 (up to 200,000 placements, no network) | 43.868 ± 0.006 | 21 ms |
| **version 0.4.0** | **43.571 ± 0.006** | 14 ms |

The gains hold against fleets that are not random, where the engine relies on what it learned about
the opponent. Shots saved per game over version 0.3.0, matches of ten, 4,000 games each:

| The opponent's fleets | Shots saved |
|---|---:|
| always guard the Destroyer on the rim (`guarded`) | 2.31 ± 0.13 |
| the engine's earlier placement mix (`equilibrium`) | 0.55 ± 0.14 |
| ships never touch (`spaced`) | 0.21 ± 0.11 |
| a new fleet every three games (`repeat3`) | 0.15 ± 0.07 |

`--fair` takes the luck out. The exact chance of every outcome is known before each shot, so what an
outcome was worth compared with the average over all of them can be taken off the score. That leaves
the mean as it is, however badly the worth is judged, and shrinks the spread of a game from eight
shots to less than one. It works for random fleets only. Times are per game on a 24-core machine
running one game per core. Error bars are one standard error, computed between matches when players
learn.

```sh
# 0.3.0 on the current code: over 200 games it gave the same statistics as the release itself
OLD=broadside:exact=200000,deep=0,net=0
broadside duel broadside $OLD --placer-a broadside --placer-b broadside:trials=0 \
  --match 10 --games 2000 --seed 440001
broadside duel broadside $OLD --placer-a broadside --placer-b broadside:trials=0 \
  --match 50 --games 2000 --seed 440002
broadside duel broadside broadside --placer-a broadside --placer-b broadside:trials=0 \
  --match 10 --games 2000 --seed 440007
broadside sim --shooter broadside --placer uniform --match 1 --games 30000 --seed 500
broadside compare --fair --games 20000 --seed 930 broadside $OLD density
broadside compare broadside $OLD --placer guarded --match 10 --games 4000 --seed 440009
```

### The hunting network

The network sees, for every cell, the exact chance of each ship lying there, what has been shot and
sunk around it, and the score the hand-made rules give it. Three layers of 3×3 convolutions turn that
into a correction of the score; a network of zeros plays like the rules. It learned by playing random
fleets, about four hours in all on a 24-core machine, with proximal policy optimization and the luck taken out
of every game, which is what makes gains of a hundredth of a shot visible while training.

It saves **0.288 ± 0.008 shots** per game over the rules, with the same search after both (up to
30,000 placements, 20,000 games), at no cost in time. The search has to list seven times as many
placements to gain a tenth of a shot. Thinking again along the lines of the search
(`deep=300`) adds another 0.026 ± 0.003.

```sh
cargo run --release -p broadside-train -- train --out net.bin --minutes 60   # --init FILE to go on
cargo run --release -p broadside-train -- pack --net net.bin --out crates/core/src/ai/hunt.net
broadside compare --fair broadside broadside:net=0 --net net.bin --games 20000
```

### Trying fleets out

Games won in matches of ten, 2,000 games per row. The opponents place at random, so that only their
shooting matters:

| Opposing shooter | Broadside wins | Shots it needs against us |
|---|---:|---:|
| density | 94.2% ± 0.5 | 60.1 |
| parity (checkerboard hunting) | 78.3% ± 0.9 | 53.1 |
| an exact shooter that always takes the likeliest cell before its search, which learns | 69.8% ± 1.1 | 50.6 |

The first two are among the players the placer keeps copies of; the third is not. Version 0.3.0 won
81.4% and 77.2% against the first two over 1,200 games, with a faster setting of its shooter: the
gain against checkerboard hunters is small. How the placer fares against people has not been measured.

- **Trials.** The default tries 100 fleets before a game, about a second on one core. With 40, as in
  the browser, it won 46.7% ± 1.6 of 1,200 games against the default: its fleets fell about a shot
  earlier.
- **The book.** 2,000 fleets, each the outcome of 1,000 trials. Over 2,000 first games its fleets took
  0.26 ± 0.17 shots longer to sink than fleets looked for on the spot, which is within the error; what
  it saves is the wait. `broadside-train book --out first.fleets` writes it.
- **Unpredictable shots do not help.** Such a placer knows how the engine shoots. Drawing each shot by
  the network's odds instead of taking its favourite made no difference against it (49.3% ± 1.5 for
  the favourite, 1,200 games).

```sh
broadside duel broadside density --placer-a broadside --match 10 --games 2000 --seed 440005
broadside duel broadside parity --placer-a broadside --match 10 --games 2000 --seed 440006
broadside duel broadside broadside:exact=3000,deep=0,net=0,hunt=0,cover=0 --placer-a broadside \
  --match 10 --games 2000 --seed 440008
broadside duel broadside broadside --placer-a broadside:trials=40 --placer-b broadside \
  --match 10 --games 1200 --seed 440010
broadside duel broadside broadside --placer-a broadside --placer-b broadside:book=0 --games 2000 --seed 440011
```

<details>
<summary><b>Version 0.3.0</b> (measured with that release; the commands are for it too)</summary>

Broadside averaged **43.809 ± 0.047 shots** over 30,000 uniformly random fleets, with the default
200,000-placement search and a fresh opponent each game. The median was 43 shots. The middle
80% of games took 33 to 55 shots. To reproduce the run, use
`broadside sim --shooter broadside --placer uniform --match 1 --games 30000 --seed 500`.

### Match play against the previous strategy

The current engine won **588 of 800 games (73.5% ± 1.7 percentage points)** against the previous
strategy, in 80 matches of ten. Both sides used the full 200,000-placement search and learned
between games. The new engine needed 43.83 shots on average against the earlier placement
strategy. The earlier shooter needed 51.64 against the new one. As in other duels, the simulator
plays both sides out for these averages and stops the learning record at the winning shot.

Reversing sides with a fresh seed gave 362 wins in another 500 games. Across both runs
Broadside won **950 of 1,300 games (73.1%)**.

Over 32 longer matches of 50, with both sides searching up to 3,000 placements, Broadside
won 1,082 of 1,600 games (67.6% ± 1.3 points). Both the match length and search limit differ
from the first run.

With the new shooter held fixed at a 3,000-placement search, changing only Broadside's placer
gave these results over 120 matches of ten per setting. The opposing bots placed uniformly.

| Opposing shooter | Previous placer | New placer |
|---|---:|---:|
| Density | 73.8% wins | 81.4% wins |
| Parity | 71.2% wins | 77.2% wins |

A shooter that learns these formations can largely undo the advantage. With the new shooter
on both sides and only the placement differing, the new placer won 461 of 900 games (51.2% ±
1.7 points) against the earlier one over matches of ten. That result is consistent with a tie.

Two paired checks isolate what the shooter learns, at the same 3,000-placement limit.

| Opponent | Model switched off | Model on | Shots saved per game |
|---|---:|---:|---:|
| Always guards the Destroyer on the rim, 60 matches of ten | 53.46 | 40.12 | 13.34 ± 0.35 |
| New fleet every three games, 80 matches of twelve | 28.79 | 26.56 | 2.22 ± 0.14 |

The first row switches off formation learning. The second switches off the whole-fleet test
while keeping the earlier per-ship model. These are deliberately patterned opponents.
Against less predictable fleets the gains did not carry over. In 150 matches of ten per
opponent at the same limit, the new shooter took 0.15 ± 0.18 more shots than the previous
shooter on uniform fleets and 0.06 ± 0.18 more on the equilibrium mix. Both differences
are within the sampling error.

The early shooting rule weights a first hit on the Destroyer five times as much as a hit on
a large ship and a first hit on either three-cell ship 1.5 times as much. While finishing a
wounded ship the bonuses shrink to a tenth. Against uniform fleets the rule saved 0.096 ±
0.037 shots per game at 3,000 placements (24,000 paired games). At full search the difference
was 0.024 ± 0.105 (2,800 paired games), too small to resolve. Error bars are one standard
error, computed between matches when players learn.

The switches below reproduce the earlier strategy on the current counting and search code.
For the earlier placer in the two bot comparisons, replace `--placer-a broadside` with
`--placer-a broadside:guard=0`.

```sh
broadside duel broadside broadside:hunt=0,formations=0,replay=0 \
  --placer-a broadside --placer-b broadside:guard=0 --match 10 --games 800 --seed 310012
broadside duel broadside:hunt=0,formations=0,replay=0 broadside \
  --placer-a broadside:guard=0 --placer-b broadside --match 10 --games 500 --seed 333142
broadside duel broadside:exact=3000 broadside:exact=3000,hunt=0,formations=0,replay=0 \
  --placer-a broadside --placer-b broadside:guard=0 --match 50 --games 1600 --seed 310013
broadside duel broadside:exact=3000 broadside:exact=3000 \
  --placer-a broadside --placer-b broadside:guard=0 --match 10 --games 900 --seed 310014
broadside duel broadside:exact=3000 density --placer-a broadside --match 10 --games 1200 --seed 310015
broadside duel broadside:exact=3000 parity --placer-a broadside --match 10 --games 1200 --seed 310015
broadside compare broadside:exact=3000 broadside:exact=3000,formations=0 \
  --placer guarded --match 10 --games 600 --seed 310016
broadside compare broadside:exact=3000 broadside:exact=3000,replay=0 \
  --placer repeat3 --match 12 --games 960 --seed 310017
broadside compare broadside:exact=3000 broadside:exact=3000,hunt=0,formations=0,replay=0 \
  --placer uniform --match 10 --games 1500 --seed 310020
broadside compare broadside:exact=3000 broadside:exact=3000,hunt=0,formations=0,replay=0 \
  --placer equilibrium --match 10 --games 1500 --seed 310021
broadside compare broadside:exact=3000 broadside:exact=3000,hunt=0 --games 24000 --seed 19451
broadside compare broadside broadside:hunt=0 --games 2800 --seed 19453
```

</details>

### Version 0.2.0 reference results

The figures and example commands below through “Hiding the fleet” refer to the older engine.
Use the corresponding release to reproduce them.

Mean shots to sink a uniformly placed fleet, version 0.2.0, 100,000 games each unless noted:

| Shooter | Mean shots | |
|---|---:|---|
| random | 95.4 | |
| hunt-target | 59.7 | |
| parity (checkerboard hunting) | 50.8 | |
| density (the classic probability-density bot) | 44.79 ± 0.03 | |
| greedy (exact posterior, no search) | 44.60 ± 0.03 | 0.13 ms/game |
| broadside, search up to 30,000 placements | 43.98 ± 0.03 | 6.3 ms/game |
| **broadside, its default: up to 200,000 placements** | **43.88 ± 0.05** (30,000 games) | 34 ms/game |

Version 0.1.0 needed 44.15 ± 0.03 with the 30,000 setting and about 44.04 with the default; the
difference is the cover rule ([below](#hunting-the-smallest-ship)). Times are per game on a 24-core
machine running one game per core. Single games swing by about ±8.2 shots (one standard deviation),
so one game between two good players is mostly luck; a match is not.

<sub>`broadside sim --shooter S --games 100000 --seed 500`.</sub>

### Hunting the smallest ship

A game lasts until the last ship is found, and 61% of the greedy shooter's games end with a hunt for
the Destroyer alone. In 20,000 of its games a first hit on the Destroyer saved 6.3 later misses, one
on a three-cell ship 1.4, on the Battleship 0.4 and on the Carrier 0.25. The likeliest cell treats
all of these alike.

Finding a two-cell ship is a covering problem: of every place it can still lie in, one of the two
cells has to be shot. The engine works out which cells belong to a smallest set that does this (a
minimum vertex cover, found by bipartite matching) and, while no hit is open, counts those cells as
10 points likelier to be a hit than they are. On an open board the set is one colour of a
checkerboard; on a board full of holes it is the exact answer for what is left. The search plays its
lines the same way. Because the bonus is a fixed amount, a cell that a learned belief makes far
likelier than the rest is still shot first.

Shots saved per game against the same engine without the rule, on the same layouts:

| Search | Opponent's placement | Shots saved | Games |
|---|---|---:|---:|
| none | random | 0.36 ± 0.03 * | 100,000 |
| up to 3,000 placements | random | 0.30 ± 0.04 | 30,000 |
| up to 30,000 placements | random | 0.16 ± 0.04 * | 40,000 |
| default, up to 200,000 | random | 0.21 ± 0.12 | 4,000 |
| default, up to 200,000 | random | 0.14 ± 0.06 * | 12,000 |
| up to 3,000, learning over matches of 20 | the engine's own mix (`equilibrium`) | 0.24 ± 0.10 | 6,000 |
| up to 3,000, learning over matches of 20 | the engine's own mix (`equilibrium`) | 0.26 ± 0.06 * | 20,000 |
| up to 3,000, learning over matches of 12 | a new fleet every 3 games (`repeat3`) | 0.15 ± 0.04 * | 12,000 |

<sub>`broadside compare "broadside:exact=3000" "broadside:exact=3000,cover=0" --games 30000 --seed 303`.
Rows marked * were measured with earlier forms of the rule (only cover cells are shot, or their
chance is doubled). On the same 30,000 layouts the doubling form and the present one differ by
0.002 shots.</sub>

### Opponents who reuse a fleet

The play page offers a player's last fleet again, and people keep one they like. Per ship, the engine
counts where it lay in earlier games (recent games count more) and trusts those counts only as far
as they have predicted the next fleet better than assuming nothing. Shots saved per game against the
same engine without the model, search up to 3,000 placements:

| The opponent's fleets | Engine default | Play page (starts at a 20% belief) |
|---|---:|---:|
| a new fleet every 3 games (`repeat3`, matches of 12) | 4.91 ± 0.09 | 6.10 ± 0.11 |
| one fleet for the whole match (`repeat`, matches of 6) | 0.43 ± 0.02 | 2.77 ± 0.10 |
| random placement (`uniform`, matches of 10) | 0.00 ± 0.03 | 0.01 ± 0.03 |
| the engine's own placement mix (`equilibrium`, matches of 10) | 0.00 ± 0.03 | −0.06 ± 0.03 |

### Opponents who hide from the hunt

An opponent who watches the engine's shots learns more from a game than the engine does: it sees the
order of some 45 cells, the engine sees 17 cells of a fleet. One that moves its ships to where the
hunt came late cannot be caught by counting where its ships lay: over matches of 100 it cost the
engine close to 3 shots a game, and over matches of 10 more than 4.

But what such an opponent knows, the engine knows too: its own shots. It keeps the same record and
scores, on every revealed fleet, views that expect ships where the record would send them (each cell
drawn toward late cells, or each ship toward places found late). The views are trusted only as far
as they have predicted better than assuming nothing. Mean shots needed, search up to 3,000
placements:

| The opponent's placement | Matches of | Without the model | With it | Games |
|---|---:|---:|---:|---:|
| Broadside's own placer (`broadside`) | 10 | 49.21 ± 0.10 | 44.39 ± 0.10 | 8,000 |
| Broadside's own placer (`broadside`) | 100 | 47.32 ± 0.11 | 44.64 ± 0.11 | 6,000 |
| every cell tilted toward late cells (`lateness`) | 10 | 46.39 ± 0.09 | 45.51 ± 0.09 | 8,000 |
| every cell tilted toward late cells (`lateness`) | 100 | 47.13 ± 0.06 | 44.55 ± 0.06 | 20,000 |

Against placers that do not react to the shots the model stays out of the way. Shots saved per game
on the same layouts: the equilibrium mix 0.00 ± 0.01, random placement −0.01 ± 0.01, a fixed tilt
(`tilt2`) 0.00 ± 0.01 (matches of 100), fleets that never touch (`spaced`, matches of 20) 0.01 ±
0.02, each over 6,000 games. Against a new fleet every 3 games (`repeat3`, matches of 12) it costs
0.05 ± 0.02, next to the 4.9 the repeat model gains there. With the default search, over 3,000 games
in matches of 10 against the placer as it was before it judged its fleets (below), the model saved
5.2 ± 0.3 shots (48.3 to 43.1).

<sub>`broadside sim --shooter "broadside:exact=3000" --placer broadside --match 10 --games 8000
--seed 405`, and the same with `hide=0` added to the shooter; `compare` for the placers that do not
react.</sub>

### Opponents with a spacing habit

Shots saved per game by learning how the opponent spaces ships, against the same engine without it.
Matches of 20 games, 6,000 games per row, search up to 30,000 placements:

| The opponent's fleets | Shots saved per game |
|---|---:|
| ships never touch (`spaced`) | 4.33 ± 0.10 |
| spaced and stacked in turn, 5 games each (`swap5`) | 1.42 ± 0.12 |
| random placement (`uniform`) | 0.00 ± 0.08 |
| always the kind the engine expects least (`contrary`) | −0.03 ± 0.06 |
| the engine's own placement mix (`equilibrium`) | −0.10 ± 0.09 |

With the default search (3,000 games per row) the last rows read +0.18 ± 0.12 against random
placement and −0.13 ± 0.09 against the contrary placer: no cost that the runs can tell from zero.
A fixed assumption, by contrast, can be exploited. An engine told that ships lie apart nine times in
ten saves 5.7 shots a game against spaced fleets, and loses 1.0 against random placement and 2.0
against stacked fleets. That is why the belief starts neutral and is learned.

<sub>`broadside compare "broadside:exact=30000,weight=10000000" "broadside:exact=30000" --placer P
--match 20 --games 6000 --seed 44`; `weight=10000000` is an engine that never moves its belief.</sub>

### Head to head against a human-style player

The parity bot hunts on a checkerboard and finishes ships around its hits, much like a careful human.
Over 10,000 games Broadside won **71.1% ± 0.45** (7,108 to 2,892):

<p align="center">
  <img src="assets/duel-parity.svg" alt="Shots-to-win distributions of Broadside (mean 44.0) and the parity bot (mean 50.8), and the parity bot's chance to win matches of 1 to 51 games" width="100%">
</p>

| | Broadside | parity |
|---|---:|---:|
| Games won | 7,108 | 2,892 |
| Mean shots to win | 44.00 | 50.77 |
| Median (10th–90th percentile) | 44 (33–55) | 51 (39–62) |
| Fewest / most shots | 20 / 66 | 20 / 78 |

The two curves overlap so much that the weaker side still takes almost 3 games in 10. Skill, the 6.8
shot gap, accounts for about 24% of the outcome of a single game (the gap squared, as a share of
itself plus both sides' game-to-game variance). Over a match it adds up: the parity bot wins a
best-of-11 about 7 times in 100 and a best-of-51 less than once in 1,000.

<sub>`broadside duel broadside parity --games 10000 --seed 31 --dump FILE`, uniform placement, no
learning between games, version 0.2.0, 5 min 38 s on 24 cores. The chart is drawn by `assets/make_charts.py`
from `assets/data/duel-parity.csv`.</sub>

<details>
<summary><b>What the measurements say about the search</b></summary>

- **Reach is what pays.** Each step in how many placements the search will list (400, 3,000, 30,000,
  200,000) saved about another 0.1 shots; the cost grows about as fast as the limit.
- **Solving small positions optimally changes almost nothing.** With up to 24 placements left it
  altered the result of 135 games in 20,000 and the mean by 0.000 ± 0.001. Comparing shots by greedy
  play to the end is already close to optimal there. The solver stays on for the smallest positions,
  where it is free and its answers are provably right.
- **Thinking again at every later position helps, at a price.** With `deep=300` (lines of play
  through positions of up to 300 placements try the likeliest cells again instead of playing
  greedily) the 30,000 setting gained 0.07 ± 0.03 shots for ten times the time. With the network
  before it and three cells tried instead of six it still saves 0.026 ± 0.003 shots, for three times
  the time, and is on by default since 0.4.0.
- **Searching earlier does not pay.** With three ships afloat and too many placements to list,
  searching over 4,000 sampled placements (`afloat=3`) changed the mean by −0.01 ± 0.03 shots
  (1,000 samples: −0.02 ± 0.02), on 10,000 games each.
- **Playing for the win does not pay either.** With `race=16` the engine estimates how many shots the
  opponent still needs (rollouts of its play against our real fleet) and, while the race is open,
  picks the shot most likely to finish first. Against the plain engine, over 40,000 games each, it
  won 49.78%, 49.73% and 49.78% (± 0.25) for opponent spreads of 0, 1.5 and 3 shots, while needing
  0.2 more shots per game. Games between strong shooters are rarely decided by a shot that trades
  expected shots for variance.
- **A mean below 40 is not in sight.** From the greedy shooter to the default is 0.72 shots, the
  cover rule included, and each further step in the search costs about seven times the last one's
  time for a tenth of a shot.

</details>

### Hiding the fleet in 0.2.0

Broadside (search up to 3,000 placements) against the density bot, which places at random. Only
Broadside's placement differs between the rows:

| Broadside places | Wins, matches of 100 | Density needs | Wins, matches of 10 | Density needs |
|---|---:|---:|---:|---:|
| **hiding ship by ship, judged after each game (default)** | **86.1% ± 0.4** | 56.2 shots | 73.6% ± 0.4 | 51.9 shots |
| hiding ship by ship, chosen by a bandit on the shots of single games | 83.4% ± 0.4 | 55.5 shots | 69.6% ± 0.5 | 50.7 shots |
| every cell tilted toward where the opponent looks late (`lateness`, as in v0.1.0) | 64.3% ± 0.4 | 48.9 shots | 58.6% ± 0.5 | |
| at random | 50.9% ± 0.5 | 44.8 shots | | |

Hiding only pays against an opponent who does not expect it. Once the shooter models a hiding
opponent (above), a placer that keeps hiding is read: over matches of 100 the shooter needed 44.0
shots against it, fewer than against the equilibrium mix (44.6). A bandit on the shots of single
games cannot see that, because a game swings by nine shots and the difference is under one. So after
each game the placer asks what fleets of both kinds, hidden by its record as it stood and drawn from
the equilibrium mix, would have been worth against the hunt as it actually came, and places the next
fleet by which kind has done better of late.

Broadside against itself, both sides with the shooter that models hiding, differing only in
placement:

| Placement, A against B | Matches of | A wins | Shots needed against A / against B |
|---|---:|---:|---:|
| default against the bandit version | 100 | 51.7% ± 0.6 | 44.5 / 44.1 |
| default against the bandit version | 10 | 53.8% ± 0.5 | 44.4 / 43.1 |
| default against `lateness` | 100 | 50.6% ± 0.5 | 44.6 / 44.5 |
| default against the equilibrium mix | 100 | 49.2% ± 0.6 | 44.5 / 44.8 |

So in self-play each side needs about 44.5 shots, and no placer measured gains on another by more
than the error bar once both shooters expect hiding. Over matches of 10 the equilibrium mix alone is
still 0.6 shots harder for this shooter than the default placer (45.0 against 44.4); the default
gives that up for the 4 to 7 shots it gains there on opponents who do not expect hiding.

<sub>`broadside duel "broadside:exact=3000" density --placer-a broadside --match 100 --games 10000
--seed 407`; self-play rows over 8,000 games. More of the best layouts to choose from (`top=20`) or
a record that forgets (`fade=90`) lost 0.3 to 0.7 shots against the density bot.</sub>

<details>
<summary><b>Head-to-head matches</b> (older measurements)</summary>

`broadside` with its own placement, matches of 100 games so both sides may learn. Measured before the
search rewrite and under the old match rules, in which a placer saw every shot the opponent would
have fired, also after the game was over. A rerun under the current rules is pending.

| Opponent | Broadside wins |
|---|---:|
| density, uniform placement | 64.5% |
| density, edge-heavy placement | 72.0% |
| density, no-touch placement | 65.3% |
| greedy exact shooter, uniform placement | 60.6% |
| broadside without learning, uniform placement | 61.1% |
| broadside (self-play) | 49.9% |

</details>

## Commands

```sh
broadside play [--heat]          # you vs the engine; --heat shows its read of your fleet
broadside assist                 # engine advises shots vs any opponent; you report results
broadside sim --shooter S --placer P --games N     # shots-to-win statistics (--dump FILE: every game as CSV)
broadside compare A [A2 ...] B [--placer P]        # shooters on the same layouts, each against the last
                                                   #   (sim and compare take --match N: the players
                                                   #   keep what they learned for N games;
                                                   #   compare --fair takes the luck out of the
                                                   #   scores, for random fleets)
broadside duel A B [--placer-a P] [--placer-b P]   # head-to-head win rate (--match N: both sides learn;
                                                   #   --dump FILE: shots-to-win histograms as CSV)
broadside analyze --shooter S    # where the misses happen (hunt vs target, by ships afloat)
broadside matrix --alphas 0,1,2  # placement game: tilted placers vs shooters expecting them
broadside bench                  # time the exact posterior and the engine's moves
broadside count                  # brute-force count of all 30,093,975,536 layouts
```

Run with `cargo run --release -p broadside -- <command>`.

- **Shooters:** `broadside`, `greedy`, `density`, `NAME@tiltA`, `parity`, `hunt-target`, `random`, and
  `broadside:KEY=N,...` to tune the search (`exact`, `cands`, `solve`, `nodes`, `deep`,
  `deepcands`, `afloat`, `samples`, `last`, `race`, `spread`, `cover`; see `Search` in `crates/core/src/ai/engine.rs`) or its
  starting beliefs about the opponent: spacing (`apart`, `corners` in percent, `weight` in tenths of
  a game), reusing fleets (`repeats` in thousandths) and hiding from the hunt (`hide` in
  thousandths; `hide=0` turns the model off). Use `net=0` to hunt by the
  hand-made rules instead of the network (or `--net FILE` for other weights), `hunt=0` to disable
  their short-ship bonuses and restore
  the earlier cover rule, `formations=0` to disable learning the Destroyer formations, and
  `replay=0` to keep only the earlier per-ship repeat model.
- **Placers:** `broadside` (`broadside:KEY=N,...` to tune it: `trials` and `top`, `book=0` to leave out
  the book; see `AdaptivePlacer`. With `trials=0` it places by the rules of 0.3.0, tuned by `judge`,
  `recall`, `fade` and `guard`), `guarded` (always shelter
  the Destroyer on the rim), `equilibrium`, `uniform`, `tiltA`, `mix:A=P,...`, and for testing the
  spacing belief `spaced` (no ships touch), `clumped` (every ship lies against another), `swapN`
  (spaced and clumped in turn, N games each) and `contrary` (always the kind of fleet the engine
  expects least); `repeat` and `repeatN` (one fleet for the whole match, or a new one every N
  games); `lateness` (the adaptive placer before it hid ship by ship).
- **Tests:** `cargo test`, slow ones with `cargo test --release -- --ignored`.

## Project layout

```
crates/
  core/   broadside-core: rules, bitboards, inference, search, placement (pure logic, no I/O)
  cli/    broadside: the command-line front end
  train/  broadside-train: trains the hunting network and writes the book of first fleets
  wasm/   broadside-wasm: the engine for the browser, a plain C ABI over WebAssembly
site/     the website and the browser game (Astro): npm run dev / npm run build → dist/, deployed
          by Vercel (vercel.json); the game is src/components/game, dist/broadside.html its offline file
assets/   logo and banner, light and dark, and charts (make_logo.py, make_charts.py draw them)
```

Boards are `u128` bitboards, bit `row * 10 + col`. Release builds use fat LTO and `target-cpu=native`.
The core has no dependencies.

## Releasing

Merging into `main` runs CI. Vercel previews remain available on other branches.
Production moves only when a release build is explicitly promoted.

1. Update the workspace version in `Cargo.toml` and refresh `Cargo.lock`. Add the version
   and its release day to `RELEASED` in `site/src/lib/site.ts`. Put any release highlights in
   `.github/release-notes/vX.Y.Z.md`. Merge the tested release PR into `main`.
2. Tag the reviewed merge commit and push just that tag. For example, use
   `git tag -a v0.3.0 <merge-sha> -m "Broadside v0.3.0"` and `git push origin v0.3.0`.
3. Wait for the Release workflow to publish the five native archives, the offline browser game
   and `SHA256SUMS.txt` to GitHub, each with a signed attestation of where it was built. The
   release is locked from then on: its files and tag can't be changed, only replaced by a new version.
4. In Vercel, create a production build of that exact Git commit. Keep automatic assignment
   of production domains disabled. Check the staged site and promote it to
   `broadside.admingod.ch`. Every download link points to the version shown on the page.
5. Run `gh workflow run deploy.yml --ref v0.3.0` with the published tag. This records the
   production release. It checks every file's checksum and attestation, builds the website from
   the tag, and compares each file of the live site, the offline game included, with that build.

Releases before 0.4.1 aren't locked. `.github/older-releases.sha256` holds their checksums, and a
weekly workflow checks that their files are still the same.

Vercel runs `site/vercel-build.sh`, which installs Rust with a fixed, checked rustup and builds the Astro site in `site/`.
Its `prebuild` step builds the browser game into `/play`. Work on
it with `cd site && npm install && npm run dev`. `npm run test:e2e` plays the built site end to end
(Playwright, in Chromium, WebKit, Firefox and a phone; CI runs it on every pull request). The games replayed on the landing page come from
`cargo run --release -p broadside-core --example record_games > site/src/data/games.json`.

## Roadmap

- [x] Rules engine, baseline AIs, exact probability density, simulator, playable CLI
- [x] Endgame search, placement game, opponent modelling across a match
- [x] WebAssembly build and a browser UI
- [x] Opponents who keep ships apart, or stack them: exact counts per kind of layout, a learned
      belief that an opponent cannot milk
- [x] Hunting on a smallest cover of the Destroyer's places; a placer that hides ship by ship; a
      model of opponents who reuse a fleet
- [x] A shooter that expects an opponent to hide from its hunt, and a placer that notices a shooter
      who does
- [x] A placer that shelters the Destroyer and adapts to checkerboard hunters, and a shooter
      that learns the opponent's formations and tests for a repeated fleet during play
- [x] Count first hits according to the ship found and keep some cover pressure while targeting
- [x] A network that chooses the shots before the search, trained by playing
- [x] A placer that tries fleets out against copies of the shooters the opponent could be
- [ ] Reduce the cost of learned beliefs when few opening positions are shared between games
- [ ] An exact prior-weighted posterior before the search starts
- [ ] A shooter that tracks a mixed placer within a game
- [ ] Tests against outside engines and human players
- Tried, no gain measured (kept behind settings, off by default): search over sampled placements
  before the afloat ships can be listed (`afloat=N`), race-aware shooting (`race=N`)
- Tried, no gain measured (removed): looking one shot ahead with the network's own estimate of what
  is left, averaging the network over the board's eight symmetries, drawing shots by the network's
  odds so that nobody can know them beforehand

## Reference numbers

| | |
|---|---|
| Positions per ship (5/4/3/3/2) | 120 / 140 / 160 / 160 / 180 |
| Fleet layouts, Cruiser ≠ Submarine | 30,093,975,536 |
| Fleet layouts, the two 3-ships interchangeable | 15,046,987,768 |
| Fleet layouts with no ships side by side | 5,797,542,752 |
| Fleet layouts with no ships touching, not even at corners | 3,851,502,784 |
| Minimum possible shots | 17 |

## License

[MIT](LICENSE). Use it, change it, ship it; keep the copyright notice.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo-light.svg" alt="" width="72">
  </picture>
</p>
