# Glicko-2 tournament ranking

Status: **decided**. Reviewed by Diederick Vermetten (2026-11-06, IOHinspector#16).
Implemented in: [`iohinspector.metrics.get_tournament_ranking`](../reference/metrics.md#iohinspector.metrics.get_tournament_ranking), [`glicko2`](../reference/metrics.md#iohinspector.metrics.glicko2) and [`elo`](../reference/metrics.md#iohinspector.metrics.elo).
Sources: [IOHanalyzer], [PlayerRatings], [Glickman2022], [iohinspector]; see
[references](references.md).

The ranking turns many random head-to-head "games" between algorithms into
Glicko-2 ratings [Glickman1999, Glickman2022]. It needs two parts: the
tournament that produces the games, and the rating update.

## Definitions

### Tournament

Inputs: a selection of (function, dimension) pairs, one target (fixed
target) or one budget (fixed budget) per pair (default from TG-4), R rounds
(default 25 on the website, as IOHanalyzer's Shiny input), and a seed.

- Each round is one Glicko-2 rating period.
- In each round, for every pair (function, dimension) and every unordered pair
  of algorithms {a, c}, one game is played: one run of a and one run of c are
  drawn uniformly at random, with replacement, from their runs on that pair.
- Outcome for a: fixed target, the smaller runtime T(t) wins; a failed run
  loses to a successful one; two failed runs draw. Fixed budget, the better
  value V(b) wins (direction from the maximisation flag). Equal values draw.
  Win 1, draw 0.5, loss 0.
- Random numbers come from a numpy `Generator` seeded by the caller.

### Rating update

PlayerRatings' Glicko-2 [PlayerRatings], which follows [Glickman2022] with
these settings:

- initial rating 1500, deviation 350, volatility 0.06 (IOHanalyzer's `init`);
- system constant τ, a parameter with default 0.5. Glickman recommends values
  between 0.3 and 1.2 and uses 0.5 in his worked example [Glickman2022]; the
  review asked for a value in that range. PlayerRatings' default, and so
  IOHanalyzer's behaviour, is 1.2, which stays available;
- scale q = ln(10)/400, i.e. 173.7178 per Glicko-2 unit;
- deviation capped at rdmax = 350 and volatility at q · 350;
- no first-move advantage (γ = 0).

The new volatility σ' is the stationary point of Glickman's step-5 function
f(x) [Glickman2022]. PlayerRatings finds it by minimising the equivalent
objective (x − a)²/τ² + log(φ² + eˣ + v) + Δ²/(φ² + eˣ + v) with R's
`optimize` (Brent's method) on [a − 4τ, a + 4τ], a = ln σ², at R's default
tolerance (`.Machine$double.eps^0.25` ≈ 1.2e-4 in x). Setting its derivative
to zero gives exactly Glickman's f(x) = 0, so the two agree up to the
minimiser's tolerance.

Output per algorithm: rating, deviation, volatility, and games, wins, draws
and losses.

### Elo option

The ranking function has a parameter `method = "glicko2" | "elo"`. The Elo
option plays the same tournament and rates the games one by one in round
order, within a round in a seeded random order, with the Elo update of
[Elo1978]: expected score E = 1/(1 + 10^((R_c − R_a)/400)) and
R_a' = R_a + K (S − E), initial rating 1500 and K = 20, the defaults of skelo
0.1.5, which iohinspector 0.0.8 uses. Elo has no deviation; as in 0.0.8, the
reported spread is the standard deviation of a rating over the last 5 % of
rounds.

## Checked against Glickman's worked example

Player 1500/200/0.06 against 1400/30, 1550/100 and 1700/300, winning the first
game and losing two, τ = 0.5 [Glickman2022]:

| Source | rating | deviation | volatility |
|---|---|---|---|
| Glickman's note (rounded steps) | 1464.06 | 151.52 | 0.05999 |
| Glickman's algorithm, full precision, ε = 1e-6 (Python, scratch) | 1464.0506708 | 151.5165219 | 0.0599959843 |
| PlayerRatings 1.1-0 `glicko2(..., tau = 0.5)` | 1464.050671 | 151.5165213 | 0.0599958339 |

The volatility differs in the sixth significant digit because of
`optimize`'s tolerance; rating and deviation agree to better than 1e-8
relative.

## How IOHanalyzer implements it

`glicko2_ranking` (`R/stats.R` 595–717):

- default target per pair from `get_target_dt(dsl, which)` (614–615); here
  `which = 'by_FV'` means fixed target, which matches `get_target_dt`.
- `nr_rounds` rounds (default 100 in the function, 25 in Shiny:
  `inst/shiny-server/ui/stats_box.R` 94–96); in each round the dimensions and
  functions are shuffled (623–636).
- Per (dimension, function): each algorithm's sample is first resampled with
  replacement to a common length (`vals[i, ] = sample(y[1:n_valid], ...)`,
  659–669), and each game then draws one value from those resamples (676–677).
  Marginally this is a uniform draw of one run; games within a round share the
  resample, so they are not independent.
- Outcomes (678–696): NA (failed run, or missing value) loses to a value, two
  NA draw, equal values draw, otherwise `win_operator`: `<` for runtimes, and
  for values `>` when maximising, `<` otherwise.
- Each unordered pair plays once per (round, function, dimension) (671–675).
- `PlayerRatings::glicko2(games, init = c(1500, 350, 0.06))` (714) with
  `Weeks` = round, so each round is a rating period.
- No seed is set, so results change between runs.
- The algorithm order is taken from the first subset (`alg_names <- x_arr[, 3]`,
  658) and rows are then addressed by position, which assumes every subset
  lists the algorithms in the same order.

## How iohinspector 0.0.8 implements it

`get_tournament_ratings` (`metrics/ranking.py` 9–86) uses **Elo**
(`skelo.EloEstimator`), not Glicko-2. Every ordered pair plays, so each pair
plays twice per (round, function); values are drawn from all rows of the given
column per (algorithm, function); the generator and the shuffle are unseeded
(`np.random.default_rng()`, `sample(frac=1)`); the reported "deviation" is the
standard deviation of the ratings over the last 5 % of rounds.

## Differences

| Item | IOHanalyzer | iohinspector 0.0.8 | Decided |
|---|---|---|---|
| Rating system | Glicko-2 (PlayerRatings) | Elo (skelo) | `method`: Glicko-2 (default) or Elo |
| Games per round | each unordered pair once per pair of (f, d) | each ordered pair once | as IOHanalyzer |
| Draw of runs | shared resample per round | uniform per game | uniform per game |
| Failed runs (fixed target) | lose | – (values only) | lose; two failures draw |
| Seed | none | none | required |
| Rounds | 100 (function), 25 (Shiny) | 25 | parameter, default 25 |

## Decisions

- **GL-1.**{ #gl-1 } Tournament as defined above: one game per round, (function,
  dimension) pair and unordered algorithm pair, runs drawn independently and
  uniformly, failures lose, ties draw.
- **GL-2.**{ #gl-2 } Rating update ported from PlayerRatings 1.1-0 with init
  (1500, 350, 0.06), rdmax 350, γ = 0, each round a rating period, and τ a
  modifiable parameter with default 0.5, a value in Glickman's recommended range
  0.3–1.2. IOHanalyzer's behaviour is τ = 1.2. Decided in review (Diederick Vermetten, 2026-11-06).
  The volatility step ports R's `optimize` (Brent's `fmin`) with its default
  tolerance, so that given the same game list the ratings match PlayerRatings.
- **GL-3.**{ #gl-3 } The caller supplies a seed; the same seed gives the same ratings.
  Results are not expected to match IOHanalyzer's random games; golden tests
  feed the recorded R game list into the rating update instead.
- **GL-4.**{ #gl-4 } The ranking function takes `method`, `"glicko2"` (default) or
  `"elo"`, so users can switch between Elo and Glicko-2. The Elo option uses
  the Elo update with K = 20 and the tournament of GL-1 (each unordered pair
  once, not each ordered pair twice as in 0.0.8), and supersedes 0.0.8's
  `get_tournament_ratings`. Decided in review (Diederick Vermetten, 2026-11-06).

## Questions answered in review

- Q-GL-1 (τ): a value in the recommended range, and τ is modifiable. See GL-2:
  default 0.5.
- Added requirement: a switch between Elo and Glicko-2. See GL-4.

Defaults chosen where the review left a detail open: τ = 0.5 (Glickman's
example value) within 0.3–1.2; the Elo defaults (K = 20, 1500, scale 400) are
skelo's, because iohinspector 0.0.8 uses them.

## How iohinspector implements it

`metrics/ranking.py`:

- `fmin(f, a, b, tol)` is R 4.3.3's `optimize` (`Brent_fmin`, a non-finite
  value counts as the largest double), line by line.
- `glicko2(games, n_players, tau=0.5, init=(1500, 350, 0.06), rdmax=350)` is
  `PlayerRatings::glicko2` 1.1-0 with γ = 0, on a game list (`round`, `player`,
  `opponent`, `score`). Each player's sums are taken in game order, as in its C
  routine.
- `elo(games, n_players, k=20, init=1500)` rates the games in the given order.
  The spread is the standard deviation of a player's ratings after its games
  in the last 5 % of the rounds, at least the last round.
- `get_tournament_ranking(data, targets, by, seed=..., perspective=...,
  method="glicko2", rounds=25, tau=0.5)` plays GL-1. Targets per (function,
  dimension) pair, by default `get_target_dt`; several per pair each add one
  game per round. Groups, pairs and targets are visited in sorted order and
  the draws come from `numpy.random.default_rng(seed)`, so a seed always gives
  the same games. A fixed-budget run without a value yet counts as a failure.
- `get_tournament_ratings` (0.0.8, Elo on raw rows) is deprecated.
- Over blocks and on per-run values, such as each run's AOCC up to b (the
  Workbench's Rankings and Ranks over the budget), the same tournament and
  updates are defined in [statistics](statistics.md), ST-12 to ST-15:
  `get_block_ratings`, `get_tournament_ranking(blocks=...)` and
  `get_ranks_over_budget` (0.4.0).

Golden tests (`tests/test_metrics/test_glicko2.py`) feed the six recorded game
lists `glicko2_games_by_*` into `glicko2(tau=1.2)`: games, wins, draws and
losses match exactly; rating, deviation and volatility match PlayerRatings bit
for bit or to about 1e-11 relative, depending on the platform's C library
(`exp`, `log`); the test uses 1e-9. Glickman's example gives
PlayerRatings' values above to all printed digits.

## Test tolerance

Given the same game list: rating and deviation agree with PlayerRatings to a
relative error of 1e-8, volatility to 1e-5 (the minimiser tolerance). If
GL-2's port of `optimize` is exact, the tolerance tightens to 1e-12. Game
outcomes for a fixed seed must be identical between runs.
