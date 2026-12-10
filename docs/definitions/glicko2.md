# Glicko-2 tournament ranking

Implemented in: [`iohinspector.metrics.get_tournament_ranking`](../reference/metrics.md#iohinspector.metrics.get_tournament_ranking), [`glicko2`](../reference/metrics.md#iohinspector.metrics.glicko2) and [`elo`](../reference/metrics.md#iohinspector.metrics.elo).
Sources: [IOHanalyzer], [PlayerRatings], [Glickman2022], [iohinspector]; see
[references](references.md).

The ranking turns many random head-to-head "games" between algorithms into
Glicko-2 ratings [Glickman1999, Glickman2022]. It needs two parts: the
tournament that produces the games, and the rating update.

## Definitions

### Tournament

Inputs: a selection of (function, dimension) pairs, one target (fixed
target) or one budget (fixed budget) per pair (default from [TG-4](../developer/definitions/targets.md#tg-4)), R rounds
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

Developer reference: [Glicko-2](../developer/definitions/glicko2.md), with the decisions
[GL-1](../developer/definitions/glicko2.md#gl-1) to [GL-4](../developer/definitions/glicko2.md#gl-4), the comparison with IOHanalyzer and iohinspector 0.0.8, and the test
tolerance.
