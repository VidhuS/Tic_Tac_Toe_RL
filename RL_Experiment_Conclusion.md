# Tic-Tac-Toe Reinforcement Learning Experiment

## Chapter 1.5 implementation, V1, V2-A and V2-B

**Project:** Sutton & Barto, *Reinforcement Learning: An Introduction*,
Section 1.5\
**Environment:** Tic-Tac-Toe\
**Agent:** Tabular state-value learner\
**Perspective:** X is the learning agent; O is the opponent\
**Status:** Experiments completed; results are single-seed observations

------------------------------------------------------------------------

## 1. Purpose

The purpose of this project was to implement and investigate the
introductory Tic-Tac-Toe reinforcement-learning example from Sutton and
Barto. The goal was not to build a perfect Tic-Tac-Toe program. It was
to understand how an agent's reward definition and training experience
influence the policy it learns.

The experiments were developed incrementally:

-   **V1:** Original win-focused terminal values; trained against a
    random opponent.
-   **V2-A:** Changed the terminal payoff so a draw is better than a
    loss; trained against a random opponent.
-   **V2-B:** Kept V2-A's payoff but trained against a mixture of
    random, tactical and minimax opponents.

The original files were retained as separate versions so that the
experiments could be compared.

## 2. Environment and implementation

The board is represented as a flat list of nine cells:

-   `0`: empty
-   `1`: X
-   `-1`: O

The environment provides board creation, legal-action discovery, move
execution, winner detection, draw detection and terminal-state
detection.

The agent uses a tabular state-value function. A board is represented as
a tuple and used as a key in a Python dictionary. The agent evaluates
each legal action by considering the state that would result from
placing X in that cell.

The action-selection policy is epsilon-greedy:

-   With probability epsilon, choose a non-greedy action when one
    exists.
-   Otherwise, choose randomly among the actions with the highest
    current estimated value.

The TD-style update used in the implementation is:

\[ V(s) `\leftarrow `{=tex}V(s) + `\alpha [V(s') - V(s)]`{=tex}\]

where `alpha` is the step size.

The training scripts use the same basic agent architecture and update
pattern across the versions. The experiments differ in terminal payoff
and/or the distribution of opponents.

### Important implementation qualification

This project is an educational implementation inspired by Section 1.5,
not a claim of a line-for-line reproduction of every detail of the
book's pseudocode. In particular, the training loop's state timing and
update handling should be reviewed separately before making claims of
exact equivalence to the textbook algorithm. The results below describe
the code that was actually run.

## 3. Version definitions

### 3.1 V1 --- win-focused objective

Terminal values:

  Outcome for X     Value
  --------------- -------
  X wins              1.0
  Draw                0.0
  O wins              0.0

Nonterminal states initialise to 0.5.

V1 was trained for 10,000 episodes against a random O opponent. Its
frozen policy was evaluated against random O and minimax O.

This objective estimates winning probability under the experienced
policy/opponent dynamics. It treats a draw and a loss as equally bad.

### 3.2 V2-A --- distinguish draws from losses

Terminal values:

  Outcome for X     Value
  --------------- -------
  X wins              1.0
  Draw                0.5
  O wins              0.0

Nonterminal states still initialise to 0.5.

The learning algorithm, action selection, step size and random-opponent
training setup were retained from V1. The intended experimental change
was the draw payoff.

This changes the interpretation of the learned value from probability of
winning to expected outcome under the specified payoff, subject to the
learning and approximation details of the implementation.

### 3.3 V2-B --- mixed-opponent training

V2-B inherits V2-A's payoff and learning behaviour. Its experimental
change is the training-opponent distribution:

  Training opponent     Intended probability
  ------------------- ----------------------
  Random                                 1/3
  Tactical                               1/3
  Minimax                                1/3

The opponent is selected once per episode and remains fixed for that
game.

The tactical opponent follows this priority:

1.  Take an immediate winning move if one exists.
2.  Otherwise block an immediate X winning move if one exists.
3.  Otherwise choose a random legal move.

This is a tactical heuristic, not a full minimax policy.

The observed training distribution was:

  Opponent     Episodes   Actual share
  ---------- ---------- --------------
  Random          3,338         33.38%
  Tactical        3,303         33.03%
  Minimax         3,359         33.59%

## 4. Evaluation methodology

Each training run used 10,000 episodes.

After training, the policy was frozen by setting epsilon to zero.
Evaluation used greedy action selection and did not call the
value-update method.

Each frozen policy evaluation consisted of 10,000 games per opponent.

-   V1: random O and minimax O.
-   V2-A: random O and minimax O.
-   V2-B: random O, tactical O and minimax O.

The evaluation scripts also checked whether existing learned values
changed and whether new states were initialised during evaluation. All
reported freeze checks showed zero existing values changed and zero new
states initialised.

**Important comparison limitation:** V1 and V2-A were not evaluated
against the tactical opponent. V2-B's tactical result therefore has no
directly matched V1/V2-A baseline.

The minimax implementation was used on the assumption that its score is
from X's perspective: +1 means X can force a win, 0 means a draw, and -1
means O can force a win. O selects the move minimising X's score. The
diagnostic outputs were consistent with this convention for the
inspected target position.

## 5. Results

### 5.1 Training results

  Metric                         V1             V2-A             V2-B
  ---------------- ---------------- ---------------- ----------------
  Episodes                   10,000           10,000           10,000
  X wins             9,239 (92.39%)   9,257 (92.57%)   4,041 (40.41%)
  Draws                 289 (2.89%)      352 (3.52%)   4,500 (45.00%)
  O wins                472 (4.72%)      391 (3.91%)   1,459 (14.59%)
  Learned states              2,399            2,417            2,505

V1 and V2-A trained against random O. V2-B trained against a much harder
mixed opponent population. Their training win rates should therefore not
be interpreted as a controlled head-to-head comparison of agent quality.

### 5.2 Frozen-policy evaluation

  Agent   Evaluation opponent     X wins     Draws   O wins
  ------- --------------------- -------- --------- --------
  V1      Random                  97.76%     1.55%    0.69%
  V1      Minimax                  0.00%    50.17%   49.83%
  V2-A    Random                  96.99%     2.52%    0.49%
  V2-A    Minimax                  0.00%   100.00%    0.00%
  V2-B    Random                  94.41%     5.59%    0.00%
  V2-B    Tactical                54.77%    45.23%    0.00%
  V2-B    Minimax                  0.00%   100.00%    0.00%

### 5.3 Interpretation

**V1:** The frozen policy performed very well against random O but lost
49.83% of its games against minimax O. Its win-focused value estimates
did not reliably distinguish a safe draw from a move that could allow an
opponent win.

**V2-A:** Changing the draw payoff from 0 to 0.5 was associated with a
large improvement against minimax O: all 10,000 evaluation games ended
in draws. Its random-opponent win rate decreased slightly relative to
V1.

**V2-B:** Training against a mixture of opponents produced a policy that
drew all 10,000 minimax games and had no losses in the tactical or
random evaluation samples. Its win rate against random O was lower than
V1 and V2-A. Its tactical result is informative, but there is no
tactical baseline for V1 or V2-A.

These are empirical results from the reported runs. They do not prove
that the agents are optimal in every reachable state or under every
opponent.

## 6. Target-state investigation

A recurring diagnostic position was:

``` text
 O | X | X
---+---+---
   | O | O
---+---+---
   |   | X
```

X to move, with legal actions 3, 6 and 7.

The minimax analysis reported:

  X action     Minimax score from X's perspective Interpretation
  ---------- ------------------------------------ ------------------------
  3                                             0 Draw with optimal play
  6                                            -1 O can force a win
  7                                            -1 O can force a win

The learned values at this position were:

  Action             V1         V2-A         V2-B
  -------- ------------ ------------ ------------
  3          0.09265101   0.50000000   0.50000000
  6          0.08338591   0.36450000   0.45000000
  7          0.09265101   0.45500000   0.45000000

V1 considered actions 3 and 7 tied at the final inspection. V2-A and
V2-B uniquely preferred action 3.

This is a useful local illustration of how the payoff and training
distribution affected the learned action preferences.

## 7. Main lessons

### 7.1 The objective function matters

V1 optimised the probability of winning under its training conditions.
Because draws and losses both had value zero, it had no direct incentive
to prefer a draw over a loss if the estimated winning probabilities did
not distinguish the actions.

V2-A changed the outcome preferences. A draw became better than a loss,
and the agent learned safer behaviour in the observed experiments.

### 7.2 Values are conditional on the learning setup

A state-value estimate is not an intrinsic, opponent-independent
property of a board. It depends on the policy, opponent behaviour,
reward definition and experience used to estimate it.

### 7.3 Training and evaluation distributions matter

V1's high random-opponent win rate did not imply robustness to minimax.
V2-B exposed the agent to a broader range of behaviours during training,
which changed its observed performance profile.

### 7.4 Greedy behaviour is only as good as the estimates

A greedy policy chooses the highest estimated value. It does not
guarantee a strategically optimal move when the estimates are inaccurate
or tied.

### 7.5 Training scores and frozen-policy scores answer different questions

Training results include exploration and a changing value table. Frozen
evaluation measures the policy after training, with exploration disabled
and no TD updates. They should be reported separately.

## 8. Limitations and threats to interpretation

1.  **Single random seed:** Each version was run once with a fixed seed.
    Results may vary across independent runs.
2.  **Small environment:** Tic-Tac-Toe has a tiny state space and does
    not represent the complexity of large RL problems.
3.  **Opponent coverage:** Only a small set of opponent policies was
    tested.
4.  **Unequal evaluation coverage:** V1 and V2-A were not evaluated
    against the tactical opponent.
5.  **V2-B has seen minimax during training:** Its minimax evaluation is
    not an unseen-opponent generalisation test.
6.  **Fixed step size:** A constant alpha of 0.1 can cause continuing
    value fluctuations and does not provide the same convergence
    guarantees as an appropriately decaying step size under the relevant
    assumptions.
7.  **State representation:** Board symmetries are not canonicalised, so
    symmetric positions are represented separately.
8.  **Initialisation:** Nonterminal states initialise to 0.5. In
    V2-A/V2-B, this is numerically the same as the terminal draw payoff,
    although the states have different meanings.
9.  **Implementation fidelity:** The training loop is a learning
    exercise inspired by the book. Its exact backup timing and treatment
    of terminal transitions should be audited before claiming exact
    equivalence to the textbook algorithm.
10. **Statistical uncertainty:** No confidence intervals or
    repeated-seed estimates were computed.

## 9. Further experiments

Possible next experiments, kept separate from the completed results:

-   Repeat each version over many seeds and report means, standard
    deviations and confidence intervals.
-   Add board-symmetry canonicalisation and compare state counts and
    sample efficiency.
-   Compare fixed alpha with decaying step sizes.
-   Investigate self-play and opponent populations that change over
    training.
-   Test against additional held-out policies.
-   Compare the tabular learner with a model-based or search-augmented
    agent.
-   Audit the update timing against the exact Section 1.5 algorithm and
    write tests for terminal transitions.

## 10. Conclusion

This experiment began as a small implementation of a textbook
Tic-Tac-Toe learner. It became a practical investigation of how reward
design and training experience shape learned behaviour.

V1 demonstrated that strong performance against a random opponent does
not guarantee robustness against a stronger opponent. V2-A showed that
changing the relative value of draws and losses can substantially alter
the resulting policy. V2-B showed that training against a mixture of
opponent behaviours can produce a different balance of performance
across the tested opponents.

The most important outcome is not that one version is universally best.
It is that the same basic tabular learning machinery can produce
materially different policies when the objective or training
distribution changes.

The project therefore served its intended purpose: to make the mechanics
and limitations of reinforcement learning concrete through
implementation, testing, diagnostics and controlled changes.

------------------------------------------------------------------------

## Appendix A --- Recorded experiment configuration

  Parameter                       Value
  ------------------------------- --------
  Episodes per training run       10,000
  Games per evaluation opponent   10,000
  Initial epsilon                 0.1
  Evaluation epsilon              0.0
  Alpha                           0.1
  Training seed                   42
  Agent player                    X (+1)
  Opponent player                 O (-1)

## Appendix B --- Companion graph script

The companion file `plot_rl_experiment_results.py` uses the recorded
results in this report to generate separate Matplotlib figures for:

1.  Training outcomes.
2.  Frozen-policy evaluation outcomes.
3.  Target-state action values.

The plots are descriptive visualisations of the recorded single-seed
results, not additional experiments.
