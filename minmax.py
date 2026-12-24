
import random
from functools import lru_cache

from environment import (
    create_board,
    make_move,
    get_legal_actions,
    is_terminal,
    check_winner,
)

from agent import RLAgent
from train import train


# ==================================================
# 1. MINIMAX ALGORITHM WITH MEMOIZATION
# ==================================================

@lru_cache(maxsize=None)
def minimax(state, current_player):
    """
    Cached Minimax algorithm.

    Parameters:
        state: Immutable board tuple.
        current_player: 1 for X, -1 for O.

    Returns:
         1 = X wins
         0 = Draw
        -1 = O wins

    Each unique (board, player) combination is
    evaluated only once.
    """

    board = list(state)

    # Terminal state evaluation.
    if is_terminal(board):

        winner = check_winner(board)

        if winner == 1:
            return 1

        if winner == -1:
            return -1

        return 0

    legal_actions = get_legal_actions(board)

    if current_player == 1:

        # X maximises the outcome.
        best_score = float("-inf")

        for action in legal_actions:

            next_board = make_move(
                board,
                action,
                1
            )

            score = minimax(
                tuple(next_board),
                -1
            )

            best_score = max(best_score, score)

        return best_score

    else:

        # O minimises the outcome.
        best_score = float("inf")

        for action in legal_actions:

            next_board = make_move(
                board,
                action,
                -1
            )

            score = minimax(
                tuple(next_board),
                1
            )

            best_score = min(best_score, score)

        return best_score


# ==================================================
# 2. MINIMAX OPPONENT
# ==================================================

def select_minimax_action(board):
    """
    Selects an optimal move for O.

    If multiple moves have the same optimal
    outcome, randomly selects between them.
    """

    legal_actions = get_legal_actions(board)

    if not legal_actions:
        raise ValueError("No legal actions available.")

    best_score = float("inf")
    best_actions = []

    for action in legal_actions:

        next_board = make_move(
            board,
            action,
            -1
        )

        score = minimax(
            tuple(next_board),
            1
        )

        if score < best_score:

            best_score = score
            best_actions = [action]

        elif score == best_score:

            best_actions.append(action)

    return random.choice(best_actions)


def make_minimax_move(board):

    action = select_minimax_action(board)

    return make_move(
        board,
        action,
        -1
    )


# ==================================================
# 3. FROZEN RL AGENT POLICY
# ==================================================

def select_greedy_action(agent, board):
    """
    Selects the highest-valued action using
    the trained RL agent's value table.

    No exploration.
    No learning.
    """

    legal_actions = get_legal_actions(board)

    if not legal_actions:
        raise ValueError("No legal actions available.")

    action_values = {}

    for action in legal_actions:

        next_board = board.copy()
        next_board[action] = agent.player

        state = tuple(next_board)

        if state in agent.value_table:

            value = agent.value_table[state]

        else:

            winner = check_winner(next_board)

            if winner == agent.player:
                value = 1.0

            elif winner is not None:
                value = 0.0

            elif 0 not in next_board:
                value = 0.0

            else:
                value = 0.5

        action_values[action] = value

    best_value = max(action_values.values())

    best_actions = [
        action
        for action, value in action_values.items()
        if value == best_value
    ]

    return random.choice(best_actions)


# ==================================================
# 4. PLAY ONE GAME
# ==================================================

def play_episode(agent):
    """
    X = Frozen RL agent
    O = Minimax opponent

    Returns:
         1 = RL agent wins
         0 = Draw
        -1 = Minimax wins
    """

    board = create_board()

    while True:

        # RL agent plays X.
        action = select_greedy_action(
            agent,
            board
        )

        board = make_move(
            board,
            action,
            agent.player
        )

        if is_terminal(board):

            return check_winner(board) or 0

        # Minimax opponent plays O.
        board = make_minimax_move(board)

        if is_terminal(board):

            return check_winner(board) or 0


# ==================================================
# 5. EVALUATION
# ==================================================

def evaluate(
    agent,
    episodes=10000,
    report_every=1000,
    seed=42
):

    if episodes <= 0:
        raise ValueError("Episodes must be positive.")

    if report_every <= 0:
        raise ValueError("report_every must be positive.")

    if agent.player != 1:
        raise ValueError(
            "This experiment expects the RL agent to play X."
        )

    random.seed(seed)

    # Snapshot learned values.
    original_value_table = agent.value_table.copy()

    # Reset cache before evaluation.
    minimax.cache_clear()

    wins = 0
    draws = 0
    losses = 0

    wins_before = 0
    draws_before = 0
    losses_before = 0

    print("\nStarting Minimax evaluation...")
    print(f"Games: {episodes}")
    print(f"RL agent: X")
    print(f"Minimax opponent: O")

    for episode in range(1, episodes + 1):

        outcome = play_episode(agent)

        if outcome == 1:
            wins += 1

        elif outcome == -1:
            losses += 1

        else:
            draws += 1

        # Report progress.
        if episode % report_every == 0 or episode == episodes:

            interval_size = (
                episode - ((episode - 1) // report_every)
                * report_every
            )

            recent_wins = wins - wins_before
            recent_draws = draws - draws_before
            recent_losses = losses - losses_before

            print(
                f"\nMinimax evaluation "
                f"{episode}/{episodes}"
            )

            print(
                f"Win rate:  "
                f"{recent_wins / interval_size * 100:.2f}%"
            )

            print(
                f"Draw rate: "
                f"{recent_draws / interval_size * 100:.2f}%"
            )

            print(
                f"Loss rate: "
                f"{recent_losses / interval_size * 100:.2f}%"
            )

            wins_before = wins
            draws_before = draws
            losses_before = losses

    # Verify frozen policy did not learn.
    assert agent.value_table == original_value_table, (
        "Evaluation unexpectedly modified the value table."
    )

    # Final results.
    print("\n========== MINIMAX RESULTS ==========")

    print(f"Games played: {episodes}")
    print(f"Wins:         {wins}")
    print(f"Draws:        {draws}")
    print(f"Losses:       {losses}")

    print(
        f"Win rate:     "
        f"{wins / episodes * 100:.2f}%"
    )

    print(
        f"Draw rate:    "
        f"{draws / episodes * 100:.2f}%"
    )

    print(
        f"Loss rate:    "
        f"{losses / episodes * 100:.2f}%"
    )

    print(f"States stored: {len(agent.value_table)}")

    # Minimax cache statistics.
    print("\n========== MINIMAX CACHE STATISTICS ==========")
    print(minimax.cache_info())

    return {
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": wins / episodes,
        "draw_rate": draws / episodes,
        "loss_rate": losses / episodes,
        "cache_info": minimax.cache_info(),
    }


# ==================================================
# 6. MAIN EXPERIMENT
# ==================================================

if __name__ == "__main__":

    agent = RLAgent(
        player=1,
        epsilon=0.1,
        alpha=0.1
    )

    print(
        "========== TRAINING AGAINST RANDOM OPPONENT =========="
    )

    train(
        agent,
        episodes=10000,
        report_every=1000
    )

    print(
        "\n========== EVALUATING AGAINST MINIMAX OPPONENT =========="
    )

    evaluate(
        agent,
        episodes=10000,
        report_every=1000,
        seed=42
    )
