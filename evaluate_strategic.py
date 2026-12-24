
import random

from environment import (
    create_board,
    make_move,
    get_legal_actions,
    is_terminal,
    check_winner,
)

from agent import RLAgent
from train import train


# --------------------------------------------------
# RULE-BASED OPPONENT
# --------------------------------------------------

def select_strategic_action(board):
    """
    Selects an action using simple tactical priorities:

    1. Win immediately.
    2. Block the agent's immediate win.
    3. Take the centre.
    4. Take a corner.
    5. Take a side.
    """

    legal_actions = get_legal_actions(board)

    if not legal_actions:
        raise ValueError("No legal actions available.")

    # Priority 1: Can O win immediately?
    for action in legal_actions:
        next_board = make_move(board, action, -1)

        if check_winner(next_board) == -1:
            return action

    # Priority 2: Can X win on its next move?
    for action in legal_actions:
        next_board = make_move(board, action, 1)

        if check_winner(next_board) == 1:
            return action

    # Priority 3: Take the centre.
    if 4 in legal_actions:
        return 4

    # Priority 4: Take a corner.
    corners = [action for action in [0, 2, 6, 8]
               if action in legal_actions]

    if corners:
        return random.choice(corners)

    # Priority 5: Take a side.
    sides = [action for action in [1, 3, 5, 7]
             if action in legal_actions]

    if sides:
        return random.choice(sides)

    raise RuntimeError("No strategic action could be selected.")


def make_strategic_opponent_move(board):
    action = select_strategic_action(board)
    return make_move(board, action, -1)


# --------------------------------------------------
# FROZEN RL POLICY
# --------------------------------------------------

def select_greedy_action(agent, board):
    """
    Selects a highest-valued action.

    No exploration.
    No value-table updates.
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


# --------------------------------------------------
# PLAY ONE EVALUATION GAME
# --------------------------------------------------

def play_episode(agent):
    """
    X = Frozen RL agent
    O = Strategic rule-based opponent

    Returns:
        1  = RL agent wins
       -1  = Strategic opponent wins
        0  = Draw
    """

    board = create_board()

    while True:

        # RL agent plays X.
        action = select_greedy_action(agent, board)
        board = make_move(board, action, agent.player)

        if is_terminal(board):
            return check_winner(board) or 0

        # Strategic opponent plays O.
        board = make_strategic_opponent_move(board)

        if is_terminal(board):
            return check_winner(board) or 0


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def evaluate(agent, episodes=10000, report_every=1000, seed=42):

    if episodes <= 0:
        raise ValueError("Episodes must be positive.")

    if report_every <= 0:
        raise ValueError("report_every must be positive.")

    if agent.player != 1:
        raise ValueError("This experiment expects the RL agent to play X.")

    random.seed(seed)

    original_value_table = agent.value_table.copy()

    wins = 0
    draws = 0
    losses = 0

    wins_before = 0
    draws_before = 0
    losses_before = 0

    for episode in range(1, episodes + 1):

        outcome = play_episode(agent)

        if outcome == 1:
            wins += 1
        elif outcome == -1:
            losses += 1
        else:
            draws += 1

        if episode % report_every == 0 or episode == episodes:

            interval_size = episode % report_every

            if interval_size == 0:
                interval_size = report_every

            recent_wins = wins - wins_before
            recent_draws = draws - draws_before
            recent_losses = losses - losses_before

            print(f"\nEvaluation episode {episode}/{episodes}")
            print(f"Win rate:  {recent_wins / interval_size * 100:.2f}%")
            print(f"Draw rate: {recent_draws / interval_size * 100:.2f}%")
            print(f"Loss rate: {recent_losses / interval_size * 100:.2f}%")

            wins_before = wins
            draws_before = draws
            losses_before = losses

    # Confirm that evaluation did not modify learned values.
    assert agent.value_table == original_value_table, (
        "Evaluation unexpectedly modified the value table."
    )

    print("\n========== STRATEGIC OPPONENT RESULTS ==========")
    print(f"Games played: {episodes}")
    print(f"Wins:         {wins}")
    print(f"Draws:        {draws}")
    print(f"Losses:       {losses}")
    print(f"Win rate:     {wins / episodes * 100:.2f}%")
    print(f"Draw rate:    {draws / episodes * 100:.2f}%")
    print(f"Loss rate:    {losses / episodes * 100:.2f}%")
    print(f"States stored: {len(agent.value_table)}")

    return {
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": wins / episodes,
        "draw_rate": draws / episodes,
        "loss_rate": losses / episodes,
    }


# --------------------------------------------------
# MAIN EXPERIMENT
# --------------------------------------------------

if __name__ == "__main__":

    agent = RLAgent(
        player=1,
        epsilon=0.1,
        alpha=0.1
    )

    print("========== TRAINING AGAINST RANDOM OPPONENT ==========")

    train(
        agent,
        episodes=10000,
        report_every=1000
    )

    print("\n========== EVALUATING AGAINST STRATEGIC OPPONENT ==========")

    evaluate(
        agent,
        episodes=10000,
        report_every=1000,
        seed=42
    )
