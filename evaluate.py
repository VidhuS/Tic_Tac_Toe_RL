
import random

from environment import (
    create_board,
    make_move,
    get_legal_actions,
    is_terminal,
    check_winner
)

from opponent import make_opponent_move
from agent import RLAgent


def select_greedy_action(agent, board):
    """
    Selects the highest-valued legal action.

    No exploration.
    Does not modify the agent's value table.
    """

    legal_actions = get_legal_actions(board)

    if not legal_actions:
        raise ValueError("No legal actions available.")

    action_values = {}

    for action in legal_actions:

        next_board = board.copy()
        next_board[action] = agent.player

        state = tuple(next_board)

        # Use existing learned value if available.
        # Otherwise, calculate the known terminal value
        # or use the default initial value of 0.5.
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

    max_value = max(action_values.values())

    greedy_actions = [
        action
        for action, value in action_values.items()
        if value == max_value
    ]

    return random.choice(greedy_actions)


def play_evaluation_episode(agent):
    """
    Plays one evaluation game.

    RL agent plays X.
    Random opponent plays O.

    No learning and no exploration.

    Returns:
        1  = Agent wins
       -1  = Opponent wins
        0  = Draw
    """

    board = create_board()

    while True:

        # RL agent plays X using frozen policy
        action = select_greedy_action(agent, board)

        board = make_move(board, action, agent.player)

        if is_terminal(board):
            return check_winner(board) or 0

        # Random opponent plays O
        board = make_opponent_move(board)

        if is_terminal(board):
            return check_winner(board) or 0


def evaluate(agent, episodes=10000, report_every=1000, seed=42):
    """
    Evaluates a trained agent without updating its values.

    Returns evaluation statistics.
    """

    if episodes <= 0:
        raise ValueError("Episodes must be positive.")

    if report_every <= 0:
        raise ValueError("report_every must be positive.")

    if agent.player != 1:
        raise ValueError("This evaluation setup expects the agent to play X.")

    random.seed(seed)

    # Preserve the original value table.
    original_value_table = agent.value_table.copy()

    wins = 0
    draws = 0
    losses = 0

    # Track results from the previous reporting interval.
    wins_before = 0
    draws_before = 0
    losses_before = 0

    for episode in range(1, episodes + 1):

        outcome = play_evaluation_episode(agent)

        if outcome == 1:
            wins += 1

        elif outcome == -1:
            losses += 1

        else:
            draws += 1

        if episode % report_every == 0:

            start = episode - report_every

            recent_wins = wins - wins_before
            recent_draws = draws - draws_before
            recent_losses = losses - losses_before

            print(f"\nEvaluation episode {episode}/{episodes}")
            print(f"Win rate:  {recent_wins / report_every * 100:.2f}%")
            print(f"Draw rate: {recent_draws / report_every * 100:.2f}%")
            print(f"Loss rate: {recent_losses / report_every * 100:.2f}%")

            wins_before = wins
            draws_before = draws
            losses_before = losses

    # Verify that evaluation did not change learned values.
    assert agent.value_table == original_value_table, (
        "Evaluation unexpectedly modified the value table."
    )

    print("\n========== EVALUATION RESULTS ==========")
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
        "loss_rate": losses / episodes
    }


if __name__ == "__main__":

    # Recreate and train the agent before evaluation.
    agent = RLAgent(
        player=1,
        epsilon=0.1,
        alpha=0.1
    )

    print("Training agent...")
    from train import train

    train(
        agent,
        episodes=10000,
        report_every=1000
    )

    print("\nTraining complete. Starting frozen-policy evaluation...")

    # Evaluation uses greedy actions only.
    agent.epsilon = 0

    evaluate(
        agent,
        episodes=10000,
        report_every=1000,
        seed=42
    )
