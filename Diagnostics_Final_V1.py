
import random

from environment import (
    create_board,
    get_legal_actions,
    make_move,
    check_winner,
    is_terminal,
)

from opponent import make_opponent_move
from agent import RLAgent
from minmax import minimax


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

TRAINING_EPISODES = 10_000
EVALUATION_GAMES = 10_000

EPSILON = 0.1
ALPHA = 0.1

SEED = 42

TARGET_BOARD = [-1, 1, 1, 0, -1, -1, 0, 0, 1]


# ---------------------------------------------------------
# COMMON HELPERS
# ---------------------------------------------------------

def get_outcome(result):
    if result == 1:
        return "X WIN"
    elif result == -1:
        return "O WIN"
    return "DRAW"


def print_results(title, wins, draws, losses, total):
    print(f"\n{title}")
    print("=" * 55)

    print(f"Games:  {total}")
    print(f"X wins: {wins:5} ({wins / total:.2%})")
    print(f"Draws:  {draws:5} ({draws / total:.2%})")
    print(f"O wins: {losses:5} ({losses / total:.2%})")


def record_result(result, results):
    if result == 1:
        results["wins"] += 1
    elif result == -1:
        results["losses"] += 1
    else:
        results["draws"] += 1


# ---------------------------------------------------------
# MINIMAX OPPONENT
# ---------------------------------------------------------

def select_minimax_action(board):
    """
    Select O's move using the minimax solver.

    Assumption:
        minimax(board, player) returns a score from X's
        perspective:

            +1 = X can force a win
             0 = draw with optimal play
            -1 = O can force a win

    O therefore chooses the action with the lowest score.
    """

    legal_actions = get_legal_actions(board)

    if not legal_actions:
        raise ValueError("No legal actions available.")

    action_scores = {}

    for action in legal_actions:

        next_board = make_move(board, action, -1)

        # After O moves, X is the player to move.
        score = minimax(tuple(next_board), 1)

        action_scores[action] = score

    best_score = min(action_scores.values())

    best_actions = [
        action
        for action, score in action_scores.items()
        if score == best_score
    ]

    return random.choice(best_actions)


def make_minimax_move(board):
    action = select_minimax_action(board)
    return make_move(board, action, -1)


# ---------------------------------------------------------
# TRAINING
# ---------------------------------------------------------

def play_training_episode(agent):

    board = create_board()

    previous_x_state = None
    previous_move_was_greedy = False

    while True:

        action, was_greedy = agent.select_action_with_info(board)

        x_board = make_move(board, action, agent.player)

        # Update the previous post-X state toward the
        # current post-X state, if the previous move was greedy.
        if previous_x_state is not None and previous_move_was_greedy:
            agent.update_value(previous_x_state, x_board)

        if is_terminal(x_board):
            return check_winner(x_board) or 0

        o_board = make_opponent_move(x_board)

        if is_terminal(o_board):

            if was_greedy:
                agent.update_value(x_board, o_board)

            return check_winner(o_board) or 0

        previous_x_state = x_board
        previous_move_was_greedy = was_greedy

        board = o_board


def train_agent(agent):

    results = {
        "wins": 0,
        "draws": 0,
        "losses": 0,
    }

    print("\nTRAINING V1 AGAINST RANDOM O")
    print("=" * 55)

    for episode in range(1, TRAINING_EPISODES + 1):

        result = play_training_episode(agent)
        record_result(result, results)

        if episode % 1000 == 0:
            print(
                f"Episode {episode:5} | "
                f"Wins: {results['wins']:5} | "
                f"Draws: {results['draws']:4} | "
                f"Losses: {results['losses']:4}"
            )

    print_results(
        "TRAINING RESULTS",
        results["wins"],
        results["draws"],
        results["losses"],
        TRAINING_EPISODES,
    )

    return results


# ---------------------------------------------------------
# EVALUATION
# ---------------------------------------------------------

def evaluate_agent(agent, opponent_type, games):

    results = {
        "wins": 0,
        "draws": 0,
        "losses": 0,
    }

    for _ in range(games):

        board = create_board()

        while True:

            # Greedy action selection only.
            # No exploration and no value updates.
            action = agent.select_action(board)

            x_board = make_move(board, action, agent.player)

            if is_terminal(x_board):
                result = check_winner(x_board) or 0
                record_result(result, results)
                break

            if opponent_type == "random":
                o_board = make_opponent_move(x_board)

            elif opponent_type == "minimax":
                o_board = make_minimax_move(x_board)

            else:
                raise ValueError("Unknown opponent type.")

            if is_terminal(o_board):
                result = check_winner(o_board) or 0
                record_result(result, results)
                break

            board = o_board

    return results


# ---------------------------------------------------------
# TARGET POSITION INSPECTION
# ---------------------------------------------------------

def inspect_target_position(agent):

    print("\nTARGET POSITION INSPECTION")
    print("=" * 55)

    symbols = {1: "X", -1: "O", 0: " "}

    for row in range(3):
        print(
            " " + " | ".join(
                symbols[TARGET_BOARD[row * 3 + col]]
                for col in range(3)
            )
        )
        if row < 2:
            print("---+---+---")

    print("\nAction values:")

    action_values = {}

    for action in get_legal_actions(TARGET_BOARD):

        next_board = make_move(TARGET_BOARD, action, agent.player)
        value = agent.get_state_value(next_board)

        action_values[action] = value

        print(f"  Action {action}: {value:.8f}")

    best_value = max(action_values.values())

    greedy_actions = [
        action
        for action, value in action_values.items()
        if value == best_value
    ]

    print(f"\nGreedy actions according to V1: {greedy_actions}")

    print("\nMinimax analysis of X's candidate actions:")

    for action in get_legal_actions(TARGET_BOARD):

        next_board = make_move(TARGET_BOARD, action, 1)
        score = minimax(tuple(next_board), -1)

        print(f"  X action {action}: minimax score {score}")


# ---------------------------------------------------------
# MAIN EXPERIMENT
# ---------------------------------------------------------

def main():

    random.seed(SEED)

    agent = RLAgent(
        player=1,
        epsilon=EPSILON,
        alpha=ALPHA,
    )

    # Phase 1: Train against random O.
    train_agent(agent)

    print(f"\nLearned states before evaluation: {len(agent.value_table)}")

    # Phase 2: Freeze the learned policy.
    # Disable exploration. Evaluation does not call update_value().
    agent.epsilon = 0.0

    print("\nPOLICY FROZEN")
    print("Exploration epsilon: 0.0")
    print("Learning updates during evaluation: disabled")

    # Preserve a copy so we can verify that evaluation
    # has not changed any existing learned values.
    frozen_values = agent.value_table.copy()

    # Phase 3: Evaluate against random O.
    random_results = evaluate_agent(
        agent,
        opponent_type="random",
        games=EVALUATION_GAMES,
    )

    print_results(
        "V1 EVALUATION AGAINST RANDOM O",
        random_results["wins"],
        random_results["draws"],
        random_results["losses"],
        EVALUATION_GAMES,
    )

    # Phase 4: Evaluate against minimax O.
    minimax_results = evaluate_agent(
        agent,
        opponent_type="minimax",
        games=EVALUATION_GAMES,
    )

    print_results(
        "V1 EVALUATION AGAINST MINIMAX O",
        minimax_results["wins"],
        minimax_results["draws"],
        minimax_results["losses"],
        EVALUATION_GAMES,
    )

    # Phase 5: Verify existing learned values were not changed.
    changed_values = [
        state
        for state, value in frozen_values.items()
        if agent.value_table.get(state) != value
    ]

    print("\nFREEZE VERIFICATION")
    print("=" * 55)

    print(f"Existing learned values changed: {len(changed_values)}")
    print(
        "New states initialised during evaluation:",
        len(agent.value_table) - len(frozen_values),
    )

    # Phase 6: Inspect the target position.
    inspect_target_position(agent)

    print("\nFINAL DIAGNOSTICS COMPLETE")
    print("=" * 55)


if __name__ == "__main__":
    main()
