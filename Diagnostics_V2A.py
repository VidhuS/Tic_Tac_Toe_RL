
import random

from environment import (
    create_board,
    get_legal_actions,
    make_move,
    check_winner,
    is_terminal,
)

from opponent import make_opponent_move
from agent_v2a import RLAgentV2A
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

def record_result(result, results):

    if result == 1:
        results["wins"] += 1

    elif result == -1:
        results["losses"] += 1

    else:
        results["draws"] += 1


def print_results(title, results, total):

    print(f"\n{title}")
    print("=" * 55)

    print(f"Games:  {total}")
    print(
        f"X wins: {results['wins']:5} "
        f"({results['wins'] / total:.2%})"
    )
    print(
        f"Draws:  {results['draws']:5} "
        f"({results['draws'] / total:.2%})"
    )
    print(
        f"O wins: {results['losses']:5} "
        f"({results['losses'] / total:.2%})"
    )


def create_results():

    return {
        "wins": 0,
        "draws": 0,
        "losses": 0,
    }


# ---------------------------------------------------------
# MINIMAX OPPONENT
# ---------------------------------------------------------

def select_minimax_action(board):

    legal_actions = get_legal_actions(board)

    if not legal_actions:
        raise ValueError("No legal actions available.")

    action_scores = {}

    for action in legal_actions:

        next_board = make_move(board, action, -1)

        # After O moves, X is next.
        # Score is assumed to be from X's perspective.
        score = minimax(tuple(next_board), 1)

        action_scores[action] = score

    # O wants to minimise X's score.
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

        # Same V1 training logic.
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

    results = create_results()

    print("\nTRAINING V2-A AGAINST RANDOM O")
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
        "V2-A TRAINING RESULTS",
        results,
        TRAINING_EPISODES,
    )

    return results


# ---------------------------------------------------------
# FROZEN POLICY EVALUATION
# ---------------------------------------------------------

def evaluate_agent(agent, opponent_type, games):

    results = create_results()

    for _ in range(games):

        board = create_board()

        while True:

            # Greedy policy only. No exploration.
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

    symbols = {
        1: "X",
        -1: "O",
        0: " ",
    }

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

    print(f"\nGreedy actions according to V2-A: {greedy_actions}")

    print("\nMinimax analysis of X's candidate actions:")

    for action in get_legal_actions(TARGET_BOARD):

        next_board = make_move(TARGET_BOARD, action, 1)

        score = minimax(tuple(next_board), -1)

        print(f"  X action {action}: minimax score {score}")


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    random.seed(SEED)

    agent = RLAgentV2A(
        player=1,
        epsilon=EPSILON,
        alpha=ALPHA,
    )

    # Phase 1: Training.
    train_agent(agent)

    print(f"\nLearned states before evaluation: {len(agent.value_table)}")

    # Phase 2: Freeze policy.
    agent.epsilon = 0.0

    print("\nPOLICY FROZEN")
    print("Exploration epsilon: 0.0")
    print("Learning updates during evaluation: disabled")

    frozen_values = agent.value_table.copy()

    # Phase 3: Random opponent evaluation.
    random_results = evaluate_agent(
        agent,
        opponent_type="random",
        games=EVALUATION_GAMES,
    )

    print_results(
        "V2-A EVALUATION AGAINST RANDOM O",
        random_results,
        EVALUATION_GAMES,
    )

    # Phase 4: Minimax opponent evaluation.
    minimax_results = evaluate_agent(
        agent,
        opponent_type="minimax",
        games=EVALUATION_GAMES,
    )

    print_results(
        "V2-A EVALUATION AGAINST MINIMAX O",
        minimax_results,
        EVALUATION_GAMES,
    )

    # Phase 5: Verify frozen table.
    changed_values = [
        state
        for state, value in frozen_values.items()
        if agent.value_table.get(state) != value
    ]

    new_states = len(agent.value_table) - len(frozen_values)

    print("\nFREEZE VERIFICATION")
    print("=" * 55)

    print(f"Existing learned values changed: {len(changed_values)}")
    print(f"New states initialised: {new_states}")

    # Phase 6: Inspect target position.
    inspect_target_position(agent)

    print("\nV2-A DIAGNOSTICS COMPLETE")
    print("=" * 55)


if __name__ == "__main__":
    main()
