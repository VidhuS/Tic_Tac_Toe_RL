
import random

from environment import (
    create_board,
    get_legal_actions,
    make_move,
    check_winner,
    is_terminal,
)

from opponent import make_opponent_move
from agent_v2b import RLAgentV2B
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

OPPONENT_PROBABILITIES = {
    "random": 1 / 3,
    "tactical": 1 / 3,
    "minimax": 1 / 3,
}


# ---------------------------------------------------------
# RESULTS HELPERS
# ---------------------------------------------------------

def create_results():
    return {
        "wins": 0,
        "draws": 0,
        "losses": 0,
    }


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


# ---------------------------------------------------------
# TACTICAL OPPONENT
# ---------------------------------------------------------

def find_winning_action(board, player):
    """
    Return an action that immediately wins for player,
    or None if no immediate winning action exists.
    """

    for action in get_legal_actions(board):

        next_board = make_move(board, action, player)

        if check_winner(next_board) == player:
            return action

    return None


def select_tactical_action(board):
    """
    O's tactical policy:

    1. Take an immediate winning move.
    2. Block X's immediate winning move.
    3. Otherwise choose a random legal move.

    This opponent is tactical but not minimax-optimal.
    """

    legal_actions = get_legal_actions(board)

    if not legal_actions:
        raise ValueError("No legal actions available.")

    # Priority 1: O wins immediately if possible.
    winning_action = find_winning_action(board, -1)

    if winning_action is not None:
        return winning_action

    # Priority 2: Block an immediate X win.
    blocking_action = find_winning_action(board, 1)

    if blocking_action is not None:
        return blocking_action

    # Priority 3: Random move.
    return random.choice(legal_actions)


def make_tactical_move(board):

    action = select_tactical_action(board)

    return make_move(board, action, -1)


# ---------------------------------------------------------
# MINIMAX OPPONENT
# ---------------------------------------------------------

def select_minimax_action(board):
    """
    Assumes minimax(board, player) returns a score from
    X's perspective:

        +1 = X win
         0 = draw
        -1 = X loss

    O minimises X's score.
    """

    legal_actions = get_legal_actions(board)

    if not legal_actions:
        raise ValueError("No legal actions available.")

    action_scores = {}

    for action in legal_actions:

        next_board = make_move(board, action, -1)

        # X is next to move after O's action.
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
# OPPONENT SELECTION
# ---------------------------------------------------------

def select_training_opponent():

    return random.choices(
        population=list(OPPONENT_PROBABILITIES.keys()),
        weights=list(OPPONENT_PROBABILITIES.values()),
        k=1,
    )[0]


def make_opponent_move_by_type(board, opponent_type):

    if opponent_type == "random":
        return make_opponent_move(board)

    elif opponent_type == "tactical":
        return make_tactical_move(board)

    elif opponent_type == "minimax":
        return make_minimax_move(board)

    else:
        raise ValueError(f"Unknown opponent type: {opponent_type}")


# ---------------------------------------------------------
# TRAINING
# ---------------------------------------------------------

def play_training_episode(agent, opponent_type):

    board = create_board()

    previous_x_state = None
    previous_move_was_greedy = False

    while True:

        action, was_greedy = agent.select_action_with_info(board)

        x_board = make_move(board, action, agent.player)

        # Same TD update logic as V1 and V2-A.
        if previous_x_state is not None and previous_move_was_greedy:
            agent.update_value(previous_x_state, x_board)

        if is_terminal(x_board):
            return check_winner(x_board) or 0

        o_board = make_opponent_move_by_type(
            x_board,
            opponent_type,
        )

        if is_terminal(o_board):

            if was_greedy:
                agent.update_value(x_board, o_board)

            return check_winner(o_board) or 0

        previous_x_state = x_board
        previous_move_was_greedy = was_greedy

        board = o_board


def train_agent(agent):

    results = create_results()

    opponent_counts = {
        "random": 0,
        "tactical": 0,
        "minimax": 0,
    }

    print("\nTRAINING V2-B AGAINST MIXED OPPONENTS")
    print("=" * 55)

    print("Opponent mixture:")

    for opponent, probability in OPPONENT_PROBABILITIES.items():
        print(f"  {opponent}: {probability:.2%}")

    for episode in range(1, TRAINING_EPISODES + 1):

        # One opponent is selected for the entire episode.
        opponent_type = select_training_opponent()

        opponent_counts[opponent_type] += 1

        result = play_training_episode(
            agent,
            opponent_type,
        )

        record_result(result, results)

        if episode % 1000 == 0:

            print(
                f"Episode {episode:5} | "
                f"Wins: {results['wins']:5} | "
                f"Draws: {results['draws']:4} | "
                f"Losses: {results['losses']:4}"
            )

    print_results(
        "V2-B TRAINING RESULTS",
        results,
        TRAINING_EPISODES,
    )

    print("\nACTUAL TRAINING OPPONENT DISTRIBUTION")
    print("=" * 55)

    for opponent, count in opponent_counts.items():

        print(
            f"{opponent:10}: {count:5} "
            f"({count / TRAINING_EPISODES:.2%})"
        )

    return results, opponent_counts


# ---------------------------------------------------------
# FROZEN POLICY EVALUATION
# ---------------------------------------------------------

def evaluate_agent(agent, opponent_type, games):

    results = create_results()

    for _ in range(games):

        board = create_board()

        while True:

            # Greedy action selection; no exploration.
            action = agent.select_action(board)

            x_board = make_move(board, action, agent.player)

            if is_terminal(x_board):

                result = check_winner(x_board) or 0

                record_result(result, results)

                break

            o_board = make_opponent_move_by_type(
                x_board,
                opponent_type,
            )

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

        next_board = make_move(
            TARGET_BOARD,
            action,
            agent.player,
        )

        value = agent.get_state_value(next_board)

        action_values[action] = value

        print(f"  Action {action}: {value:.8f}")

    best_value = max(action_values.values())

    greedy_actions = [
        action
        for action, value in action_values.items()
        if value == best_value
    ]

    print(f"\nGreedy actions according to V2-B: {greedy_actions}")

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

    agent = RLAgentV2B(
        player=1,
        epsilon=EPSILON,
        alpha=ALPHA,
    )

    # Phase 1: Train on the opponent mixture.
    train_agent(agent)

    print(f"\nLearned states before evaluation: {len(agent.value_table)}")

    # Phase 2: Freeze the learned policy.
    agent.epsilon = 0.0

    print("\nPOLICY FROZEN")
    print("Exploration epsilon: 0.0")
    print("Learning updates during evaluation: disabled")

    frozen_values = agent.value_table.copy()

    # Phase 3: Evaluate separately against each opponent.
    for opponent_type in ("random", "tactical", "minimax"):

        results = evaluate_agent(
            agent,
            opponent_type,
            EVALUATION_GAMES,
        )

        print_results(
            f"V2-B EVALUATION AGAINST {opponent_type.upper()} O",
            results,
            EVALUATION_GAMES,
        )

    # Phase 4: Verify existing learned values are unchanged.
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

    # Phase 5: Inspect the known target position.
    inspect_target_position(agent)

    print("\nV2-B DIAGNOSTICS COMPLETE")
    print("=" * 55)


if __name__ == "__main__":
    main()
