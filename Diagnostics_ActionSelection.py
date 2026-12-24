
import random

from environment import (
    create_board,
    make_move,
    check_winner,
    is_terminal,
)

from opponent import make_opponent_move
from agent import RLAgent


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

EPISODES = 10_000
EPSILON = 0.1
ALPHA = 0.1

TARGET_BOARD = [-1, 1, 1, 0, -1, -1, 0, 0, 1]

TARGET_ACTIONS = [3, 6, 7]


# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------

def print_board(board):
    symbols = {
        1: "X",
        -1: "O",
        0: " "
    }

    for row in range(3):
        cells = [
            symbols[board[row * 3 + col]]
            for col in range(3)
        ]

        print(" " + " | ".join(cells))

        if row < 2:
            print("---+---+---")


def get_action_values(agent, board):
    """
    Calculate the agent's estimated value for each legal
    action by evaluating the resulting board state.
    """

    action_values = {}

    for action in TARGET_ACTIONS:
        next_board = make_move(board, action, agent.player)
        action_values[action] = agent.get_state_value(next_board)

    return action_values


def get_outcome_name(result):
    if result == 1:
        return "X WIN"
    elif result == -1:
        return "O WIN"
    return "DRAW"


# ---------------------------------------------------------
# EPISODE EXECUTION WITH TARGET-BOARD LOGGING
# ---------------------------------------------------------

def play_episode(agent, episode_number, statistics, detailed_logs):
    board = create_board()

    previous_x_state = None
    previous_move_was_greedy = False

    target_encounter = None

    while True:

        # Check whether the agent has reached our target board.
        if board == TARGET_BOARD:

            action_values = get_action_values(agent, board)

            action, was_greedy = agent.select_action_with_info(board)

            encounter = {
                "episode": episode_number,
                "action": action,
                "greedy": was_greedy,
                "action_values": action_values,
                "board_after_x": None,
                "opponent_action": None,
                "outcome": None,
            }

            target_encounter = encounter

            # Execute the selected X move.
            x_board = make_move(board, action, agent.player)

        else:
            action, was_greedy = agent.select_action_with_info(board)
            x_board = make_move(board, action, agent.player)

        # Back up the previous post-X state toward the new
        # post-X state, only when the previous X move was greedy.
        if previous_x_state is not None and previous_move_was_greedy:
            agent.update_value(previous_x_state, x_board)

        if target_encounter is not None and target_encounter["board_after_x"] is None:
            target_encounter["board_after_x"] = x_board.copy()

        # X has won.
        if is_terminal(x_board):
            result = check_winner(x_board) or 0

            if target_encounter is not None:
                target_encounter["outcome"] = get_outcome_name(result)
                detailed_logs.append(target_encounter)

                stats = statistics[target_encounter["action"]]
                stats["count"] += 1
                stats[target_encounter["outcome"]] += 1

            return result

        # O responds.
        o_board = make_opponent_move(x_board)

        if target_encounter is not None and target_encounter["opponent_action"] is None:
            changed_cells = [
                i for i in range(9)
                if x_board[i] != o_board[i]
            ]

            target_encounter["opponent_action"] = (
                changed_cells[0] if changed_cells else None
            )

        # O has won or the game has ended in a draw.
        if is_terminal(o_board):
            result = check_winner(o_board) or 0

            if target_encounter is not None:
                target_encounter["outcome"] = get_outcome_name(result)
                detailed_logs.append(target_encounter)

                stats = statistics[target_encounter["action"]]
                stats["count"] += 1
                stats[target_encounter["outcome"]] += 1

            return result

        # Carry the state forward.
        previous_x_state = x_board
        previous_move_was_greedy = was_greedy
        board = o_board


# ---------------------------------------------------------
# TRAINING AND DIAGNOSTICS
# ---------------------------------------------------------

def main():

    random.seed(42)

    agent = RLAgent(
        player=1,
        epsilon=EPSILON,
        alpha=ALPHA
    )

    statistics = {
        action: {
            "count": 0,
            "X WIN": 0,
            "DRAW": 0,
            "O WIN": 0,
        }
        for action in TARGET_ACTIONS
    }

    detailed_logs = []

    total_wins = 0
    total_draws = 0
    total_losses = 0

    print("\nTRAINING RL AGENT AGAINST RANDOM OPPONENT")
    print("=" * 55)

    for episode in range(1, EPISODES + 1):

        result = play_episode(
            agent,
            episode,
            statistics,
            detailed_logs
        )

        if result == 1:
            total_wins += 1
        elif result == -1:
            total_losses += 1
        else:
            total_draws += 1

    # -----------------------------------------------------
    # TRAINING SUMMARY
    # -----------------------------------------------------

    print("\nTRAINING SUMMARY")
    print("=" * 55)

    print(f"Episodes: {EPISODES}")
    print(f"X wins:   {total_wins} ({total_wins / EPISODES:.2%})")
    print(f"Draws:    {total_draws} ({total_draws / EPISODES:.2%})")
    print(f"O wins:   {total_losses} ({total_losses / EPISODES:.2%})")
    print(f"States learned: {len(agent.value_table)}")

    # -----------------------------------------------------
    # TARGET BOARD SUMMARY
    # -----------------------------------------------------

    print("\nTARGET BOARD")
    print("=" * 55)

    print_board(TARGET_BOARD)

    print("\nX to move. Legal actions: 3, 6, 7")

    print("\nACTION SELECTION STATISTICS")
    print("=" * 55)

    total_encounters = sum(
        stats["count"]
        for stats in statistics.values()
    )

    print(f"Total target-board encounters: {total_encounters}")

    for action, stats in statistics.items():

        count = stats["count"]

        if count == 0:
            continue

        print(f"\nAction {action}")
        print(f"  Selected: {count}")
        print(f"  Selection frequency: {count / total_encounters:.2%}")
        print(f"  X wins: {stats['X WIN']}")
        print(f"  Draws:  {stats['DRAW']}")
        print(f"  O wins: {stats['O WIN']}")

    # -----------------------------------------------------
    # GREEDY VS EXPLORATORY SELECTION
    # -----------------------------------------------------

    greedy_count = sum(
        1 for entry in detailed_logs if entry["greedy"]
    )

    exploratory_count = len(detailed_logs) - greedy_count

    print("\nGREEDY VS EXPLORATORY SELECTION")
    print("=" * 55)

    print(f"Greedy selections:       {greedy_count}")
    print(f"Exploratory selections:  {exploratory_count}")

    # -----------------------------------------------------
    # FINAL ACTION VALUES
    # -----------------------------------------------------

    final_values = get_action_values(agent, TARGET_BOARD)

    print("\nFINAL ACTION VALUES")
    print("=" * 55)

    for action, value in final_values.items():
        print(f"Action {action}: {value:.8f}")

    # -----------------------------------------------------
    # INDIVIDUAL ENCOUNTER LOGS
    # -----------------------------------------------------

    print("\nINDIVIDUAL TARGET-BOARD ENCOUNTERS")
    print("=" * 55)

    for entry in detailed_logs:

        print(
            f"\nEpisode {entry['episode']} | "
            f"Action: {entry['action']} | "
            f"{'GREEDY' if entry['greedy'] else 'EXPLORATORY'}"
        )

        print("Action values:", {
            action: round(value, 6)
            for action, value in entry["action_values"].items()
        })

        print("O response:", entry["opponent_action"])
        print("Final outcome:", entry["outcome"])

    # -----------------------------------------------------
    # FINAL INTERPRETATION DATA
    # -----------------------------------------------------

    print("\nDIAGNOSTIC COMPLETE")
    print("=" * 55)


if __name__ == "__main__":
    main()
