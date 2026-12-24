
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
from minmax import (
    minimax,
    select_minimax_action,
)


# ==================================================
# 1. BOARD DISPLAY
# ==================================================

def display_board(board):

    symbols = {
        1: "X",
        -1: "O",
        0: " "
    }

    print("\n")
    for row in range(3):

        start = row * 3

        cells = [
            symbols[board[start + col]]
            for col in range(3)
        ]

        print(f" {cells[0]} | {cells[1]} | {cells[2]} ")

        if row < 2:
            print("---+---+---")

    print("\n")


def describe_outcome(outcome):

    if outcome == 1:
        return "RL AGENT WINS"

    if outcome == -1:
        return "MINIMAX WINS"

    return "DRAW"


# ==================================================
# 2. INSPECT RL ACTION VALUES
# ==================================================

def inspect_agent_decision(agent, board):

    legal_actions = get_legal_actions(board)

    print("\n========== RL DECISION ANALYSIS ==========")

    print("Current board:")
    display_board(board)

    print("Legal actions and estimated values:")

    action_values = {}

    for action in legal_actions:

        next_board = board.copy()
        next_board[action] = agent.player

        state = tuple(next_board)

        if state in agent.value_table:

            value = agent.value_table[state]
            known = True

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

            known = False

        action_values[action] = value

        print(
            f"Action {action} | "
            f"Value: {value:.4f} | "
            f"{'Learned' if known else 'Unseen/default'}"
        )

    best_value = max(action_values.values())

    best_actions = [
        action
        for action, value in action_values.items()
        if value == best_value
    ]

    print("\nHighest-valued actions:", best_actions)
    print("Highest estimated value:", best_value)

    return action_values


# ==================================================
# 3. INSPECT MINIMAX RESPONSE
# ==================================================

def inspect_minimax_responses(board):

    print("\n========== MINIMAX RESPONSE ANALYSIS ==========")

    legal_actions = get_legal_actions(board)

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

        if score == -1:
            interpretation = "Minimax can force an O win"

        elif score == 0:
            interpretation = "Minimax can force at least a draw"

        else:
            interpretation = "X can force a win"

        print(
            f"O action {action} | "
            f"Minimax score: {score} | "
            f"{interpretation}"
        )


# ==================================================
# 4. PLAY ONE DIAGNOSTIC GAME
# ==================================================

def play_diagnostic_episode(agent, game_number=1, verbose=True):

    board = create_board()

    move_number = 1

    first_losing_decision = None
    game_history = []

    if verbose:

        print("\n")
        print("=" * 55)
        print(f"DIAGNOSTIC GAME {game_number}")
        print("=" * 55)

    while True:

        # ------------------------------------------
        # RL AGENT TURN: X
        # ------------------------------------------

        if verbose:

            print(f"\nMOVE {move_number}: RL AGENT (X)")

            action_values = inspect_agent_decision(
                agent,
                board
            )

        else:

            action_values = None

        # Greedy RL action selection.
        legal_actions = get_legal_actions(board)

        if action_values is None:

            action_values = {}

            for action in legal_actions:

                next_board = board.copy()
                next_board[action] = agent.player

                state = tuple(next_board)

                if state in agent.value_table:
                    value = agent.value_table[state]
                else:
                    value = agent.get_state_value(next_board)

                action_values[action] = value

        best_value = max(action_values.values())

        best_actions = [
            action
            for action, value in action_values.items()
            if value == best_value
        ]

        chosen_action = random.choice(best_actions)

        # Evaluate the strategic consequences of each
        # possible X action using perfect play.
        losing_actions = []

        for action in legal_actions:

            next_board = make_move(
                board,
                action,
                agent.player
            )

            if is_terminal(next_board):
                continue

            # Minimax now plays O.
            o_best_score = minimax(
                tuple(next_board),
                -1
            )

            if o_best_score == -1:
                losing_actions.append(action)

        # Record whether the chosen move permits
        # Minimax to force a win.
        chosen_move_loses = chosen_action in losing_actions

        if chosen_move_loses and first_losing_decision is None:

            first_losing_decision = {
                "move_number": move_number,
                "board": board.copy(),
                "chosen_action": chosen_action,
                "action_values": action_values.copy(),
                "losing_actions": losing_actions.copy(),
            }

        if verbose:

            print(f"\nRL chooses action: {chosen_action}")
            print(f"Estimated value: {action_values[chosen_action]:.4f}")

            print(
                "Does this move allow Minimax to force a win? ",
                "YES" if chosen_move_loses else "NO"
            )

        board = make_move(
            board,
            chosen_action,
            agent.player
        )

        game_history.append({
            "player": "X",
            "action": chosen_action,
            "board": board.copy(),
        })

        if verbose:

            print("Board after X move:")
            display_board(board)

        if is_terminal(board):

            outcome = check_winner(board) or 0

            break

        # ------------------------------------------
        # MINIMAX TURN: O
        # ------------------------------------------

        if verbose:

            print(f"\nMOVE {move_number}: MINIMAX (O)")

        opponent_action = select_minimax_action(board)

        if verbose:

            print(f"Minimax chooses action: {opponent_action}")

        board = make_move(
            board,
            opponent_action,
            -1
        )

        game_history.append({
            "player": "O",
            "action": opponent_action,
            "board": board.copy(),
        })

        if verbose:

            print("Board after O move:")
            display_board(board)

        if is_terminal(board):

            outcome = check_winner(board) or 0

            break

        move_number += 1

    if verbose:

        print("\n========== GAME RESULT ==========")
        print(describe_outcome(outcome))

        if first_losing_decision:

            print("\nFIRST LOSING DECISION FOUND")

            print(
                "Move number:",
                first_losing_decision["move_number"]
            )

            print(
                "Chosen action:",
                first_losing_decision["chosen_action"]
            )

            print(
                "Actions allowing a forced loss:",
                first_losing_decision["losing_actions"]
            )

            print("\nMinimax response analysis:")

            inspect_minimax_responses(
                first_losing_decision["board"]
            )

        else:

            print(
                "\nNo decision allowing a forced loss was identified."
            )

    return {
        "outcome": outcome,
        "first_losing_decision": first_losing_decision,
        "history": game_history,
    }


# ==================================================
# 5. FIND LOSING GAMES
# ==================================================

def find_losing_games(
    agent,
    games_to_find=3,
    max_games=1000,
    verbose=True
):

    found = 0
    examined = 0

    print("\n========== SEARCHING FOR LOSING GAMES ==========")

    while found < games_to_find and examined < max_games:

        examined += 1

        result = play_diagnostic_episode(
            agent,
            game_number=examined,
            verbose=False
        )

        if result["outcome"] == -1:

            found += 1

            print(
                f"\nFound losing game {found}/{games_to_find}"
            )

            print(f"Game number: {examined}")

            if verbose:

                # Replay the same game for detailed output.
                # Use the recorded RL decisions and opponent
                # moves to reproduce the exact sequence.
                print("\nReplaying recorded game:")

                for entry in result["history"]:

                    print(
                        f"\nPlayer {entry['player']} "
                        f"chose action {entry['action']}"
                    )

                    display_board(entry["board"])

                decision = result["first_losing_decision"]

                if decision:

                    print("\nFirst losing decision:")
                    print("Move:", decision["move_number"])
                    print("Chosen action:", decision["chosen_action"])
                    print("Action values:", decision["action_values"])
                    print("Losing actions:", decision["losing_actions"])

                    print("\nMinimax response analysis:")
                    inspect_minimax_responses(decision["board"])

    print("\n========== DIAGNOSTIC SEARCH SUMMARY ==========")

    print(f"Games examined: {examined}")
    print(f"Losing games found: {found}")

    return found


# ==================================================
# 6. MAIN EXPERIMENT
# ==================================================

if __name__ == "__main__":

    random.seed(42)

    agent = RLAgent(
        player=1,
        epsilon=0.1,
        alpha=0.1
    )

    print("========== TRAINING RL AGENT ==========")

    train(
        agent,
        episodes=10000,
        report_every=1000
    )

    print("\n========== MINIMAX DIAGNOSTICS ==========")

    # Reset Minimax cache before diagnostic search.
    minimax.cache_clear()

    find_losing_games(
        agent,
        games_to_find=3,
        max_games=1000,
        verbose=True
    )

    print("\n========== MINIMAX CACHE STATISTICS ==========")
    print(minimax.cache_info())
