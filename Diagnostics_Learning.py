
import random

from agent import RLAgent
from environment import (
    check_winner,
    create_board,
    get_legal_actions,
    is_terminal,
    make_move,
)
from minmax import minimax
from opponent import make_opponent_move

# ============================================================
# 1. TARGET BOARD
# ============================================================

# Board from the losing game:
#
#  O | X | X
# ---+---+---
#    | O | O
# ---+---+---
#    |   | X
#
# X is to move.

TARGET_BOARD = [
    -1, 1, 1,
     0, -1, -1,
     0, 0, 1
]

TARGET_STATE = tuple(TARGET_BOARD)

# Actions whose learned values we want to trace.
TRACKED_ACTIONS = [3, 7]


def make_candidate_states(board, actions, player=1):

    states = {}

    for action in actions:

        next_board = make_move(
            board,
            action,
            player
        )

        states[action] = tuple(next_board)

    return states


TRACKED_STATES = make_candidate_states(
    TARGET_BOARD,
    TRACKED_ACTIONS
)


# ============================================================
# 2. BOARD DISPLAY
# ============================================================

def display_board(board):

    symbols = {
        1: "X",
        -1: "O",
        0: " "
    }

    print()

    for row in range(3):

        start = row * 3

        cells = [
            symbols[board[start + col]]
            for col in range(3)
        ]

        print(f" {cells[0]} | {cells[1]} | {cells[2]} ")

        if row < 2:
            print("---+---+---")

    print()


# ============================================================
# 3. VALUE INSPECTION
# ============================================================

def read_state_value(agent, state):

    if state in agent.value_table:
        return agent.value_table[state], True

    return 0.5, False


def inspect_target_values(agent, episode, decision_number):

    print("\n" + "=" * 60)
    print("TARGET BOARD ENCOUNTERED DURING TRAINING")
    print("=" * 60)

    print(f"Episode: {episode}")
    print(f"Decision number: {decision_number}")

    display_board(TARGET_BOARD)

    for action, state in TRACKED_STATES.items():

        value, learned = read_state_value(agent, state)

        print(
            f"Action {action}: "
            f"Value = {value:.8f} | "
            f"{'In value table' if learned else 'Default estimate'}"
        )


# ============================================================
# 4. RECORD TD UPDATES
# ============================================================

def tracked_update(agent, current_board, next_board, episode, events):

    current_state = tuple(current_board)

    old_value = agent.get_state_value(current_board)

    new_target = agent.get_state_value(next_board)

    updated_value = agent.update_value(
        current_board,
        next_board
    )

    if current_state in TRACKED_STATES.values():

        action = next(
            action
            for action, state in TRACKED_STATES.items()
            if state == current_state
        )

        event = {
            "episode": episode,
            "action": action,
            "old_value": old_value,
            "target_value": new_target,
            "updated_value": updated_value,
        }

        events.append(event)

        print(
            f"\n[TRACKED TD UPDATE] Episode {episode}"
        )

        print(f"Candidate action: {action}")
        print(f"Old value:       {old_value:.8f}")
        print(f"Target value:    {new_target:.8f}")
        print(f"Updated value:   {updated_value:.8f}")


# ============================================================
# 5. INSTRUMENTED TRAINING EPISODE
# ============================================================

def play_training_episode(
    agent,
    episode,
    target_encounters,
    update_events
):

    board = create_board()

    previous_x_state = None
    previous_move_was_greedy = False

    decision_number = 0

    while True:

        decision_number += 1

        # Record visits to the target decision state.
        if tuple(board) == TARGET_STATE:

            target_encounters.append({
                "episode": episode,
                "decision": decision_number,
            })

            inspect_target_values(
                agent,
                episode,
                decision_number
            )

        # X chooses an action.
        action, was_greedy = agent.select_action_with_info(board)

        x_board = make_move(
            board,
            action,
            agent.player
        )

        # Backup the previous eligible X state.
        if (
            previous_x_state is not None
            and previous_move_was_greedy
        ):

            tracked_update(
                agent,
                previous_x_state,
                x_board,
                episode,
                update_events
            )

        if is_terminal(x_board):

            return check_winner(x_board) or 0

        # Random opponent plays O.
        o_board = make_opponent_move(x_board)

        if is_terminal(o_board):

            if was_greedy:

                tracked_update(
                    agent,
                    x_board,
                    o_board,
                    episode,
                    update_events
                )

            return check_winner(o_board) or 0

        previous_x_state = x_board
        previous_move_was_greedy = was_greedy

        board = o_board


# ============================================================
# 6. INSTRUMENTED TRAINING
# ============================================================

def diagnostic_training(
    agent,
    episodes=10000,
    report_every=1000
):

    target_encounters = []
    update_events = []

    wins = 0
    draws = 0
    losses = 0

    wins_before = 0
    draws_before = 0
    losses_before = 0

    print("\n========== INSTRUMENTED TRAINING ==========")

    for episode in range(1, episodes + 1):

        outcome = play_training_episode(
            agent,
            episode,
            target_encounters,
            update_events
        )

        if outcome == 1:
            wins += 1

        elif outcome == -1:
            losses += 1

        else:
            draws += 1

        if episode % report_every == 0:

            start = episode - report_every

            print(f"\nEpisode {episode}/{episodes}")

            print(
                f"Win rate:  {(wins - wins_before) / report_every * 100:.2f}%"
            )

            print(
                f"Draw rate: {(draws - draws_before) / report_every * 100:.2f}%"
            )

            print(
                f"Loss rate: {(losses - losses_before) / report_every * 100:.2f}%"
            )

            print(
                f"States learned: {len(agent.value_table)}"
            )

            wins_before = wins
            draws_before = draws
            losses_before = losses

    return {
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "target_encounters": target_encounters,
        "update_events": update_events,
    }


# ============================================================
# 7. MINIMAX ANALYSIS OF EACH CANDIDATE X ACTION
# ============================================================

def analyse_target_actions():

    print("\n========== TARGET ACTION ANALYSIS ==========")

    display_board(TARGET_BOARD)

    for action in get_legal_actions(TARGET_BOARD):

        next_board = make_move(
            TARGET_BOARD,
            action,
            1
        )

        print(f"\nX plays action {action}:")

        display_board(next_board)

        if is_terminal(next_board):

            winner = check_winner(next_board)

            print(f"Terminal outcome: {winner}")

            continue

        # Evaluate O's best possible response after
        # this particular X action.
        o_score = minimax(
            tuple(next_board),
            -1
        )

        if o_score == -1:
            result = "O can force a win"

        elif o_score == 0:
            result = "O can force at least a draw"

        else:
            result = "X can force a win"

        print(f"Minimax score: {o_score}")
        print(f"Result: {result}")

        print("O's possible responses:")

        for o_action in get_legal_actions(next_board):

            after_o = make_move(
                next_board,
                o_action,
                -1
            )

            if is_terminal(after_o):
                score = check_winner(after_o) or 0

            else:
                score = minimax(
                    tuple(after_o),
                    1
                )

            print(
                f"  O action {o_action}: "
                f"Minimax score {score}"
            )


# ============================================================
# 8. FINAL LEARNING HISTORY REPORT
# ============================================================

def print_learning_history(results, agent):

    encounters = results["target_encounters"]
    events = results["update_events"]

    print("\n========== LEARNING HISTORY ==========")

    print(f"Target board encounters: {len(encounters)}")

    print(f"Tracked TD updates: {len(events)}")

    print("\nFinal candidate values:")

    for action, state in TRACKED_STATES.items():

        value, learned = read_state_value(agent, state)

        print(
            f"Action {action}: "
            f"{value:.8f} | "
            f"{'Learned' if learned else 'Default'}"
        )

    print("\nLast 20 tracked updates:")

    for event in events[-20:]:

        print(
            f"Episode {event['episode']} | "
            f"Action {event['action']} | "
            f"Old: {event['old_value']:.6f} | "
            f"Target: {event['target_value']:.6f} | "
            f"New: {event['updated_value']:.6f}"
        )

    print("\nTraining summary:")

    print(f"Wins:   {results['wins']}")
    print(f"Draws:  {results['draws']}")
    print(f"Losses: {results['losses']}")

    print(f"States stored: {len(agent.value_table)}")


# ============================================================
# 9. MAIN
# ============================================================

if __name__ == "__main__":

    random.seed(42)

    agent = RLAgent(
        player=1,
        epsilon=0.1,
        alpha=0.1
    )

    results = diagnostic_training(
        agent,
        episodes=10000,
        report_every=1000
    )

    analyse_target_actions()

    print_learning_history(
        results,
        agent
    )

    print("\n========== MINIMAX CACHE STATISTICS ==========")
    print(minimax.cache_info())
