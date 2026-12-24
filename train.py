
from environment import create_board, make_move, is_terminal, check_winner
from opponent import make_opponent_move
from agent import RLAgent


def play_episode(agent):
    """
    Plays one complete game.

    RL agent plays X (1).
    Random opponent plays O (-1).

    Returns:
        1  = RL agent wins
       -1  = Opponent wins
        0  = Draw
    """

    board = create_board()

    previous_x_state = None
    previous_move_was_greedy = False

    while True:

        # ----------------------------------------------
        # X: RL agent selects and executes a move
        # ----------------------------------------------

        action, was_greedy = agent.select_action_with_info(board)

        x_board = make_move(board, action, agent.player)

        # Back up the previous greedy X-state toward
        # the new X-state.
        if previous_x_state is not None and previous_move_was_greedy:
            agent.update_value(previous_x_state, x_board)

        # Check whether X has ended the game.
        if is_terminal(x_board):
            return check_winner(x_board) or 0

        # ----------------------------------------------
        # O: Random opponent selects and executes a move
        # ----------------------------------------------

        o_board = make_opponent_move(x_board)

        # If O ends the game, back up the current X-state
        # toward the terminal outcome.
        if is_terminal(o_board):

            if was_greedy:
                agent.update_value(x_board, o_board)

            return check_winner(o_board) or 0

        # Prepare for the next X turn.
        previous_x_state = x_board
        previous_move_was_greedy = was_greedy

        board = o_board


def train(agent, episodes=10000, report_every=1000):
    """
    Trains the RL agent over repeated games.

    Prints cumulative and recent performance.
    Returns training statistics.
    """

    if episodes <= 0:
        raise ValueError("Episodes must be positive.")

    if report_every <= 0:
        raise ValueError("report_every must be positive.")

    results = {
        "wins": [],
        "draws": [],
        "losses": []
    }

    for episode in range(1, episodes + 1):

        outcome = play_episode(agent)

        if outcome == 1:
            results["wins"].append(1)
            results["draws"].append(0)
            results["losses"].append(0)

        elif outcome == -1:
            results["wins"].append(0)
            results["draws"].append(0)
            results["losses"].append(1)

        else:
            results["wins"].append(0)
            results["draws"].append(1)
            results["losses"].append(0)

        if episode % report_every == 0:

            start = max(0, episode - report_every)

            recent_wins = sum(results["wins"][start:episode])
            recent_draws = sum(results["draws"][start:episode])
            recent_losses = sum(results["losses"][start:episode])

            win_rate = recent_wins / report_every * 100
            draw_rate = recent_draws / report_every * 100
            loss_rate = recent_losses / report_every * 100

            print(f"\nEpisode {episode}/{episodes}")
            print(f"Recent win rate:  {win_rate:.2f}%")
            print(f"Recent draw rate: {draw_rate:.2f}%")
            print(f"Recent loss rate: {loss_rate:.2f}%")
            print(f"States learned:   {len(agent.value_table)}")

    return results


if __name__ == "__main__":

    agent = RLAgent(
        player=1,
        epsilon=0.1,
        alpha=0.1
    )

    results = train(
        agent,
        episodes=10000,
        report_every=1000
    )

    total = len(results["wins"])

    print("\n========== FINAL RESULTS ==========")
    print(f"Games played: {total}")
    print(f"Wins:         {sum(results['wins'])}")
    print(f"Draws:        {sum(results['draws'])}")
    print(f"Losses:       {sum(results['losses'])}")
    print(f"States learned: {len(agent.value_table)}")
