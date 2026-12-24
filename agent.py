
import random

from environment import check_winner, get_legal_actions


class RLAgent:
    """
    Tabular RL agent.

    Player 1 = X
    Player -1 = O

    Values estimate the probability of this agent winning.
    """

    def __init__(self, player=1, epsilon=0.1, alpha=0.1):

        if player not in (1, -1):
            raise ValueError("Player must be 1 or -1.")

        if not 0 <= epsilon <= 1:
            raise ValueError("Epsilon must be between 0 and 1.")

        if not 0 < alpha <= 1:
            raise ValueError("Alpha must be greater than 0 and at most 1.")

        self.player = player
        self.epsilon = epsilon
        self.alpha = alpha
        self.value_table = {}

    # --------------------------------------------------
    # STATE REPRESENTATION
    # --------------------------------------------------

    def get_state(self, board):
        return tuple(board)

    # --------------------------------------------------
    # VALUE FUNCTION
    # --------------------------------------------------

    def get_state_value(self, board):

        state = self.get_state(board)

        if state in self.value_table:
            return self.value_table[state]

        winner = check_winner(board)

        if winner == self.player:
            value = 1.0

        elif winner is not None:
            value = 0.0

        elif 0 not in board:
            value = 0.0

        else:
            value = 0.5

        self.value_table[state] = value

        return value

    # --------------------------------------------------
    # ACTION SELECTION
    # --------------------------------------------------

    def select_action_with_info(self, board):
        """
        Returns:
            action: selected legal action
            was_greedy: whether the selected action was greedy

        Ties between equally valued greedy actions are
        resolved randomly.
        """

        legal_actions = get_legal_actions(board)

        if not legal_actions:
            raise ValueError("No legal actions available.")

        action_values = {}

        for action in legal_actions:
            next_board = board.copy()
            next_board[action] = self.player

            action_values[action] = self.get_state_value(next_board)

        max_value = max(action_values.values())

        greedy_actions = [
            action
            for action, value in action_values.items()
            if value == max_value
        ]

        non_greedy_actions = [
            action
            for action in legal_actions
            if action not in greedy_actions
        ]

        # Explore
        if non_greedy_actions and random.random() < self.epsilon:
            return random.choice(non_greedy_actions), False

        # Exploit
        return random.choice(greedy_actions), True

    def select_action(self, board):
        """Returns only the selected action."""
        action, _ = self.select_action_with_info(board)
        return action

    # --------------------------------------------------
    # TEMPORAL-DIFFERENCE LEARNING
    # --------------------------------------------------

    def update_value(self, current_board, next_board):
        """
        Update current state toward the value of next state.

        V(s) <- V(s) + alpha * [V(s') - V(s)]
        """

        current_value = self.get_state_value(current_board)
        next_value = self.get_state_value(next_board)

        updated_value = current_value + self.alpha * (
            next_value - current_value
        )

        state = self.get_state(current_board)
        self.value_table[state] = updated_value

        return updated_value
