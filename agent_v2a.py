
from agent import RLAgent
from environment import check_winner


class RLAgentV2A(RLAgent):
    """
    V2-A: Tabular RL agent with a different terminal payoff.

    Player 1 = X
    Player -1 = O

    Values estimate expected outcome:
        X win = 1.0
        Draw  = 0.5
        X loss = 0.0

    All non-terminal states initialise to 0.5.

    Action selection and TD updates are inherited unchanged
    from V1.
    """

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
            value = 0.5

        else:
            value = 0.5

        self.value_table[state] = value

        return value
