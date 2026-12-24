
import unittest

from agent import RLAgent
from environment import create_board


class TestRLAgent(unittest.TestCase):

    def setUp(self):
        """Create a fresh agent before every test."""
        self.agent = RLAgent(player=1)

    # 1. Agent initialisation

    def test_agent_initialisation(self):
        self.assertEqual(self.agent.player, 1)
        self.assertEqual(self.agent.value_table, {})

    def test_invalid_player(self):
        with self.assertRaises(ValueError):
            RLAgent(player=5)

    # 2. State representation

    def test_state_conversion(self):
        board = create_board()

        state = self.agent.get_state(board)

        self.assertIsInstance(state, tuple)
        self.assertEqual(state, tuple(board))

    # 3. Initial state values

    def test_empty_board_initial_value(self):
        board = create_board()

        self.assertEqual(
            self.agent.get_state_value(board),
            0.5
        )

    def test_non_terminal_state_initial_value(self):
        board = [1, 0, -1,
                 0, 1, 0,
                 0, 0, -1]

        self.assertEqual(
            self.agent.get_state_value(board),
            0.5
        )

    # 4. Terminal state values

    def test_x_winning_state(self):
        board = [1, 1, 1,
                 0, -1, 0,
                 0, 0, -1]

        self.assertEqual(
            self.agent.get_state_value(board),
            1.0
        )

    def test_o_winning_state(self):
        board = [-1, -1, -1,
                  1,  1,  0,
                  0,  0,  0]

        self.assertEqual(
            self.agent.get_state_value(board),
            0.0
        )

    def test_draw_state(self):
        board = [1, -1, 1,
                 1, -1, -1,
                 -1, 1, -1]

        self.assertEqual(
            self.agent.get_state_value(board),
            0.0
        )

    # 5. Value table behaviour

    def test_state_is_cached(self):
        board = create_board()

        self.agent.get_state_value(board)

        state = tuple(board)

        self.assertIn(state, self.agent.value_table)

    def test_same_state_reuses_value(self):
        board = create_board()

        first_value = self.agent.get_state_value(board)
        second_value = self.agent.get_state_value(board.copy())

        self.assertEqual(first_value, second_value)
        self.assertEqual(len(self.agent.value_table), 1)

    def test_existing_value_is_preserved(self):
        board = create_board()
        state = tuple(board)

        self.agent.value_table[state] = 0.85

        self.assertEqual(
            self.agent.get_state_value(board),
            0.85
        )

    # 6. Action selection

    def test_select_action_returns_legal_action(self):
        board = create_board()

        action = self.agent.select_action(board)

        self.assertIn(action, range(9))

    def test_select_action_does_not_modify_board(self):
        board = create_board()
        original_board = board.copy()

        self.agent.select_action(board)

        self.assertEqual(board, original_board)

    def test_greedy_action_selection(self):
        agent = RLAgent(player=1, epsilon=0)

        board = create_board()

        # Assign a higher value to the state resulting from action 4
        best_state = board.copy()
        best_state[4] = 1

        agent.value_table[tuple(best_state)] = 0.9

        action = agent.select_action(board)

        self.assertEqual(action, 4)

    def test_exploration_selects_non_greedy_action(self):
        agent = RLAgent(player=1, epsilon=1)

        board = create_board()

        # Make action 4 the only greedy action
        best_state = board.copy()
        best_state[4] = 1

        agent.value_table[tuple(best_state)] = 0.9

        action = agent.select_action(board)

        self.assertNotEqual(action, 4)

    def test_select_action_on_full_board(self):
        board = [1, -1, 1,
                 1, -1, -1,
                 -1, 1, -1]

        with self.assertRaises(ValueError):
            self.agent.select_action(board)

    # 7. TD learning

    def test_td_update(self):
        current_board = create_board()

        next_board = current_board.copy()
        next_board[0] = 1

        self.agent.value_table[tuple(current_board)] = 0.4
        self.agent.value_table[tuple(next_board)] = 0.9

        updated_value = self.agent.update_value(
            current_board,
            next_board
        )

        self.assertAlmostEqual(updated_value, 0.45)

    def test_td_update_moves_value_downward(self):
        current_board = create_board()

        next_board = current_board.copy()
        next_board[0] = -1

        self.agent.value_table[tuple(current_board)] = 0.8
        self.agent.value_table[tuple(next_board)] = 0.2

        updated_value = self.agent.update_value(
            current_board,
            next_board
        )

        self.assertAlmostEqual(updated_value, 0.74)


if __name__ == "__main__":
    unittest.main()
