import unittest

from opponent import select_action, make_opponent_move
from environment import create_board, get_legal_actions


class TestRandomOpponent(unittest.TestCase):

    def test_select_action_is_legal(self):
        board = create_board()

        action = select_action(board)

        self.assertIn(action, get_legal_actions(board))

    def test_opponent_places_o(self):
        board = create_board()

        new_board = make_opponent_move(board)

        self.assertEqual(new_board.count(-1), 1)

    def test_opponent_does_not_modify_original_board(self):
        board = create_board()

        new_board = make_opponent_move(board)

        self.assertEqual(board, [0] * 9)
        self.assertNotEqual(new_board, board)

    def test_opponent_uses_only_empty_cells(self):
        board = [1, 0, 0,
                 0, -1, 0,
                 0, 0, 1]

        new_board = make_opponent_move(board)

        self.assertEqual(new_board.count(-1), 2)

    def test_no_move_on_full_board(self):
        board = [1, -1, 1,
                 1, -1, -1,
                 -1, 1, -1]

        with self.assertRaises(ValueError):
            select_action(board)


if __name__ == "__main__":
    unittest.main()