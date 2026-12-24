import unittest

from environment import (
    check_winner,
    create_board,
    get_legal_actions,
    is_draw,
    is_terminal,
    make_move,
)


class TestTicTacToeEnvironment(unittest.TestCase):

    # 1. Board initialisation

    def test_create_board(self):
        board = create_board()

        self.assertEqual(board, [0] * 9)
        self.assertEqual(len(board), 9)

    # 2. Legal actions

    def test_get_legal_actions_empty_board(self):
        board = create_board()

        self.assertEqual(get_legal_actions(board), list(range(9)))

    def test_get_legal_actions_partially_filled(self):
        board = [1, 0, -1,
                 0, 1, 0,
                 0, 0, -1]

        self.assertEqual(
            get_legal_actions(board),
            [1, 3, 5, 6, 7]
        )

    # 3. State transitions

    def test_make_move(self):
        board = create_board()
        new_board = make_move(board, 4, 1)

        self.assertEqual(new_board[4], 1)

        # Original board must remain unchanged
        self.assertEqual(board, [0] * 9)

    def test_move_on_occupied_cell(self):
        board = [1, 0, 0,
                 0, 0, 0,
                 0, 0, 0]

        with self.assertRaises(ValueError):
            make_move(board, 0, -1)

    def test_invalid_action(self):
        board = create_board()

        for action in [-1, 9, 10]:
            with self.subTest(action=action):
                with self.assertRaises(ValueError):
                    make_move(board, action, 1)

    def test_invalid_player(self):
        board = create_board()

        with self.assertRaises(ValueError):
            make_move(board, 0, 5)

    # 4. Winning conditions

    def test_all_winning_patterns(self):

        winning_boards = [
            ([1, 1, 1, 0, 0, 0, 0, 0, 0], 1),
            ([0, 0, 0, -1, -1, -1, 0, 0, 0], -1),
            ([0, 0, 0, 0, 0, 0, 1, 1, 1], 1),

            ([1, 0, 0, 1, 0, 0, 1, 0, 0], 1),
            ([0, -1, 0, 0, -1, 0, 0, -1, 0], -1),
            ([0, 0, 1, 0, 0, 1, 0, 0, 1], 1),

            ([1, 0, 0, 0, 1, 0, 0, 0, 1], 1),
            ([0, 0, -1, 0, -1, 0, -1, 0, 0], -1)
        ]

        for board, expected_winner in winning_boards:
            with self.subTest(board=board):
                self.assertEqual(check_winner(board), expected_winner)

    def test_no_winner(self):
        board = [1, -1, 1,
                 1, -1, -1,
                 -1, 1, 0]

        self.assertIsNone(check_winner(board))

    # 5. Draw detection

    def test_draw(self):
        board = [1, -1, 1,
                 1, -1, -1,
                 -1, 1, -1]

        self.assertTrue(is_draw(board))
        self.assertTrue(is_terminal(board))

    def test_full_board_with_winner_is_not_draw(self):
        board = [1, 1, 1,
                 -1, -1, 1,
                 1, -1, -1]

        self.assertFalse(is_draw(board))
        self.assertTrue(is_terminal(board))

    # 6. Non-terminal state

    def test_empty_board_is_not_terminal(self):
        board = create_board()

        self.assertFalse(is_terminal(board))


if __name__ == "__main__":
    unittest.main()