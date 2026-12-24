
def validate_board(board):
    """Validates the board structure and cell values."""
    if not isinstance(board, list) or len(board) != 9:
        raise ValueError("Board must be a list containing exactly 9 cells.")

    if any(cell not in (0, 1, -1) for cell in board):
        raise ValueError("Board cells must contain only 0, 1, or -1.")


def create_board():
    """Creates an empty 3x3 board represented as a flat list."""
    return [0] * 9


def get_legal_actions(board):
    """Returns indices of all empty cells."""
    validate_board(board)
    return [i for i, cell in enumerate(board) if cell == 0]


def make_move(board, action, player):
    """Returns a new board after placing the player's mark."""
    validate_board(board)

    if type(action) is not int or not 0 <= action < 9:
        raise ValueError("Action must be an integer between 0 and 8.")

    if player not in (1, -1):
        raise ValueError("Player must be 1 (X) or -1 (O).")

    if board[action] != 0:
        raise ValueError(f"Illegal move: cell {action} is occupied.")

    new_board = board.copy()
    new_board[action] = player
    return new_board


def check_winner(board):
    """Returns 1 for X, -1 for O, or None if there is no winner."""
    validate_board(board)

    win_patterns = [
        (0, 1, 2), (3, 4, 5), (6, 7, 8),
        (0, 3, 6), (1, 4, 7), (2, 5, 8),
        (0, 4, 8), (2, 4, 6)
    ]

    for a, b, c in win_patterns:
        if board[a] != 0 and board[a] == board[b] == board[c]:
            return board[a]

    return None


def is_draw(board):
    """Returns True if the board is full and has no winner."""
    validate_board(board)
    return check_winner(board) is None and 0 not in board


def is_terminal(board):
    """Returns True if the game has ended."""
    return check_winner(board) is not None or is_draw(board)
