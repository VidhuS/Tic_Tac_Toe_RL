import random

from environment import get_legal_actions, make_move


def select_action(board):
    """Selects a random legal action."""
    legal_actions = get_legal_actions(board)

    if not legal_actions:
        raise ValueError("No legal actions available.")

    return random.choice(legal_actions)


def make_opponent_move(board):
    """Selects and executes a random opponent move."""
    action = select_action(board)
    new_board = make_move(board, action, -1)

    return new_board