
from agent_v2a import RLAgentV2A


class RLAgentV2B(RLAgentV2A):
    """
    V2-B: Same learning algorithm and reward structure as V2-A.

    The experimental difference is the training distribution:
    V2-B is trained against multiple opponent types.

    Payoffs:
        X win = 1.0
        Draw  = 0.5
        X loss = 0.0
    """

    pass
