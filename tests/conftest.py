import sys
from unittest.mock import MagicMock

# Mock numpy
class MockNumPy:
    bool_ = bool
    float64 = float
    int64 = int
    def __getattr__(self, name):
        return MagicMock()

sys.modules["numpy"] = MockNumPy()

# Mock pygame
mock_pygame = MagicMock()
sys.modules["pygame"] = mock_pygame
sys.modules["pygame.Surface"] = MagicMock()
sys.modules["pygame.Color"] = MagicMock()
