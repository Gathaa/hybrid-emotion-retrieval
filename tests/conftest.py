import pytest

from emotion_retrieval.data import Split


@pytest.fixture
def corpus() -> Split:
    texts = [
        "thank you so much for the help",
        "thanks a lot this helped me",
        "thank you kind stranger",
        "this makes me so angry",
        "i am angry about the delay",
        "so angry right now",
        "the bus leaves at nine",
        "the shop is on the corner",
    ]
    return Split(texts, ["gratitude"] * 3 + ["anger"] * 3 + ["neutral"] * 2)
