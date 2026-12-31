import generate
from agent import config


def test_agent_uses_same_model_as_classic_rag():
    assert config.MODEL == generate.MODEL
