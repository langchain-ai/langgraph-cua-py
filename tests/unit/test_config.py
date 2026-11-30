from langgraph_cua.types import get_configuration_with_defaults


def test_configuration_defaults() -> None:
    config = {"configurable": {}}
    cfg = get_configuration_with_defaults(config)
    assert cfg["max_retries"] == 3
    assert cfg["base_url"] is None
    assert cfg["environment"] == "web"


def test_configuration_custom_retries_and_base_url() -> None:
    config = {
        "configurable": {
            "max_retries": 5,
            "base_url": "https://custom.openai.proxy/v1",
        }
    }
    cfg = get_configuration_with_defaults(config)
    assert cfg["max_retries"] == 5
    assert cfg["base_url"] == "https://custom.openai.proxy/v1"
