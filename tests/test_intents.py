"""Tests for modules/whatsapp_cs/intents.py"""
from unittest.mock import MagicMock, patch

import pytest
import requests

from modules.whatsapp_cs.intents import INTENTS, classify_intent


def _mock_ollama_response(content: str) -> MagicMock:
    resp = MagicMock()
    resp.json.return_value = {"message": {"content": content}}
    resp.raise_for_status = MagicMock()
    return resp


def test_intents_list_defined():
    """INTENTS list contains expected intent categories."""
    expected = {
        "greeting", "product_inquiry", "stock_check", "order_status",
        "return_request", "complaint", "goodbye", "unknown",
    }
    assert set(INTENTS) == expected
    assert len(INTENTS) == 8


def test_intents_all_lowercase():
    """All intents should be lowercase."""
    for intent in INTENTS:
        assert intent == intent.lower(), f"{intent} is not lowercase"


@pytest.mark.parametrize(
    "message,llm_content,expected",
    [
        ("Good morning!", "greeting", "greeting"),
        ("How much is the X200?", "product_inquiry", "product_inquiry"),
        ("Some weird message", "something_weird", "unknown"),
        ("Hi!", "GREETING", "greeting"),
        ("Bye!", "  goodbye  ", "goodbye"),
        ("", "unknown", "unknown"),
    ],
)
def test_classify_intent_response_mapping(message: str, llm_content: str, expected: str):
    with patch(
        "modules.whatsapp_cs.intents.requests.post",
        return_value=_mock_ollama_response(llm_content),
    ):
        assert classify_intent(message) == expected


def test_classify_unknown_on_error():
    """On request error, classify returns 'unknown'."""
    with patch(
        "modules.whatsapp_cs.intents.requests.post",
        side_effect=requests.RequestException("Connection refused"),
    ):
        assert classify_intent("Hello") == "unknown"


def test_classify_ollama_url_passed_correctly():
    """The ollama_base_url and model should be passed in the request."""
    with patch(
        "modules.whatsapp_cs.intents.requests.post",
        return_value=_mock_ollama_response("unknown"),
    ) as mock_post:
        classify_intent("Test", ollama_base_url="http://custom:11434", model="test-model")
    call_args = mock_post.call_args
    assert call_args is not None
    assert "custom" in call_args[0][0]
    assert call_args[1]["json"]["model"] == "test-model"
