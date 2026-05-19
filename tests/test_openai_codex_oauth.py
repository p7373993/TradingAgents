import json
from unittest.mock import patch

from tradingagents.llm_clients.factory import create_llm_client
from tradingagents.llm_clients.openai_codex_oauth import (
    CodexOAuthToken,
    get_valid_access_token,
    load_token,
    login_with_device_code,
    save_token,
)


class FakeResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


def test_token_store_round_trips(tmp_path):
    token_path = tmp_path / "codex.json"
    token = CodexOAuthToken(
        access_token="access-token",
        refresh_token="refresh-token",
        expires_at=1234567890,
        account_id="account-123",
        email="user@example.com",
        plan_type="plus",
    )

    save_token(token, token_path)

    assert load_token(token_path) == token


def test_get_valid_access_token_refreshes_expired_token(tmp_path):
    token_path = tmp_path / "codex.json"
    save_token(
        CodexOAuthToken(
            access_token="old-access",
            refresh_token="refresh-token",
            expires_at=1,
        ),
        token_path,
    )

    def fake_post(url, **kwargs):
        assert url == "https://auth.openai.com/oauth/token"
        assert kwargs["data"]["grant_type"] == "refresh_token"
        assert kwargs["data"]["refresh_token"] == "refresh-token"
        return FakeResponse(
            200,
            {
                "access_token": "new-access",
                "refresh_token": "new-refresh",
                "expires_in": 3600,
            },
        )

    access_token = get_valid_access_token(
        token_path=token_path,
        post=fake_post,
        now=lambda: 1000.0,
    )

    assert access_token == "new-access"
    assert load_token(token_path).refresh_token == "new-refresh"


def test_login_with_device_code_saves_exchanged_tokens(tmp_path):
    token_path = tmp_path / "codex.json"
    calls = []
    prompts = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        if url.endswith("/api/accounts/deviceauth/usercode"):
            return FakeResponse(
                200,
                {
                    "device_auth_id": "device-auth",
                    "user_code": "ABCD-EFGH",
                    "interval": 1,
                },
            )
        if url.endswith("/api/accounts/deviceauth/token"):
            return FakeResponse(
                200,
                {
                    "authorization_code": "authorization-code",
                    "code_verifier": "code-verifier",
                },
            )
        if url.endswith("/oauth/token"):
            return FakeResponse(
                200,
                {
                    "access_token": "access-token",
                    "refresh_token": "refresh-token",
                    "expires_in": 3600,
                },
            )
        raise AssertionError(f"unexpected url: {url}")

    token = login_with_device_code(
        token_path=token_path,
        post=fake_post,
        notify=lambda message: prompts.append(message),
        sleep=lambda seconds: None,
        now=lambda: 1000.0,
    )

    assert token.access_token == "access-token"
    assert load_token(token_path).refresh_token == "refresh-token"
    assert any("ABCD-EFGH" in message for message in prompts)
    assert [url for url, _ in calls] == [
        "https://auth.openai.com/api/accounts/deviceauth/usercode",
        "https://auth.openai.com/api/accounts/deviceauth/token",
        "https://auth.openai.com/oauth/token",
    ]


def test_openai_codex_provider_uses_oauth_token_and_codex_base_url():
    with patch(
        "tradingagents.llm_clients.openai_client.get_openai_codex_access_token",
        return_value="oauth-access-token",
    ):
        llm = create_llm_client("openai-codex", "gpt-5.4").get_llm()

    assert str(llm.openai_api_base).rstrip("/") == "https://chatgpt.com/backend-api/codex"
    assert llm.openai_api_key.get_secret_value() == "oauth-access-token"
    assert llm.use_responses_api is True
    assert llm.streaming is True


def test_openai_codex_payload_moves_system_to_instructions_and_strips_unsupported_params():
    from langchain_core.messages import HumanMessage, SystemMessage
    from tradingagents.llm_clients.openai_client import OpenAICodexChatOpenAI

    llm = OpenAICodexChatOpenAI(
        model="gpt-5.4",
        api_key="oauth-access-token",
        base_url="https://chatgpt.com/backend-api/codex",
        use_responses_api=True,
        max_tokens=1024,
        temperature=0.2,
    )

    payload = llm._get_request_payload(
        [SystemMessage(content="You are strict."), HumanMessage(content="Analyze AAPL")]
    )

    assert payload["instructions"] == "You are strict."
    assert all(item.get("role") != "system" for item in payload["input"])
    assert payload["store"] is False
    assert "max_output_tokens" not in payload
    assert "temperature" not in payload


def test_openai_codex_payload_adds_default_instructions_for_plain_prompt():
    from tradingagents.llm_clients.openai_client import OpenAICodexChatOpenAI

    llm = OpenAICodexChatOpenAI(
        model="gpt-5.4",
        api_key="oauth-access-token",
        base_url="https://chatgpt.com/backend-api/codex",
        use_responses_api=True,
        streaming=True,
    )

    payload = llm._get_request_payload("Analyze AAPL")

    assert payload["instructions"] == "You are a helpful assistant."
    assert isinstance(payload["input"], list)
    assert payload["store"] is False
    assert payload["stream"] is True
