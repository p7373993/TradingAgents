"""OpenAI Codex OAuth token handling.

This module implements the ChatGPT/Codex device-code flow used by tools such
as OpenClaw for subscription-backed Codex access. It intentionally keeps the
surface small: login writes a local token file, and runtime calls refresh that
file when needed before returning a bearer token.
"""

from __future__ import annotations

import base64
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import requests

OPENAI_AUTH_BASE_URL = "https://auth.openai.com"
OPENAI_CODEX_CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
OPENAI_CODEX_DEVICE_CALLBACK_URL = f"{OPENAI_AUTH_BASE_URL}/deviceauth/callback"
OPENAI_CODEX_VERIFICATION_URL = f"{OPENAI_AUTH_BASE_URL}/codex/device"
OPENAI_CODEX_RESPONSES_BASE_URL = "https://chatgpt.com/backend-api/codex"
TOKEN_PATH_ENV = "TRADINGAGENTS_CODEX_AUTH_FILE"
EXPIRY_SKEW_SECONDS = 60
DEVICE_CODE_TIMEOUT_SECONDS = 15 * 60

PostFn = Callable[..., Any]
NotifyFn = Callable[[str], None]
SleepFn = Callable[[float], None]
NowFn = Callable[[], float]


@dataclass(frozen=True)
class CodexOAuthToken:
    access_token: str
    refresh_token: str
    expires_at: int
    account_id: Optional[str] = None
    email: Optional[str] = None
    plan_type: Optional[str] = None


class CodexOAuthError(RuntimeError):
    """Raised when Codex OAuth credentials are absent or unusable."""


def resolve_token_path() -> Path:
    configured = os.environ.get(TOKEN_PATH_ENV, "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".tradingagents" / "openai_codex_oauth.json"


def load_token(path: Optional[Path] = None) -> Optional[CodexOAuthToken]:
    token_path = path or resolve_token_path()
    if not token_path.exists():
        return None

    data = json.loads(token_path.read_text(encoding="utf-8"))
    access_token = _non_empty_string(data.get("access_token"))
    refresh_token = _non_empty_string(data.get("refresh_token"))
    expires_at = data.get("expires_at")
    if not access_token or not refresh_token or not isinstance(expires_at, int):
        raise CodexOAuthError(f"Invalid Codex OAuth token file: {token_path}")

    return CodexOAuthToken(
        access_token=access_token,
        refresh_token=refresh_token,
        expires_at=expires_at,
        account_id=_non_empty_string(data.get("account_id")),
        email=_non_empty_string(data.get("email")),
        plan_type=_non_empty_string(data.get("plan_type")),
    )


def save_token(token: CodexOAuthToken, path: Optional[Path] = None) -> None:
    token_path = path or resolve_token_path()
    token_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "access_token": token.access_token,
        "refresh_token": token.refresh_token,
        "expires_at": token.expires_at,
        "account_id": token.account_id,
        "email": token.email,
        "plan_type": token.plan_type,
    }
    token_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def get_openai_codex_access_token(
    token_path: Optional[Path] = None,
    post: PostFn = requests.post,
    now: NowFn = time.time,
) -> str:
    return get_valid_access_token(token_path=token_path, post=post, now=now)


def get_valid_access_token(
    token_path: Optional[Path] = None,
    post: PostFn = requests.post,
    now: NowFn = time.time,
) -> str:
    path = token_path or resolve_token_path()
    token = load_token(path)
    if token is None:
        raise CodexOAuthError(
            "OpenAI Codex OAuth token not found. Run "
            "`tradingagents auth openai-codex-login` first."
        )

    if token.expires_at > int(now()) + EXPIRY_SKEW_SECONDS:
        return token.access_token

    refreshed = refresh_token(token, post=post, now=now)
    save_token(refreshed, path)
    return refreshed.access_token


def refresh_token(
    token: CodexOAuthToken,
    post: PostFn = requests.post,
    now: NowFn = time.time,
) -> CodexOAuthToken:
    response = post(
        f"{OPENAI_AUTH_BASE_URL}/oauth/token",
        data={
            "grant_type": "refresh_token",
            "client_id": OPENAI_CODEX_CLIENT_ID,
            "refresh_token": token.refresh_token,
        },
        headers=_headers("application/x-www-form-urlencoded"),
        timeout=30,
    )
    payload = _response_json(response, "OpenAI Codex token refresh failed")
    access_token = _non_empty_string(payload.get("access_token"))
    if not access_token:
        raise CodexOAuthError("OpenAI Codex token refresh returned no access token.")

    refresh = _non_empty_string(payload.get("refresh_token")) or token.refresh_token
    expires_at = _expires_at(payload.get("expires_in"), now)
    identity = _decode_identity(access_token)
    return CodexOAuthToken(
        access_token=access_token,
        refresh_token=refresh,
        expires_at=expires_at,
        account_id=identity.get("account_id") or token.account_id,
        email=identity.get("email") or token.email,
        plan_type=identity.get("plan_type") or token.plan_type,
    )


def login_with_device_code(
    token_path: Optional[Path] = None,
    post: PostFn = requests.post,
    notify: NotifyFn = print,
    sleep: SleepFn = time.sleep,
    now: NowFn = time.time,
) -> CodexOAuthToken:
    device = _request_device_code(post)
    notify(
        "\n".join(
            [
                "Open this URL in your browser and enter the code:",
                f"URL: {OPENAI_CODEX_VERIFICATION_URL}",
                f"Code: {device['user_code']}",
                "Never share this code.",
            ]
        )
    )

    authorization = _poll_device_code(
        post=post,
        device_auth_id=device["device_auth_id"],
        user_code=device["user_code"],
        interval_seconds=device["interval_seconds"],
        sleep=sleep,
        now=now,
    )
    token = _exchange_device_code(
        post=post,
        authorization_code=authorization["authorization_code"],
        code_verifier=authorization["code_verifier"],
        now=now,
    )
    save_token(token, token_path)
    return token


def _request_device_code(post: PostFn) -> dict[str, Any]:
    response = post(
        f"{OPENAI_AUTH_BASE_URL}/api/accounts/deviceauth/usercode",
        json={"client_id": OPENAI_CODEX_CLIENT_ID},
        headers=_headers("application/json"),
        timeout=30,
    )
    payload = _response_json(response, "OpenAI Codex device code request failed")
    device_auth_id = _non_empty_string(payload.get("device_auth_id"))
    user_code = _non_empty_string(payload.get("user_code")) or _non_empty_string(
        payload.get("usercode")
    )
    if not device_auth_id or not user_code:
        raise CodexOAuthError("OpenAI Codex device code response was incomplete.")
    return {
        "device_auth_id": device_auth_id,
        "user_code": user_code,
        "interval_seconds": _positive_int(payload.get("interval"), default=5),
    }


def _poll_device_code(
    post: PostFn,
    device_auth_id: str,
    user_code: str,
    interval_seconds: int,
    sleep: SleepFn,
    now: NowFn,
) -> dict[str, str]:
    deadline = now() + DEVICE_CODE_TIMEOUT_SECONDS
    while now() < deadline:
        response = post(
            f"{OPENAI_AUTH_BASE_URL}/api/accounts/deviceauth/token",
            json={"device_auth_id": device_auth_id, "user_code": user_code},
            headers=_headers("application/json"),
            timeout=30,
        )
        status_code = getattr(response, "status_code", 0)
        if status_code in (403, 404):
            sleep(max(1, interval_seconds))
            continue

        payload = _response_json(response, "OpenAI Codex device authorization failed")
        authorization_code = _non_empty_string(payload.get("authorization_code"))
        code_verifier = _non_empty_string(payload.get("code_verifier"))
        if not authorization_code or not code_verifier:
            raise CodexOAuthError("OpenAI Codex device authorization response was incomplete.")
        return {
            "authorization_code": authorization_code,
            "code_verifier": code_verifier,
        }

    raise CodexOAuthError("OpenAI Codex device authorization timed out.")


def _exchange_device_code(
    post: PostFn,
    authorization_code: str,
    code_verifier: str,
    now: NowFn,
) -> CodexOAuthToken:
    response = post(
        f"{OPENAI_AUTH_BASE_URL}/oauth/token",
        data={
            "grant_type": "authorization_code",
            "code": authorization_code,
            "redirect_uri": OPENAI_CODEX_DEVICE_CALLBACK_URL,
            "client_id": OPENAI_CODEX_CLIENT_ID,
            "code_verifier": code_verifier,
        },
        headers=_headers("application/x-www-form-urlencoded"),
        timeout=30,
    )
    payload = _response_json(response, "OpenAI Codex device token exchange failed")
    access_token = _non_empty_string(payload.get("access_token"))
    refresh = _non_empty_string(payload.get("refresh_token"))
    if not access_token or not refresh:
        raise CodexOAuthError("OpenAI Codex token exchange returned incomplete tokens.")

    identity = _decode_identity(access_token)
    return CodexOAuthToken(
        access_token=access_token,
        refresh_token=refresh,
        expires_at=_expires_at(payload.get("expires_in"), now, access_token),
        account_id=identity.get("account_id"),
        email=identity.get("email"),
        plan_type=identity.get("plan_type"),
    )


def _response_json(response: Any, prefix: str) -> dict[str, Any]:
    status_code = getattr(response, "status_code", 0)
    if status_code < 200 or status_code >= 300:
        body = getattr(response, "text", "")
        raise CodexOAuthError(f"{prefix}: HTTP {status_code} {body}".strip())
    payload = response.json()
    if not isinstance(payload, dict):
        raise CodexOAuthError(f"{prefix}: response was not a JSON object.")
    return payload


def _headers(content_type: str) -> dict[str, str]:
    return {
        "Content-Type": content_type,
        "User-Agent": "tradingagents",
        "originator": "tradingagents",
    }


def _expires_at(value: Any, now: NowFn, access_token: Optional[str] = None) -> int:
    seconds = _positive_int(value, default=0)
    if seconds > 0:
        return int(now()) + seconds
    jwt_expiry = _decode_jwt_expiry(access_token or "")
    return jwt_expiry or int(now())


def _decode_identity(access_token: str) -> dict[str, str]:
    payload = _decode_jwt_payload(access_token)
    if not payload:
        return {}
    auth = payload.get("https://api.openai.com/auth")
    profile = payload.get("https://api.openai.com/profile")
    if not isinstance(auth, dict):
        auth = {}
    if not isinstance(profile, dict):
        profile = {}
    result = {
        "account_id": _non_empty_string(auth.get("chatgpt_account_id")),
        "plan_type": _non_empty_string(auth.get("chatgpt_plan_type")),
        "email": _non_empty_string(profile.get("email")),
    }
    return {key: value for key, value in result.items() if value}


def _decode_jwt_expiry(access_token: str) -> Optional[int]:
    payload = _decode_jwt_payload(access_token)
    if not payload:
        return None
    exp = payload.get("exp")
    if isinstance(exp, int) and exp > 0:
        return exp
    if isinstance(exp, str) and exp.isdigit():
        return int(exp)
    return None


def _decode_jwt_payload(access_token: str) -> Optional[dict[str, Any]]:
    parts = access_token.split(".")
    if len(parts) != 3:
        return None
    try:
        decoded = base64.urlsafe_b64decode(_pad_base64(parts[1])).decode("utf-8")
        payload = json.loads(decoded)
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def _pad_base64(value: str) -> bytes:
    return (value + "=" * (-len(value) % 4)).encode("ascii")


def _non_empty_string(value: Any) -> Optional[str]:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _positive_int(value: Any, default: int) -> int:
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, float) and value > 0:
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        parsed = int(value.strip())
        return parsed if parsed > 0 else default
    return default
