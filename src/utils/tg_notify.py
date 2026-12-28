"""Lightweight Telegram Bot API notifier (stdlib-only) for concise status updates."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.request


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "scratch" / "tg_bot_config.json"
MAX_MESSAGE_CHARS = 4096


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """Load saved Telegram bot settings if present."""
    if not config_path.is_file():
        return {}
    return json.loads(config_path.read_text(encoding="utf-8"))


def save_config(data: Dict[str, Any], config_path: Path = DEFAULT_CONFIG_PATH) -> None:
    """Persist Telegram bot settings safely."""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def flush_pending_updates(token: str, config_path: Path = DEFAULT_CONFIG_PATH) -> Optional[int]:
    """Record the latest update_id already seen so a new listener only waits for fresh messages."""
    res = tg_api_call(token, "getUpdates", {"timeout": 0})
    updates = res.get("result") or []
    cfg = load_config(config_path)
    last_id = cfg.get("last_update_id")
    for upd in updates:
        uid = int(upd["update_id"])
        if last_id is None or uid > int(last_id):
            last_id = uid
    if last_id is not None:
        cfg["last_update_id"] = int(last_id)
        save_config(cfg, config_path)
    return int(last_id) if last_id is not None else None


def wait_for_next_user_message(
    token: str,
    allowed_chat_id: int,
    config_path: Path = DEFAULT_CONFIG_PATH,
    max_wait_seconds: Optional[int] = 0,
    poll_timeout_seconds: int = 25,
) -> Optional[Dict[str, Any]]:
    """Block on Telegram Bot API HTTP long-polling until the authorized user sends a message."""
    cfg = load_config(config_path)
    if "last_update_id" not in cfg:
        flush_pending_updates(token, config_path=config_path)
        cfg = load_config(config_path)

    deadline = (
        None
        if (max_wait_seconds is None or int(max_wait_seconds) <= 0)
        else time.monotonic() + int(max_wait_seconds)
    )
    while True:
        last_id = cfg.get("last_update_id")
        poll_secs = (
            max(1, int(poll_timeout_seconds))
            if deadline is None
            else max(1, min(int(poll_timeout_seconds), int(max(1, deadline - time.monotonic()))))
        )
        payload: Dict[str, Any] = {
            "timeout": poll_secs,
            "allowed_updates": ["message"],
        }
        if last_id is not None:
            payload["offset"] = int(last_id) + 1

        try:
            res = tg_api_call(token, "getUpdates", payload, timeout=float(poll_secs) + 10.0)
        except Exception:
            if deadline is not None and time.monotonic() >= deadline:
                return None
            time.sleep(3.0)
            continue

        updates = res.get("result") or []
        for upd in updates:
            uid = int(upd["update_id"])
            cfg["last_update_id"] = uid
            save_config(cfg, config_path)

            msg = upd.get("message") or {}
            chat = msg.get("chat") or {}
            if chat.get("id") != int(allowed_chat_id):
                continue

            text = (msg.get("text") or msg.get("caption") or "").strip()
            if not text:
                if "photo" in msg:
                    text = "[photo without caption]"
                elif "document" in msg:
                    doc_name = (msg.get("document") or {}).get("file_name") or "file"
                    text = f"[document: {doc_name}]"
                else:
                    text = "[non-text telegram message]"
            return {
                "update_id": uid,
                "chat_id": int(allowed_chat_id),
                "message_id": msg.get("message_id"),
                "date": msg.get("date"),
                "text": text,
                "from_username": (msg.get("from") or {}).get("username"),
            }

        if deadline is not None and time.monotonic() >= deadline:
            return None


def split_message(text: str, limit: int = MAX_MESSAGE_CHARS) -> List[str]:
    """Split text into chunks of at most `limit` characters, preferring newline boundaries."""
    if limit <= 0:
        raise ValueError(f"limit must be positive, got {limit}")
    clean = str(text)
    if len(clean) <= limit:
        return [clean]
    chunks: List[str] = []
    rest = clean
    while len(rest) > limit:
        cut = rest.rfind("\n", 0, limit + 1)
        if cut <= 0:
            cut = limit
        chunks.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip("\n")
    if rest:
        chunks.append(rest)
    return chunks


def tg_api_call(
    token: str,
    method: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 15.0,
) -> Dict[str, Any]:
    """Invoke a Telegram Bot API method and return the decoded `result` payload."""
    tok = (token or "").strip()
    if not tok:
        raise ValueError("Telegram bot token is empty")
    url = f"https://api.telegram.org/bot{tok}/{method}"
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_text = exc.read().decode("utf-8", errors="replace")
        try:
            err_json = json.loads(err_text)
            desc = err_json.get("description", err_text)
        except Exception:
            desc = err_text or exc.reason
        raise RuntimeError(f"Telegram API {method} HTTP {exc.code}: {desc}") from exc
    if not body.get("ok"):
        raise RuntimeError(f"Telegram API {method} failed: {body}")
    return body


def resolve_credentials(
    token: Optional[str] = None,
    chat_id: Optional[int] = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> tuple[str, Optional[int]]:
    """Resolve (token, chat_id) from CLI args, environment variables, or saved config."""
    cfg = load_config(config_path)
    eff_token = (token or os.environ.get("TELEGRAM_BOT_TOKEN") or cfg.get("token") or "").strip()
    raw_chat = chat_id if chat_id is not None else (os.environ.get("TELEGRAM_CHAT_ID") or cfg.get("chat_id"))
    eff_chat = int(raw_chat) if raw_chat not in (None, "") else None
    return eff_token, eff_chat


def detect_chat_id(
    token: str,
    config_path: Path = DEFAULT_CONFIG_PATH,
    wait_seconds: int = 0,
) -> Optional[int]:
    """Fetch recent bot updates (optionally polling until wait_seconds) to capture user chat_id."""
    deadline = time.monotonic() + max(0, int(wait_seconds))
    while True:
        res = tg_api_call(token, "getUpdates", {"timeout": 0})
        updates = res.get("result") or []
        for upd in reversed(updates):
            msg = upd.get("message") or upd.get("edited_message") or upd.get("my_chat_member") or {}
            chat = msg.get("chat") or {}
            cid = chat.get("id")
            if cid is not None:
                cfg = load_config(config_path)
                cfg["token"] = token.strip()
                cfg["chat_id"] = int(cid)
                save_config(cfg, config_path)
                return int(cid)
        if time.monotonic() >= deadline:
            return None
        time.sleep(min(3.0, max(0.5, deadline - time.monotonic())))


def send_telegram_message(
    text: str,
    token: Optional[str] = None,
    chat_id: Optional[int] = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> List[Dict[str, Any]]:
    """Send text (split if >4096 chars) to configured Telegram chat."""
    eff_token, eff_chat = resolve_credentials(token=token, chat_id=chat_id, config_path=config_path)
    if not eff_token:
        raise RuntimeError("Missing Telegram bot token (pass --token, set TELEGRAM_BOT_TOKEN, or run --init).")
    if eff_chat is None:
        eff_chat = detect_chat_id(eff_token, config_path=config_path)
    if eff_chat is None:
        raise RuntimeError(
            "Telegram chat_id unknown: send /start (or any message) to your bot first, then run again."
        )
    responses: List[Dict[str, Any]] = []
    for chunk in split_message(text):
        resp = tg_api_call(eff_token, "sendMessage", {"chat_id": eff_chat, "text": chunk})
        responses.append(resp)
    return responses


def main() -> None:
    parser = argparse.ArgumentParser(description="Send concise OCR training/work updates via Telegram bot.")
    parser.add_argument("message", nargs="*", help="Message text to send")
    parser.add_argument("--token", type=str, default=None, help="Telegram bot token from @BotFather")
    parser.add_argument("--chat-id", type=int, default=None, help="Target Telegram chat_id")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--init", action="store_true", help="Verify token via getMe, save config, and check updates")
    parser.add_argument("--wait-chat", type=int, default=0, help="Poll getUpdates up to N seconds for /start")
    parser.add_argument("--listen", action="store_true", help="Long-poll until one authorized user message arrives")
    parser.add_argument("--listen-timeout", type=int, default=0, help="Max seconds to wait in --listen mode (0 = unlimited)")
    args = parser.parse_args()

    eff_token, eff_chat = resolve_credentials(token=args.token, chat_id=args.chat_id, config_path=args.config)
    if not eff_token:
        raise SystemExit("No bot token supplied. Pass --token <TOKEN> or set TELEGRAM_BOT_TOKEN.")

    if args.init or args.wait_chat > 0:
        me = tg_api_call(eff_token, "getMe").get("result", {})
        cfg = load_config(args.config)
        cfg["token"] = eff_token
        cfg["bot_username"] = me.get("username")
        if eff_chat is not None:
            cfg["chat_id"] = eff_chat
        save_config(cfg, args.config)
        print(f"Bot verified: @{me.get('username')} (id={me.get('id')})")
        if eff_chat is None:
            eff_chat = detect_chat_id(eff_token, config_path=args.config, wait_seconds=args.wait_chat)
        print(f"Saved config -> {args.config} (chat_id={eff_chat})")

    if args.message:
        msg_text = " ".join(args.message).strip()
        if msg_text:
            res = send_telegram_message(msg_text, token=eff_token, chat_id=eff_chat, config_path=args.config)
            print(f"Sent {len(res)} Telegram message chunk(s).")

    if args.listen:
        if eff_chat is None:
            raise SystemExit("Missing chat_id for --listen mode.")
        incoming = wait_for_next_user_message(
            eff_token,
            allowed_chat_id=eff_chat,
            config_path=args.config,
            max_wait_seconds=args.listen_timeout,
        )
        if incoming is None:
            print("TELEGRAM_IDLE_TIMEOUT")
        else:
            print(f"TELEGRAM_USER_MESSAGE: {json.dumps(incoming, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
