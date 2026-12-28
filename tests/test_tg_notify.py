"""Unit tests for lightweight Telegram notification helper."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.utils.tg_notify import (
    detect_chat_id,
    flush_pending_updates,
    load_config,
    resolve_credentials,
    save_config,
    send_telegram_message,
    split_message,
    wait_for_next_user_message,
)


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args) -> None:
        return None


class TestTgNotify(unittest.TestCase):
    def test_split_message_prefers_newlines_and_respects_limit(self) -> None:
        text = "line1\nline2\n" + ("x" * 20)
        parts = split_message(text, limit=12)
        self.assertTrue(all(len(p) <= 12 for p in parts))
        self.assertEqual(parts[0], "line1\nline2")
        self.assertEqual("".join(parts).replace("\n", ""), text.replace("\n", ""))

    def test_detect_chat_id_and_send_message_persist_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "tg.json"
            save_config({"token": "123:ABC"}, cfg_path)
            self.assertEqual(load_config(cfg_path)["token"], "123:ABC")

            calls = []

            def _fake_urlopen(req, timeout=15.0):
                calls.append((req.full_url, req.data))
                if req.full_url.endswith("/getUpdates"):
                    return _FakeResponse({"ok": True, "result": [{"message": {"chat": {"id": 999888}}}]})
                return _FakeResponse({"ok": True, "result": {"message_id": 1}})

            with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                cid = detect_chat_id("123:ABC", config_path=cfg_path)
                self.assertEqual(cid, 999888)
                self.assertEqual(resolve_credentials(config_path=cfg_path), ("123:ABC", 999888))
                resp = send_telegram_message("v4 det: эпоха 1 готова", config_path=cfg_path)
                self.assertEqual(len(resp), 1)
                self.assertTrue(any(url.endswith("/sendMessage") for url, _ in calls))

    def test_wait_for_next_user_message_filters_chat_and_advances_offset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "tg.json"
            save_config({"token": "123:ABC", "chat_id": 5508392568, "last_update_id": 10}, cfg_path)

            seen_payloads = []
            responses = [
                {
                    "ok": True,
                    "result": [
                        {"update_id": 11, "message": {"chat": {"id": 111111}, "text": "stranger"}},
                    ],
                },
                {
                    "ok": True,
                    "result": [
                        {"update_id": 12, "message": {"chat": {"id": 5508392568}, "message_id": 5, "text": "как дела с v4?", "from": {"username": "owner"}}},
                    ],
                },
            ]

            def _fake_urlopen(req, timeout=35.0):
                seen_payloads.append(json.loads(req.data.decode("utf-8")))
                return _FakeResponse(responses.pop(0))

            with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                msg = wait_for_next_user_message("123:ABC", allowed_chat_id=5508392568, config_path=cfg_path, max_wait_seconds=0)

            self.assertEqual(seen_payloads[0]["offset"], 11)
            self.assertEqual(seen_payloads[0]["timeout"], 25)
            self.assertEqual(seen_payloads[1]["offset"], 12)
            self.assertEqual(msg["text"], "как дела с v4?")
            self.assertEqual(msg["chat_id"], 5508392568)
            self.assertEqual(load_config(cfg_path)["last_update_id"], 12)


if __name__ == "__main__":
    unittest.main()
