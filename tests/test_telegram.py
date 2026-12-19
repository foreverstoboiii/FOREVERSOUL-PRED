from __future__ import annotations

import json
from pathlib import Path

from fsp.ingest.telegram import flatten_text, parse_narrative, parse_telegram


def test_flatten_text_list_and_str() -> None:
    assert flatten_text({"text": "привет"}) == "привет"
    assert flatten_text({"text": ["привет ", {"type": "bold", "text": "мир"}, "!"]}) == "привет мир!"


def test_parse_narrative_same_line_and_emphasis() -> None:
    txt = (
        "[HOOK] [ПОСТЫ, КОТОРЫЕ Я МОГ БЫ НЕ ПИСАТЬ]\n"
        "[1]\nПервый слайд про время и тишину.\n"
        "[C]\nПродолжение мысли на следующем слайде.\n"
        "[FINAL]\nИногда лучше молчать."
    )
    res = parse_narrative(txt)
    assert res is not None
    assert res["hook"] == "[ПОСТЫ, КОТОРЫЕ Я МОГ БЫ НЕ ПИСАТЬ]"
    assert res["n_slides"] == 2
    assert res["final"] == "Иногда лучше молчать."


def test_parse_narrative_ignores_plain_brackets() -> None:
    assert parse_narrative("[ПОСТЫ, КОТОРЫЕ МОГ БЫ НЕ ПИСАТЬ]\nпросто текст без тегов") is None


def test_parse_telegram_pipeline(tmp_path: Path) -> None:
    bot = "archive_bot"
    payload = {
        "messages": [
            {
                "id": 1,
                "type": "message",
                "date": "2026-07-01T10:00:00",
                "from": "user",
                "text": "/start",
            },
            {
                "id": 2,
                "type": "message",
                "date": "2026-07-01T10:01:00",
                "from": "user",
                "text": "https://pin.it/abc123",
            },
            {
                "id": 3,
                "type": "message",
                "date": "2026-07-01T10:02:00",
                "from": "user",
                "text": (
                    '{"text": "СЛОВА НИЧЕГО НЕ МЕНЯЮТ, НО ЭТИ..."}\n'
                    '{"text": "мы покупаем вещи которые нам [не нужны] ради чужих глаз.", "author": "Автор"}\n'
                    '{broken json line'
                ),
            },
            {
                "id": 4,
                "type": "message",
                "date": "2026-07-01T10:05:00",
                "from": bot,
                "text": (
                    "INSTAGRAM DRAFT (Part 1)\n\n"
                    "🎵 Music: Artist — Track\n\n"
                    "Caption (tap to copy):\n"
                    "Тестовое описание #тег1\n\n"
                    "Review the images in the Archive. If everything is perfect, click publish."
                ),
            },
            {
                "id": 5,
                "type": "message",
                "date": "2026-07-02T10:00:00",
                "from": "user",
                "text": "[HOOK]\nЧто я больше не называю любовью сегодня\n[FINAL]\nЛюбовь не про выживание.",
            },
            {
                # near-duplicate narrative; should win as canonical (latest revision)
                "id": 6,
                "type": "message",
                "date": "2026-07-03T10:00:00",
                "from": "user",
                "text": "[HOOK]\nЧто я больше не называю любовью сегодня!\n[FINAL]\nЛюбовь не про выживание!",
            },
        ]
    }
    p = tmp_path / "result.json"
    p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    units, rejected, drafts, stats = parse_telegram(p, bot_name=bot, fuzzy_threshold=92)

    assert stats["rejected"] == 3  # /start, pin.it, bad_jsonl_line
    reasons = set(rejected["reason"])
    assert {"command", "link", "bad_jsonl_line"} == reasons

    kinds = units["kind"].value_counts().to_dict()
    assert kinds["batch_title"] == 1
    assert kinds["quote"] == 1
    assert kinds["batch"] == 1
    assert kinds["narrative"] == 1  # deduplicated from 2

    q = units.loc[units["kind"] == "quote"].iloc[0]
    assert bool(q["batch_has_title"]) is True
    assert q["author"] == "Автор"

    nar = units.loc[units["kind"] == "narrative"].iloc[0]
    assert int(nar["msg_id"]) == 6  # latest revision kept
    assert int(nar["n_occurrences"]) == 2

    assert len(drafts) == 1
    d = drafts.iloc[0]
    assert d["part"] == 1
    assert d["music"] == "Artist — Track"
    assert d["caption_clean"] == "Тестовое описание"
    assert int(d["prev_user_msg_id"]) == 3
