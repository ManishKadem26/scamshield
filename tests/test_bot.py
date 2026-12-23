import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from scamshield.bot import PRIVACY, START, Bot, format_result

SCAM = "SBI account blocked. Call 9876543210 or open http://sbi-kyc-update.xyz/login"


@pytest.fixture
def bot(settings):
    return Bot(settings)


def message(text, user=1):
    m = SimpleNamespace(text=text, caption=None, reply_text=AsyncMock(), reply_html=AsyncMock())
    return SimpleNamespace(message=m, effective_user=SimpleNamespace(id=user))


def press(data, original=SCAM, user=1):
    quoted = SimpleNamespace(text=original, caption=None)
    q = SimpleNamespace(data=data, from_user=SimpleNamespace(id=user), answer=AsyncMock(),
                        edit_message_reply_markup=AsyncMock(),
                        message=SimpleNamespace(reply_to_message=quoted))  # fmt: skip
    return SimpleNamespace(callback_query=q)


async def send(bot, text=SCAM, user=1) -> str:
    u = message(text, user)
    await bot.check(u, None)
    buttons = u.message.reply_html.call_args.kwargs["reply_markup"].inline_keyboard
    return buttons[0][0].callback_data.split(":")[-1]


async def test_verdict_and_feedback(bot):
    check_id = await send(bot)
    await bot.button(press(f"fb:1:{check_id}"), None)
    assert bot.storage.stats()["user_reported_accuracy"] == 1.0


async def test_another_user_cannot_rate_or_donate_my_check(bot):
    check_id = await send(bot, user=1)
    await bot.button(press(f"fb:0:{check_id}", user=2), None)
    await bot.button(press(f"give:{check_id}", user=2), None)
    s = bot.storage.stats()
    assert (s["feedback_count"], s["donated_messages"]) == (0, 0)


async def test_text_is_stored_only_after_donation_and_is_redacted(bot, settings):
    check_id = await send(bot)
    dump = "\n".join(sqlite3.connect(settings.db_path).iterdump())
    assert "sbi-kyc-update" not in dump
    await bot.button(press(f"ask:{check_id}"), None)
    assert bot.storage.stats()["donated_messages"] == 0
    await bot.button(press(f"give:{check_id}"), None)
    dump = "\n".join(sqlite3.connect(settings.db_path).iterdump())
    assert "sbi-kyc-update.xyz" in dump and "9876543210" not in dump and "/login" not in dump


async def test_forget_deletes_checks_and_donations(bot):
    check_id = await send(bot)
    await bot.button(press(f"give:{check_id}"), None)
    await bot.forget(message("/forget"), None)
    s = bot.storage.stats()
    assert (s["messages_checked"], s["donated_messages"]) == (0, 0)


async def test_stats_is_admin_only(bot):
    u, admin = message("/stats", 1), message("/stats", 7)
    await bot.stats(u, None)
    await bot.stats(admin, None)
    assert "admin" in u.message.reply_text.call_args.args[0]
    assert "Messages checked" in admin.message.reply_text.call_args.args[0]


async def test_rate_limit_and_size_limit(bot):
    long = message("a" * 5000)
    await bot.check(long, None)
    assert "too long" in long.message.reply_text.call_args.args[0]
    for _ in range(5):
        await bot.check(message("hi"), None)
    last = message("hi")
    await bot.check(last, None)
    assert "wait" in last.message.reply_text.call_args.args[0]


def test_scam_link_is_not_tappable_in_reply(bot):
    out = format_result(bot.checker.check(SCAM), SCAM)
    assert "sbi-kyc-update[.]xyz" in out and "sbi-kyc-update.xyz" not in out


def test_html_is_escaped(bot):
    text = "KYC update <b>now</b> http://sbi-kyc.xyz/<script>"
    assert "<script>" not in format_result(bot.checker.check(text), text)


def test_start_shows_the_privacy_notice_and_app_builds(bot):
    assert PRIVACY in START and len(START) < 4096
    assert bot.build()
