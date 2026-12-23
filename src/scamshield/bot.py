"""Telegram bot (long polling, so it needs no public URL or open port)."""

import html
import logging

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, LinkPreviewOptions, Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from .checker import Checker, Result
from .config import Settings, get_settings, setup_logging
from .domains import extract_urls
from .ratelimit import RateLimiter
from .scoring import Verdict
from .storage import Storage

log = logging.getLogger(__name__)
Ctx = ContextTypes.DEFAULT_TYPE

PRIVACY = (
    "<b>What I store</b>\n"
    "• A scrambled code (keyed hash) of your Telegram id and of the message\n"
    "• The verdict, which warning signs I found, and your 👍/👎\n\n"
    "<b>What I don't store</b>\n"
    "• The message text, your name, username or phone number\n\n"
    "If you tap <b>Donate message</b>, I save that one message to improve the bot. I remove phone "
    "numbers, emails, UPI ids and long numbers first, but I can't detect people's names, so don't "
    "donate a message with a name in it.\n\n"
    "/forget deletes everything linked to you. Messages also pass through Telegram's own servers."
)
START = (
    "👋 <b>ScamShield</b>\nForward me a suspicious SMS or WhatsApp message, or paste a link. "
    "I'll tell you if it looks like a scam, and why.\n\n"
    "I can be wrong. Never share an OTP or PIN, whatever I say.\n\n" + PRIVACY
)
HELP = (
    "Paste or forward a message as text. I can't read screenshots yet.\n\n"
    "/privacy – what I store\n/forget – delete my data\n\n"
    "<b>Lost money?</b> Call <b>1930</b> right away or report at cybercrime.gov.in."
)
TITLES = {
    Verdict.LIKELY_SCAM: "🔴 <b>LIKELY SCAM</b>",
    Verdict.SUSPICIOUS: "🟠 <b>SUSPICIOUS</b>",
    Verdict.SAFE: "🟢 <b>No scam signs found</b>",
}
ADVICE = {
    Verdict.LIKELY_SCAM: "Don't tap the link, call the number or pay. If you already paid or shared "
    "an OTP, call <b>1930</b> now.",
    Verdict.SUSPICIOUS: "Don't act on it yet. Check using the official app, or the number printed on "
    "your card or bill. Some genuine bank messages also land here.",
    Verdict.SAFE: "That isn't a guarantee. Never share an OTP or PIN, and check with the sender if "
    "you're unsure.",
}


def format_result(result: Result, text: str) -> str:
    parts = [TITLES[result.verdict]]
    if result.reasons:
        heading = "Worth noting:" if result.verdict is Verdict.SAFE else "Why:"
        parts.append(heading + "\n" + "\n".join(f"• {html.escape(r)}" for r in result.reasons))
    parts.append(ADVICE[result.verdict])
    out = "\n\n".join(parts)
    # Telegram turns bare domains into tappable links. Break them so a warning can't be tapped.
    for url in extract_urls(text):
        host = html.escape(url.split("//")[-1].split("/")[0].casefold())
        out = out.replace(host, host.replace(".", "[.]"))
    return out


def keyboard(check_id: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("👍 Correct", callback_data=f"fb:1:{check_id}"),
                InlineKeyboardButton("👎 Wrong", callback_data=f"fb:0:{check_id}"),
            ],
            [
                InlineKeyboardButton(
                    "Donate message to improve the bot", callback_data=f"ask:{check_id}"
                )
            ],
        ]
    )


class Bot:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.checker = Checker(settings)
        self.storage = Storage(settings.db_path, settings.hash_key())
        self.limiter = RateLimiter(settings.rate_limit, settings.rate_window_seconds)

    async def start(self, update: Update, _: Ctx) -> None:
        await update.message.reply_html(START)

    async def help(self, update: Update, _: Ctx) -> None:
        await update.message.reply_html(HELP)

    async def privacy(self, update: Update, _: Ctx) -> None:
        await update.message.reply_html(PRIVACY)

    async def forget(self, update: Update, _: Ctx) -> None:
        n = self.storage.forget(update.effective_user.id)
        await update.message.reply_text(f"Done. I deleted {n} records linked to you.")

    async def stats(self, update: Update, _: Ctx) -> None:
        if update.effective_user.id not in self.settings.admins:
            await update.message.reply_text("This command is for the bot's admin.")
            return
        s = self.storage.stats()
        acc = s["user_reported_accuracy"]
        await update.message.reply_text(
            f"Messages checked: {s['messages_checked']}\n"
            f"Unique users: {s['unique_telegram_users']}\n"
            + "\n".join(f"{k}: {v}" for k, v in s["verdicts"].items())
            + f"\nUser-reported accuracy: {'no ratings yet' if acc is None else f'{acc:.0%}'}"
            f" ({s['feedback_count']} ratings)\nDonated messages: {s['donated_messages']}"
        )

    async def check(self, update: Update, _: Ctx) -> None:
        message = update.message
        text = message.text or message.caption or ""
        if not text.strip():
            await message.reply_text("I can only read text for now. Please paste the message.")
            return
        if len(text) > self.settings.max_chars:
            await message.reply_text(
                f"That's too long. Send up to {self.settings.max_chars} characters."
            )
            return
        user_id = update.effective_user.id
        if not self.limiter.allow(user_id):
            await message.reply_text(
                "That's a lot of messages. Please wait a minute and try again."
            )
            return
        result = await self.checker.check_async(text)
        check_id = self.storage.record(text, result, "telegram", user_id)
        await message.reply_html(
            format_result(result, text) + "\n\n<i>Was this correct?</i>",
            reply_markup=keyboard(check_id),
            link_preview_options=LinkPreviewOptions(is_disabled=True),
            do_quote=True,  # donation reads the text back from the quoted message
        )

    async def button(self, update: Update, _: Ctx) -> None:
        query = update.callback_query
        action, *rest = (query.data or "").split(":")
        user_id = query.from_user.id
        if action == "fb" and len(rest) == 2:
            saved = self.storage.feedback(rest[1], rest[0] == "1", user_id)
            await query.answer("Thanks, saved!" if saved else "I no longer have that check.")
        elif action == "ask" and rest:
            await query.answer(
                "This saves the message text, with numbers removed. Don't donate it if it has "
                "someone's name. Tap the new button to confirm.", show_alert=True,
            )  # fmt: skip
            await query.edit_message_reply_markup(
                InlineKeyboardMarkup(
                    [[InlineKeyboardButton("Yes, donate it", callback_data=f"give:{rest[0]}")],
                     [InlineKeyboardButton("Cancel", callback_data=f"back:{rest[0]}")]]
                )
            )  # fmt: skip
        elif action == "back" and rest:
            await query.answer()
            await query.edit_message_reply_markup(keyboard(rest[0]))
        elif action == "give" and rest:
            # The text comes from the quoted message, so undonated text is never kept by us.
            original = getattr(query.message, "reply_to_message", None)
            text = (original.text or original.caption or "") if original else ""
            saved = bool(text) and self.storage.donate(rest[0], text, user_id)
            await query.answer(
                "Thank you! Saved." if saved else "I couldn't read that message any more."
            )
            await query.edit_message_reply_markup(keyboard(rest[0]))
        else:
            await query.answer()

    async def error(self, _: object, context: Ctx) -> None:
        # Type only: the exception or update could contain the user's message.
        log.error("Handler failed: %s", type(context.error).__name__)

    def build(self) -> Application:
        token = self.settings.telegram_token
        if not token or not token.get_secret_value():
            raise SystemExit("Set SCAMSHIELD_TELEGRAM_TOKEN first (get one from @BotFather).")
        app = Application.builder().token(token.get_secret_value()).build()
        private = filters.ChatType.PRIVATE
        for name in ("start", "help", "privacy", "forget", "stats"):
            app.add_handler(CommandHandler(name, getattr(self, name), private))
        app.add_handler(MessageHandler(private & ~filters.COMMAND, self.check))
        app.add_handler(CallbackQueryHandler(self.button))
        app.add_error_handler(self.error)
        return app


def main() -> None:
    setup_logging()
    Bot(get_settings()).build().run_polling(allowed_updates=["message", "callback_query"])


if __name__ == "__main__":
    main()
