import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Optional

import aiosmtplib
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandStart
from aiogram.types import FSInputFile, Message
from dotenv import load_dotenv
from openai import AsyncOpenAI


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
PROXYAPI_KEY = os.getenv("PROXYAPI_KEY", "").strip()
PROXYAPI_BASE_URL = os.getenv("PROXYAPI_BASE_URL", "https://api.proxyapi.ru/openai/v1").strip()
PROXYAPI_MODEL = os.getenv("PROXYAPI_MODEL", "openai/gpt-5.4-nano").strip()

SMTP_ENABLED = env_bool("SMTP_ENABLED", True)
SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com").strip()
SMTP_PORT = int(os.getenv("SMTP_PORT", "465"))
SMTP_SSL = env_bool("SMTP_SSL", True)
SMTP_USER = os.getenv("SMTP_USER", "").strip()
SMTP_TO = os.getenv("SMTP_TO", SMTP_USER).strip()
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "").strip()

SYSTEM_PROMPT_PATH = BASE_DIR / os.getenv("SYSTEM_PROMPT_PATH", "Системный_промпт_Быстрик.md")
KNOWLEDGE_BASE_PATH = BASE_DIR / os.getenv("KNOWLEDGE_BASE_PATH", "knowledge_base.json")
ATTACHMENTS_DIR = BASE_DIR / os.getenv("ATTACHMENTS_DIR", "attachments")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
ADMIN_IDS = {
    int(x.strip())
    for x in os.getenv("ADMIN_IDS", "").split(",")
    if x.strip().lstrip("-").isdigit()
}

GREETING = "Привет! Я, Быстрик — капля заботы от профсоюза. Чем помочь?"
FALLBACK_PHRASE = "К сожалению, я не нашёл ответ на ваш вопрос. Ваш запрос передан специалисту. Мы свяжемся с вами в ближайшее время!"

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("bistrik")


@dataclass
class UserState:
    history: list[dict] = field(default_factory=list)
    pending_fallback: bool = False
    last_question: str = ""
    last_fallback_at: Optional[datetime] = None


user_states: dict[int, UserState] = {}


def load_system_prompt() -> str:
    if not SYSTEM_PROMPT_PATH.exists():
        logger.warning("System prompt file not found: %s", SYSTEM_PROMPT_PATH)
        return "Ты — Быстрик, виртуальный помощник профсоюзной организации. Отвечай вежливо и по базе знаний."
    text = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    match = re.search(r"```text\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text.strip()


def load_knowledge_base() -> dict:
    if not KNOWLEDGE_BASE_PATH.exists():
        logger.warning("Knowledge base file not found: %s", KNOWLEDGE_BASE_PATH)
        return {"entries": []}
    with KNOWLEDGE_BASE_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return data
    return {"entries": []}


def save_knowledge_base() -> None:
    KNOWLEDGE_BASE["entries"] = KB_ENTRIES
    with KNOWLEDGE_BASE_PATH.open("w", encoding="utf-8") as f:
        json.dump(KNOWLEDGE_BASE, f, ensure_ascii=False, indent=2)


def reload_knowledge_base() -> None:
    global KNOWLEDGE_BASE, KB_ENTRIES
    KNOWLEDGE_BASE = load_knowledge_base()
    KB_ENTRIES = KNOWLEDGE_BASE.get("entries", []) if isinstance(KNOWLEDGE_BASE, dict) else []


def is_admin(user_id: Optional[int]) -> bool:
    return bool(user_id) and user_id in ADMIN_IDS


def format_entry(entry: dict) -> str:
    attachment = entry.get("attachment") or "-"
    keywords = ", ".join(entry.get("keywords", []) or [])
    answer = str(entry.get("answer", "")).strip()
    if len(answer) > 350:
        answer = answer[:347] + "..."
    return (
        f"ID: {entry.get('id', '-')}\n"
        f"Категория: {entry.get('category', '-')}\n"
        f"Ключевые слова: {keywords}\n"
        f"Вложение: {attachment}\n"
        f"Ответ: {answer}"
    )


SYSTEM_PROMPT = load_system_prompt()
KNOWLEDGE_BASE = load_knowledge_base()
KB_ENTRIES = KNOWLEDGE_BASE.get("entries", []) if isinstance(KNOWLEDGE_BASE, dict) else []


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def find_best_entry(user_text: str) -> Optional[dict]:
    text = normalize(user_text)
    if not text:
        return None

    best_entry = None
    best_score = 0
    for entry in KB_ENTRIES:
        keywords = entry.get("keywords", []) or []
        score = 0
        for kw in keywords:
            nkw = normalize(str(kw))
            if not nkw:
                continue
            if nkw in text:
                score += 2
            else:
                # weak token overlap for short phrases
                tokens = [t for t in re.split(r"[\s,.;:!?()\"']+", nkw) if len(t) > 2]
                if tokens and any(t in text for t in tokens):
                    score += 1
        if score > best_score:
            best_score = score
            best_entry = entry

    return best_entry if best_score > 0 else None


def build_kb_context(user_text: str) -> str:
    entry = find_best_entry(user_text)
    if not entry:
        return ""
    attachment = entry.get("attachment")
    attachment_note = f"Дополнительный файл: {attachment}" if attachment else "Дополнительный файл: нет"
    return (
        "\n\n[КОНТЕКСТ ИЗ БАЗЫ ЗНАНИЙ]\n"
        f"Категория: {entry.get('category', '')}\n"
        f"Ключевые слова: {', '.join(entry.get('keywords', []))}\n"
        f"Ответ из базы: {entry.get('answer', '')}\n"
        f"{attachment_note}\n"
        "[КОНЕЦ КОНТЕКСТА]"
    )


def get_user_state(user_id: int) -> UserState:
    state = user_states.get(user_id)
    if state is None:
        state = UserState()
        user_states[user_id] = state
    return state


def trim_history(state: UserState, max_messages: int = 12) -> None:
    if len(state.history) > max_messages:
        state.history = state.history[-max_messages:]


async def send_fallback_email(user: Message, question: str, answer: str, contact_text: str = "") -> None:
    if not SMTP_ENABLED:
        logger.info("SMTP disabled; fallback email skipped.")
        return
    if not (SMTP_HOST and SMTP_PORT and SMTP_USER and SMTP_TO and SMTP_PASSWORD):
        logger.warning("SMTP is not fully configured; fallback email skipped.")
        return

    msg = EmailMessage()
    msg["Subject"] = f"[Быстрик] Запрос без ответа от пользователя {user.from_user.id if user.from_user else 'unknown'}"
    msg["From"] = SMTP_USER
    msg["To"] = SMTP_TO

    user_id = user.from_user.id if user.from_user else "unknown"
    username = user.from_user.username if user.from_user and user.from_user.username else "-"
    full_name = user.from_user.full_name if user.from_user else "-"
    dt = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    body = (
        "Новый запрос, на который бот не нашёл ответ в базе знаний.\n\n"
        f"ID пользователя в Telegram: {user_id}\n"
        f"Username: @{username}\n"
        f"Имя в Telegram: {full_name}\n"
        f"Дата и время запроса: {dt}\n\n"
        f"Текст вопроса:\n{question}\n\n"
        f"Ответ бота:\n{answer}\n\n"
        f"Контактные данные (если пользователь предоставил):\n{contact_text or 'не указаны'}\n"
    )
    msg.set_content(body)

    try:
        if SMTP_SSL:
            await aiosmtplib.send(msg, hostname=SMTP_HOST, port=SMTP_PORT, use_tls=True, username=SMTP_USER, password=SMTP_PASSWORD)
        else:
            await aiosmtplib.send(msg, hostname=SMTP_HOST, port=SMTP_PORT, start_tls=True, username=SMTP_USER, password=SMTP_PASSWORD)
        logger.info("Fallback email sent for user %s", user_id)
    except Exception:
        logger.exception("Failed to send fallback email")


def has_contact_hint(text: str) -> bool:
    t = normalize(text)
    if not t:
        return False
    # simple heuristic: phone/email/name cues
    if re.search(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", text):
        return True
    if re.search(r"(?:\+?\d[\d\s\-()]{8,}\d)", text):
        return True
    if any(k in t for k in ["меня зовут", "имя", "телефон", "почта", "email", "свяжитесь", "мой номер"]):
        return True
    return False


async def generate_answer(user_id: int, user_text: str) -> str:
    if not PROXYAPI_KEY or PROXYAPI_KEY.startswith("ВСТАВЬТЕ"):
        return "Служебная настройка бота ещё не завершена. Пожалуйста, попробуйте позже 💧"

    state = get_user_state(user_id)
    kb_context = build_kb_context(user_text)
    system_content = SYSTEM_PROMPT + kb_context

    messages = [{"role": "system", "content": system_content}]
    messages.extend(state.history)
    messages.append({"role": "user", "content": user_text})

    client = AsyncOpenAI(api_key=PROXYAPI_KEY, base_url=PROXYAPI_BASE_URL)
    try:
        completion = await client.chat.completions.create(
            model=PROXYAPI_MODEL,
            messages=messages,
            temperature=0.2,
        )
    except Exception:
        logger.exception("ProxyAPI request failed")
        return "Сейчас у меня временные трудности с ответом. Попробуйте, пожалуйста, чуть позже 💧"
    finally:
        await client.close()

    answer = ""
    try:
        answer = (completion.choices[0].message.content or "").strip()
    except Exception:
        logger.exception("Unexpected ProxyAPI response format")
    if not answer:
        return "Сейчас у меня временные трудности с ответом. Попробуйте, пожалуйста, чуть позже 💧"

    state.history.append({"role": "user", "content": user_text})
    state.history.append({"role": "assistant", "content": answer})
    trim_history(state)
    return answer


async def maybe_send_attachment(message: Message, user_text: str, answer: str) -> None:
    if FALLBACK_PHRASE.lower() in answer.lower():
        return
    entry = find_best_entry(user_text)
    if not entry:
        return
    attachment = entry.get("attachment")
    if not attachment:
        return
    file_path = ATTACHMENTS_DIR / str(attachment)
    if not file_path.exists():
        logger.info("Attachment not found, skipping: %s", file_path)
        return
    try:
        await message.answer_document(FSInputFile(str(file_path)))
    except Exception:
        logger.exception("Failed to send attachment: %s", file_path)


async def handle_fallback_flow(message: Message, user_text: str, answer: str) -> None:
    user = message.from_user
    if not user:
        return
    state = get_user_state(user.id)

    is_fallback = FALLBACK_PHRASE.lower() in answer.lower()
    if is_fallback:
        state.pending_fallback = True
        state.last_question = user_text
        state.last_fallback_at = datetime.now()
        await send_fallback_email(message, question=user_text, answer=answer)
        return

    # If user provides contact after fallback, forward it to specialist.
    if state.pending_fallback and has_contact_hint(user_text):
        state.pending_fallback = False
        await send_fallback_email(
            message,
            question=state.last_question or "(контакт после предыдущего запроса без ответа)",
            answer="Пользователь предоставил контактные данные после fallback.",
            contact_text=user_text,
        )


dp = Dispatcher()


@dp.message(CommandStart())
async def cmd_start(message: Message) -> None:
    await message.answer(GREETING)


@dp.message(Command("whoami"))
async def cmd_whoami(message: Message) -> None:
    uid = message.from_user.id if message.from_user else "unknown"
    role = "администратор" if is_admin(message.from_user.id if message.from_user else None) else "пользователь"
    await message.answer(f"Ваш Telegram ID: {uid}\nРоль: {role}")


@dp.message(Command("admin"))
async def cmd_admin(message: Message) -> None:
    if not is_admin(message.from_user.id if message.from_user else None):
        await message.answer("Эта команда доступна только администратору.")
        return
    text = (
        "Команды администратора:\n"
        "/whoami — показать ваш Telegram ID\n"
        "/kb_list — список записей базы знаний\n"
        "/kb_get <id> — показать запись\n"
        "/kb_add <id> | <категория> | <ключевые слова через запятую> | <ответ> | <вложение или -> — добавить/обновить запись\n"
        "/kb_del <id> — удалить запись\n"
        "/kb_attach <id> — отправьте команду как подпись к документу (PDF/текст/таблица), файл сохранится в attachments/\n"
        "/kb_reload — перечитать knowledge_base.json с диска\n\n"
        "Формат базы: ключевые слова → ответ. Файл: knowledge_base.json."
    )
    await message.answer(text)


@dp.message(Command("kb_list"))
async def cmd_kb_list(message: Message) -> None:
    if not is_admin(message.from_user.id if message.from_user else None):
        await message.answer("Эта команда доступна только администратору.")
        return
    if not KB_ENTRIES:
        await message.answer("База знаний пуста.")
        return
    lines = []
    for e in KB_ENTRIES:
        lines.append(f"- {e.get('id','?')} | {e.get('category','?')} | вложение: {e.get('attachment') or '-'}")
    text = "Записи базы знаний:\n" + "\n".join(lines)
    if len(text) > 3900:
        text = text[:3900] + "\n..."
    await message.answer(text)


@dp.message(Command("kb_get"))
async def cmd_kb_get(message: Message) -> None:
    if not is_admin(message.from_user.id if message.from_user else None):
        await message.answer("Эта команда доступна только администратору.")
        return
    parts = (message.text or "").split(maxsplit=1)
    if len(parts) < 2:
        await message.answer("Использование: /kb_get <id>")
        return
    entry_id = parts[1].strip()
    entry = next((e for e in KB_ENTRIES if str(e.get("id")) == entry_id), None)
    if not entry:
        await message.answer(f"Запись с id '{entry_id}' не найдена.")
        return
    await message.answer(format_entry(entry))


@dp.message(Command("kb_del"))
async def cmd_kb_del(message: Message) -> None:
    if not is_admin(message.from_user.id if message.from_user else None):
        await message.answer("Эта команда доступна только администратору.")
        return
    parts = (message.text or "").split(maxsplit=1)
    if len(parts) < 2:
        await message.answer("Использование: /kb_del <id>")
        return
    entry_id = parts[1].strip()
    before = len(KB_ENTRIES)
    KB_ENTRIES[:] = [e for e in KB_ENTRIES if str(e.get("id")) != entry_id]
    if len(KB_ENTRIES) == before:
        await message.answer(f"Запись с id '{entry_id}' не найдена.")
        return
    save_knowledge_base()
    await message.answer(f"Запись '{entry_id}' удалена и база сохранена.")


@dp.message(Command("kb_reload"))
async def cmd_kb_reload(message: Message) -> None:
    if not is_admin(message.from_user.id if message.from_user else None):
        await message.answer("Эта команда доступна только администратору.")
        return
    reload_knowledge_base()
    await message.answer(f"База знаний перечитана. Записей: {len(KB_ENTRIES)}.")


@dp.message(Command("kb_add"))
async def cmd_kb_add(message: Message) -> None:
    if not is_admin(message.from_user.id if message.from_user else None):
        await message.answer("Эта команда доступна только администратору.")
        return
    raw = (message.text or "")
    payload = raw.split(maxsplit=1, sep=" ")
    if len(payload) < 2:
        await message.answer(
            "Использование:\n/kb_add <id> | <категория> | <ключевые слова через запятую> | <ответ> | <вложение или ->"
        )
        return
    parts = [p.strip() for p in payload[1].split("|")]
    if len(parts) < 4:
        await message.answer(
            "Нужно минимум 4 поля: id | категория | ключевые слова | ответ | вложение(необязательно).\n"
            "Пример: /kb_add test1 | Тест | тест, проверка | Это тестовый ответ | -"
        )
        return
    entry_id, category, keywords_raw, answer = parts[0], parts[1], parts[2], parts[3]
    attachment = parts[4] if len(parts) > 4 else "-"
    attachment = None if attachment in {"", "-", "нет", "None", "null"} else attachment
    keywords = [k.strip() for k in keywords_raw.split(",") if k.strip()]
    if not entry_id or not answer:
        await message.answer("ID и ответ обязательны.")
        return
    entry = {
        "id": entry_id,
        "category": category or "Без категории",
        "keywords": keywords,
        "answer": answer,
        "attachment": attachment,
    }
    existing = next((e for e in KB_ENTRIES if str(e.get("id")) == entry_id), None)
    if existing:
        existing.update(entry)
        action = "обновлена"
    else:
        KB_ENTRIES.append(entry)
        action = "добавлена"
    save_knowledge_base()
    await message.answer(f"Запись '{entry_id}' {action}. Всего записей: {len(KB_ENTRIES)}.")


@dp.message(F.document)
async def on_document(message: Message) -> None:
    user = message.from_user
    if not is_admin(user.id if user else None):
        return
    caption = (message.caption or "").strip()
    if not caption.startswith("/kb_attach"):
        return
    parts = caption.split(maxsplit=1)
    if len(parts) < 2:
        await message.answer("Использование: отправьте документ с подписью /kb_attach <id>")
        return
    entry_id = parts[1].strip()
    entry = next((e for e in KB_ENTRIES if str(e.get("id")) == entry_id), None)
    if not entry:
        await message.answer(f"Запись с id '{entry_id}' не найдена. Сначала создайте её через /kb_add.")
        return
    doc = message.document
    if not doc:
        await message.answer("Документ не найден.")
        return
    ATTACHMENTS_DIR.mkdir(parents=True, exist_ok=True)
    filename = doc.file_name or f"{entry_id}_attachment"
    safe_name = re.sub(r"[^A-Za-zА-Яа-я0-9._-]", "_", filename)
    dest = ATTACHMENTS_DIR / safe_name
    try:
        file = await message.bot.get_file(doc.file_id)
        await message.bot.download_file(file.file_path, destination=str(dest))
    except Exception:
        logger.exception("Failed to download attachment")
        await message.answer("Не удалось сохранить файл. Проверьте логи сервера.")
        return
    entry["attachment"] = safe_name
    save_knowledge_base()
    await message.answer(f"Файл сохранён как attachments/{safe_name} и привязан к записи '{entry_id}'.")


@dp.message(F.text)
async def on_text(message: Message) -> None:
    user_text = (message.text or "").strip()
    if not user_text:
        return
    if user_text.startswith("/"):
        return

    user = message.from_user
    user_id = user.id if user else 0

    async with ChatActionTyping(message):
        answer = await generate_answer(user_id, user_text)
        await handle_fallback_flow(message, user_text, answer)
        await message.answer(answer)
        await maybe_send_attachment(message, user_text, answer)


class ChatActionTyping:
    """Small async context manager for Telegram 'typing' action."""

    def __init__(self, message: Message):
        self.message = message
        self._task: Optional[asyncio.Task] = None
        self._stop = asyncio.Event()

    async def _loop(self) -> None:
        try:
            while not self._stop.is_set():
                try:
                    await self.message.bot.send_chat_action(chat_id=self.message.chat.id, action="typing")
                except Exception:
                    return
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=4)
                except asyncio.TimeoutError:
                    pass
        except asyncio.CancelledError:
            return

    async def __aenter__(self):
        self._stop.clear()
        self._task = asyncio.create_task(self._loop())
        return self

    async def __aexit__(self, exc_type, exc, tb):
        self._stop.set()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass


async def main() -> None:
    if not TELEGRAM_BOT_TOKEN or TELEGRAM_BOT_TOKEN.startswith("ВСТАВЬТЕ"):
        raise RuntimeError("TELEGRAM_BOT_TOKEN не задан. Заполните .env по инструкции.")
    if not PROXYAPI_KEY or PROXYAPI_KEY.startswith("ВСТАВЬТЕ"):
        logger.warning("PROXYAPI_KEY не задан. Бот запустится, но ответы модели не будут работать до заполнения .env.")

    bot = Bot(token=TELEGRAM_BOT_TOKEN)
    logger.info("Starting Bistrik bot with model %s", PROXYAPI_MODEL)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
