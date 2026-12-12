import asyncio
import os
from datetime import datetime
from email.message import EmailMessage

import aiosmtplib
from dotenv import load_dotenv

load_dotenv(".env")


async def main() -> None:
    host = os.getenv("SMTP_HOST", "smtp.gmail.com")
    port = int(os.getenv("SMTP_PORT", "465"))
    ssl = os.getenv("SMTP_SSL", "true").lower() == "true"
    user = os.getenv("SMTP_USER", "")
    to = os.getenv("SMTP_TO", user)
    password = os.getenv("SMTP_PASSWORD", "")

    if not all([host, user, to, password]) or "ВСТАВЬТЕ" in password:
        print("SMTP не настроен. Заполните SMTP_* и SMTP_PASSWORD в .env")
        return

    msg = EmailMessage()
    msg["Subject"] = "[Быстрик] Тест SMTP - проверка fallback-пересылки"
    msg["From"] = user
    msg["To"] = to
    msg.set_content(
        "Тестовое письмо от бота Быстрик.\n\n"
        "Это проверка пересылки запроса специалисту при отсутствии ответа.\n\n"
        "ID пользователя в Telegram: TEST\n"
        "Текст вопроса: Тестовый запрос (проверка SMTP)\n"
        f"Дата и время запроса: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        "Контактные данные: не указаны\n"
    )

    try:
        if ssl:
            await aiosmtplib.send(msg, hostname=host, port=port, use_tls=True, username=user, password=password)
        else:
            await aiosmtplib.send(msg, hostname=host, port=port, start_tls=True, username=user, password=password)
        print("OK: тестовое письмо отправлено на", to)
    except Exception as e:
        print("ERROR:", type(e).__name__, str(e))


if __name__ == "__main__":
    asyncio.run(main())
