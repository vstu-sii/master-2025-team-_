# prompt_templates.py
from datetime import datetime
from typing import List


class PromptTemplates:
    def __init__(self):
        self.categories: List[str] = [
            "Еда", "Транспорт", "Развлечения", "Подписки", "Здоровье",
            "Одежда", "Техника", "Жилье", "Коммуналка", "Другое"
        ]
        self.categories_str = ", ".join(self.categories)
        self.today = datetime.now().strftime("%Y-%m-%d")

    def ocr_text_prompt(self, raw_text: str) -> str:
        return f"""Ты — финансовый парсер. Твоя задача — вернуть ТОЛЬКО чистый JSON без всякого markdown, без ```, без пояснений.

Текст чека:
{raw_text}

Верни ровно это (ни одного лишнего символа):
{{
  "amount": число,
  "currency": "RUB",
  "category": "одна из: {self.categories_str}",
  "merchant": строка или null,
  "date": "YYYY-MM-DD" или null
}}"""

    def plain_text_prompt(self, user_message: str) -> str:
        return f"""Ты — финансовый парсер. НИКАКОГО markdown, НИКАКИХ ```json, только чистый JSON.

Пользователь написал: "{user_message}"

Верни строго:
{{
  "amount": число,
  "currency": "RUB",
  "category": "одна из: {self.categories_str}",
  "merchant": строка или null,
  "date": "YYYY-MM-DD" или null (сегодня {self.today})
}}"""