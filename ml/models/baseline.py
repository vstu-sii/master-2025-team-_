# baseline.py
import base64
from typing import Dict, Any
import numpy as np
import cv2
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import json

from openai import OpenAI
from ml.prompt_templates import PromptTemplates

# Ollama клиент (локальная модель)
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

# PaddleOCR
try:
    from paddleocr import PaddleOCR

    ocr = PaddleOCR(
        lang='ru',
        # use_gpu=False,
        # det=True,
        # rec=True,
        # show_log=False
    )
    OCR_AVAILABLE = True
except Exception as e:
    print(f"OCR недоступен: {e}")
    ocr = None
    OCR_AVAILABLE = False

prompts = PromptTemplates()

app = FastAPI(title="Expense Tracker — 100% рабочий бесплатный бэкенд")


class ExpenseInput(BaseModel):
    input_type: str  # "text" или "image"
    data: str        # текст или base64


@app.post("/process_expense")
async def process_expense(payload: ExpenseInput) -> Dict[str, Any]:
    try:
        raw_text = None
        model_name = "gemma2:9b-instruct-q8_0"

        # if payload.input_type == "image":
        #     if not OCR_AVAILABLE:
        #         raise HTTPException(503, "OCR не установлен")
        #
        #     img_bytes = base64.b64decode(payload.data)
        #     nparr = np.frombuffer(img_bytes, np.uint8)
        #     img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        #     if img is None:
        #         raise ValueError("Не удалось прочитать изображение")
        #
        #     result = ocr.predict(img)
        #     lines = [line[1][0] for res in result for line in (res or [])]
        #     raw_text = " ".join(lines).strip()
        #     prompt = prompts.ocr_text_prompt(raw_text)
        if payload.input_type == "image":
            if not OCR_AVAILABLE:
                raise HTTPException(503, "OCR не установлен")

            img_bytes = base64.b64decode(payload.data)
            nparr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("Не удалось прочитать изображение")

            result = ocr.predict(img)

            lines = []
            for page in result:
                if page:
                    for line in page:
                        if len(line) >= 2:
                            lines.append(line[1][0])
            raw_text = " ".join(lines).strip() or "[пустой чек]"
            prompt = prompts.ocr_text_prompt(raw_text)

        elif payload.input_type == "text":
            raw_text = payload.data
            prompt = prompts.plain_text_prompt(raw_text)
        else:
            raise HTTPException(400, "input_type: 'text' или 'image'")

        # Запрос к Ollama
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=500,
        )

        raw_output = response.choices[0].message.content.strip()

        # Защита от ```json
        cleaned_output = raw_output
        if "```" in raw_output:
            # Вырезаем всё между ``` (если есть)
            start = raw_output.find("```")
            end = raw_output.rfind("```")
            if end > start:
                cleaned_output = raw_output[start+3:end].strip()
            # Если не сработало — просто убираем ``` с начала и конца
            cleaned_output = cleaned_output.replace("```json", "").replace("```", "").strip()

        # Попробуем распарсить JSON (на случай битого)
        try:
            parsed = json.loads(cleaned_output)
        except json.JSONDecodeError:
            parsed = {"error": "invalid_json", "raw": cleaned_output}

        return {
            "extracted_data": parsed,
            "raw_text": raw_text or payload.data,
            "model": model_name,
            "input_type": payload.input_type
        }

    except Exception as e:
        raise HTTPException(500, f"Ошибка: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)