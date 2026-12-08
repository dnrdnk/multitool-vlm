#!/usr/bin/env python3
"""MultiTool VLM — локальный бэкенд-прокси к llama-server.

Поднимает llama-server (если не запущен) и обслуживает веб-интерфейс:
загрузка изображения -> распознавание/чат через /v1/chat/completions.
"""
import base64
import json
import mimetypes
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
LLAMA_BIN = APP_DIR / "llama.cpp" / "build-cpu" / "bin" / "llama-server"
LLAMA_PORT = 8080
APP_PORT = int(os.environ.get("VLM_APP_PORT", "8000"))
HOST = "127.0.0.1"

MODEL = MODELS_DIR / "Qwen3VL-2B-Instruct-Q4_K_M.gguf"
MMPROJ = MODELS_DIR / "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf"

# Готовые системные промпты
SYSTEM_PROMPTS = {
    "ocr": "Ты — точный OCR-движок. Распознай весь текст на изображении и выведи его дословно, ничего не добавляя и не пересказывая.",
    "describe": "Опиши изображение подробно и структурированно: основные объекты, сцены, действия, цвета, общее настроение.",
    "qa": "Отвечай на вопросы по изображению кратко и по существу. Если в ответе не уверен — прямо скажи об этом.",
    "extract": "Извлеки из изображения структурированную информацию: все видимые данные, числа, таблицы, текстовые поля в виде аккуратного списка.",
    "krea2prompt": "You are a professional prompt engineer for the Krea 2 / Turbo generative image model. The input image is a reference or a brief. Compose a production-ready generation prompt covering these sections in order:\n1. Subject — main objects, characters and their actions.\n2. Environment — setting, place, background.\n3. Lighting — type, direction and mood of the light.\n4. Color palette — dominant tones and their interplay.\n5. Composition & camera — angle, framing, perspective, depth of field.\n6. Style & aesthetics — art direction, texture, overall mood.\n7. Quality — detail level and realism.\nOutput a single coherent prompt in ENGLISH, listing all sections, without transcribing the reference verbatim or describing the photo itself.",
    "anima1prompt": "You are a prompt engineer for the Anima 1.1 anime illustration model. It understands Danbooru-style tags (short comma-separated keywords) and cannot do photorealism. Build a prompt strictly in this priority order:\n1. Count/rating — number of characters (1girl, 2boys, solo) + rating tag.\n2. Character/series — who is depicted and from which work.\n3. Appearance — hair, eyes, figure.\n4. Clothing — outfit, accessories.\n5. Expression/pose — emotion and pose.\n6. Background — setting and environment.\n7. Quality tags — resolution and detail tags.\nOutput the result as a ready comma-separated tag list in LATIN script only, no Russian words, using Danbooru-style tags.",
}
DEFAULT_SYSTEM = "ocr"

llama_proc = None


def check_models():
    """Проверяет наличие файлов моделей и возвращает список недостающих."""
    missing = [p.name for p in (MODEL, MMPROJ) if not p.is_file()]
    return missing


def llama_healthy():
    try:
        with urllib.request.urlopen(f"http://{HOST}:{LLAMA_PORT}/health", timeout=3) as r:
            return json.loads(r.read().decode()).get("status") == "ok"
    except Exception:
        return False


def start_llama():
    global llama_proc
    if llama_healthy():
        return
    missing = check_models()
    if missing:
        raise RuntimeError(
            "Не найдены файлы моделей в папке 'models/': " + ", ".join(missing) +
            ". Скачайте их туда — инструкция и ссылки в README, раздел «Загрузка моделей»."
        )
    log = open(APP_DIR / "llama-server.log", "ab")
    cmd = [
        str(LLAMA_BIN), "-m", str(MODEL), "--mmproj", str(MMPROJ),
        "--host", HOST, "--port", str(LLAMA_PORT), "-c", "4096",
        "-ngl", "0", "--image-min-tokens", "256", "--image-max-tokens", "512",
    ]
    llama_proc = subprocess.Popen(cmd, stdout=log, stderr=log)
    # ждём готовности (до 90 сек — на этом железе кодирование медленное)
    for _ in range(90):
        time.sleep(1)
        if llama_healthy():
            return
    raise RuntimeError("llama-server не поднялся. Лог: llmr/server llama-server.log")


def chat(image_b64=None, text="", system_key="ocr", max_tokens=300, temperature=0.1):
    start_llama()
    content = []
    if system_key and system_key in SYSTEM_PROMPTS:
        content.append({"type": "text", "text": SYSTEM_PROMPTS[system_key] + "\n"})
    if image_b64:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}})
    content.append({"type": "text", "text": text or "Что на этом изображении?"})
    payload = {
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        f"http://{HOST}:{LLAMA_PORT}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read().decode())
    return data["choices"][0]["message"]["content"]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _index(self):
        self._send(200, (APP_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._index()
        elif self.path == "/api/prompts":
            self._send(200, {"prompts": SYSTEM_PROMPTS, "default": DEFAULT_SYSTEM})
        elif self.path.startswith("/static/"):
            name = Path(self.path.split("/", 2)[2]).name
            f = APP_DIR / "static" / name
            if f.is_file():
                self._send(200, f.read_bytes(), mimetypes.guess_type(str(f))[0] or "application/octet-stream")
            else:
                self._send(404, {"error": "not found"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/api/chat":
            self._send(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            image_b64 = body.get("image")
            text = body.get("text", "")
            system_key = body.get("system", DEFAULT_SYSTEM)
            max_tokens = int(body.get("max_tokens", 300))
            temperature = float(body.get("temperature", 0.1))
            if not image_b64:
                raise ValueError("Нет изображения")
            result = chat(image_b64, text, system_key, max_tokens, temperature)
            self._send(200, {"content": result})
        except Exception as e:
            self._send(500, {"error": str(e)})

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()


def main():
    # стартуем llama-server асинхронно (первый запрос уже подождёт)
    try:
        start_llama()
        print(f"llama-server готов на http://{HOST}:{LLAMA_PORT}")
    except Exception as e:
        print(f"Предупреждение: {e}")

    httpd = ThreadingHTTPServer((HOST, APP_PORT), Handler)
    print(f"Веб-интерфейс: http://{HOST}:{APP_PORT}  (Ctrl+C для выхода)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if llama_proc:
            llama_proc.terminate()


if __name__ == "__main__":
    main()