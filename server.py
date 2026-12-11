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
if os.name == "nt":
    # Windows portable-билд: llama-server.exe лежит рядом в ./llama/
    _llama_candidates = [
        APP_DIR / "llama" / "llama-server.exe",
        APP_DIR / "llama.cpp" / "build" / "bin" / "Release" / "llama-server.exe",
        APP_DIR / "llama.cpp" / "build-cpu" / "bin" / "llama-server.exe",
    ]
    LLAMA_BIN = next((p for p in _llama_candidates if p.is_file()), _llama_candidates[0])
else:
    LLAMA_BIN = APP_DIR / "llama.cpp" / "build-cpu" / "bin" / "llama-server"
LLAMA_PORT = 8080
APP_PORT = int(os.environ.get("VLM_APP_PORT", "8000"))
HOST = "127.0.0.1"

MODEL = MODELS_DIR / "Qwen3VL-2B-Instruct-Q4_K_M.gguf"
MMPROJ = MODELS_DIR / "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf"

# Визуальные проекторы (mmproj) не являются отдельными моделями выбора
MMPROJ_PREFIXES = ("mmproj", "clip", "mtmd")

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

LOGS_DIR = APP_DIR / "logs"


class SessionLogger:
    """Сохраняет анализируемую картинку и полный лог диалога в logs/YYYY-MM-DD_NNN/."""

    def __init__(self):
        self.session_dir = None
        self.log_path = None
        self._active = False
        self.tokens_prompt = 0
        self.tokens_completion = 0

    def start(self, image_b64=None, ext="jpg"):
        """Создаёт папку сессии с картинкой и файлом лога. Есть активная сессия — возвращается как есть."""
        if self._active and self.session_dir and self.session_dir.exists():
            return self.session_dir
        self._active = False
        self.tokens_prompt = 0
        self.tokens_completion = 0
        today = time.strftime("%Y-%m-%d")
        n = 1
        while (LOGS_DIR / f"{today}_{n:03d}").exists():
            n += 1
        self.session_dir = LOGS_DIR / f"{today}_{n:03d}"
        self.session_dir.mkdir(parents=True, exist_ok=True)
        if image_b64:
            try:
                (self.session_dir / f"input.{ext}").write_bytes(base64.b64decode(image_b64))
            except Exception:
                pass  # картинка не критична, лог важнее
        self.log_path = self.session_dir / "session.txt"
        try:
            self.log_path.write_text("", encoding="utf-8")
            self._write("=== SESSION START ===")
        except Exception:
            self.log_path = None  # лог недоступен — не блокируем запрос
        self._active = True
        return self.session_dir

    def _write(self, text):
        if not self.log_path:
            return
        try:
            # если директория/файл были удалены — пересоздаём (отказоустойчивость)
            if not self.log_path.parent.exists():
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(text + "\n")
        except Exception:
            pass  # сбой лога не должен останавливать работу

    def add(self, role, text):
        t = time.strftime("%H:%M:%S")
        self._write(f"[{t}] {role.upper()}\n{text}\n")

    @property
    def active(self):
        return self._active

    def stop(self):
        self._active = False


session_logger = SessionLogger()
llama_proc = None

# Выбранная модель (имя файла .gguf в models/). По умолчанию — основная.
selected_model = MODEL.name


def check_models():
    """Проверяет наличие файлов моделей и возвращает список недостающих."""
    missing = [p.name for p in (MODEL, MMPROJ) if not p.is_file()]
    return missing


def list_models():
    """Список выбираемых моделей: все .gguf в models/, кроме визуальных проекторов."""
    if not MODELS_DIR.is_dir():
        return []
    result = []
    for f in sorted(MODELS_DIR.glob("*.gguf")):
        lower = f.name.lower()
        if lower.startswith(MMPROJ_PREFIXES):
            continue
        result.append(f.name)
    return result


def find_mmproj(model_name):
    """Подбирает mmproj для заданной модели по схожему имени."""
    base = Path(model_name).stem.lower()
    for f in sorted(MODELS_DIR.glob("*.gguf")):
        lower = f.name.lower()
        if lower.startswith(MMPROJ_PREFIXES) and base[:6] in lower:
            return f.name
    return None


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
    model_path = MODELS_DIR / selected_model
    if not model_path.is_file():
        raise RuntimeError(f"Файл модели '{selected_model}' не найден в 'models/'")
    mmproj_name = find_mmproj(selected_model) or MMPROJ.name
    mmproj_path = MODELS_DIR / mmproj_name
    missing = [p.name for p in (model_path, mmproj_path) if not p.is_file()]
    if missing:
        raise RuntimeError(
            "Не найдены файлы моделей в папке 'models/': " + ", ".join(missing) +
            ". Скачайте их туда — инструкция и ссылки в README, раздел «Загрузка моделей»."
        )
    log = open(APP_DIR / "llama-server.log", "ab")
    cmd = [
        str(LLAMA_BIN), "-m", str(model_path), "--mmproj", str(mmproj_path),
        "--host", HOST, "--port", str(LLAMA_PORT), "-c", "2048",
        "-np", "1", "-ngl", "0", "--image-min-tokens", "256", "--image-max-tokens", "512",
    ]
    llama_proc = subprocess.Popen(cmd, stdout=log, stderr=log)
    # ждём готовности (до 90 сек — на этом железе кодирование медленное)
    for _ in range(90):
        time.sleep(1)
        if llama_healthy():
            return
    raise RuntimeError("llama-server не поднялся. Лог: llmr/server llama-server.log")


def set_model(name):
    """Устанавливает активную модель. Доступно только до старта диалога."""
    global selected_model, llama_proc
    if session_logger.active:
        raise RuntimeError("Нельзя сменить модель после начала диалога. Сначала начните новую сессию.")
    if name not in list_models():
        raise RuntimeError(f"Модель '{name}' недоступна в models/.")
    selected_model = name
    # если llama-server уже запущен с другой моделью — перезапускаем
    if llama_proc and llama_proc.poll() is None:
        llama_proc.terminate()
        llama_proc.wait()
        llama_proc = None
    return {"model": selected_model}


def chat_stream(image_b64=None, text="", system_key="ocr", max_tokens=300, temperature=0.1):
    """Генератор: стримит токены ответа и в конце отдаёт dict с метриками.
    Каждый элемент — (event, data):
      event='delta' -> data='текст порции'
      event='usage' -> data={'tps':..,'prompt_tokens':..,'completion_tokens':..}
      event='done'  -> data=None
    """
    start_llama()
    content = []
    user_prompt = text or "Что на этом изображении?"
    session_logger.add("user", user_prompt)
    if system_key and system_key in SYSTEM_PROMPTS:
        content.append({"type": "text", "text": SYSTEM_PROMPTS[system_key] + "\n"})
    if image_b64:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}})
    content.append({"type": "text", "text": user_prompt})
    payload = {
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    req = urllib.request.Request(
        f"http://{HOST}:{LLAMA_PORT}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    result_parts = []
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    tps = None
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except Exception:
                continue
            # токен ответа
            delta = chunk.get("choices", [{}])[0].get("delta", {})
            piece = delta.get("content", "")
            if piece:
                result_parts.append(piece)
                yield ("delta", piece)
            # метрики кумулятивно
            if "usage" in chunk and chunk["usage"]:
                u = chunk["usage"]
                usage["prompt_tokens"] = max(usage["prompt_tokens"], u.get("prompt_tokens", 0))
                usage["completion_tokens"] = max(usage["completion_tokens"], u.get("completion_tokens", 0))
            if "timings" in chunk and chunk["timings"]:
                tps = chunk["timings"].get("predicted_per_second", tps)

    result = "".join(result_parts)
    session_logger.add("assistant", result)
    # накапливаем счётчик бюджета сессии
    session_logger.tokens_prompt += usage["prompt_tokens"]
    session_logger.tokens_completion += usage["completion_tokens"]
    yield ("usage", {
        "tps": round(tps, 1) if tps else None,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "session_prompt_tokens": session_logger.tokens_prompt,
        "session_completion_tokens": session_logger.tokens_completion,
        "session_dir": str(session_logger.session_dir) if session_logger.session_dir else None,
    })
    yield ("done", None)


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
        elif self.path == "/api/session":
            self._send(200, {
                "active": session_logger.active,
                "dir": str(session_logger.session_dir) if session_logger.session_dir else None,
            })
        elif self.path == "/api/models":
            self._send(200, {
                "models": list_models(),
                "current": selected_model,
                "locked": session_logger.active,
            })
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
        if self.path == "/api/shutdown":
            try:
                self._send(200, {"status": "stopping"})
            except Exception:
                pass
            # завершаем сервер в отдельном потоке после отправки ответа
            import threading
            threading.Thread(target=shutdown_all, daemon=True).start()
            return

        if self.path == "/api/models":
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
                name = body.get("model")
                if not name:
                    self._send(400, {"error": "Не указана модель"})
                    return
                res = set_model(name)
                self._send(200, res)
            except Exception as e:
                self._send(500, {"error": str(e)})
            return

        if self.path == "/api/session/start":
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
                image_b64 = body.get("image")
                ext = body.get("ext", "jpg")
                d = session_logger.start(image_b64, ext)
                self._send(200, {"dir": str(d) if d else None, "active": session_logger.active})
                return
            except Exception as e:
                self._send(500, {"error": str(e)})
                return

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
            # гарантируем существующую папку сессии (пересоздаст, если была удалена)
            session_logger.start(image_b64, ext="jpg")
            self._stream_chat(image_b64, text, system_key, max_tokens, temperature)
        except Exception as e:
            self._send(500, {"error": str(e)})

    def _stream_chat(self, image_b64, text, system_key, max_tokens, temperature):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        try:
            for event, data in chat_stream(image_b64, text, system_key, max_tokens, temperature):
                if event == "delta":
                    self.wfile.write(("data: " + json.dumps({"delta": data}, ensure_ascii=False) + "\n\n").encode())
                elif event == "usage":
                    self.wfile.write(("data: " + json.dumps({"usage": data}, ensure_ascii=False) + "\n\n").encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except BrokenPipeError:
            pass  # клиент закрыл соединение

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()


_httpd = None


def shutdown_all():
    """Останавливает llama-server и веб-сервер приложения."""
    global llama_proc
    if llama_proc and llama_proc.poll() is None:
        try:
            llama_proc.terminate()
            llama_proc.wait(timeout=5)
        except Exception:
            pass
        llama_proc = None
    if _httpd:
        try:
            _httpd.shutdown()
        except Exception:
            pass


def main():
    global _httpd
    # стартуем llama-server асинхронно (первый запрос уже подождёт)
    try:
        start_llama()
        print(f"llama-server готов на http://{HOST}:{LLAMA_PORT}")
    except Exception as e:
        print(f"Предупреждение: {e}")

    httpd = ThreadingHTTPServer((HOST, APP_PORT), Handler)
    _httpd = httpd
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