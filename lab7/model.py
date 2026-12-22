import logging
import os
import uuid
from pathlib import Path

import dotenv
import openai
import requests

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

# Загружаем переменные окружения из файла .env
if not ENV_PATH.exists():
    raise FileNotFoundError(
        f"Файл .env не найден ({ENV_PATH}). Убедитесь, что он существует в корневой директории проекта."
    )

dotenv.load_dotenv(ENV_PATH)

# Настройки OpenAI-совместимого API (по умолчанию — OpenCode Go)
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://opencode.ai/inference/go/openai/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY") or os.getenv("AI_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-v4.1-flash")

if not LLM_API_KEY:
    raise KeyError(
        "Переменная окружения AI_API_KEY (или LLM_API_KEY) не найдена в файле .env. Проверьте его содержимое."
    )


class LLMService:
    """
    Параметры:
    sys_prompt - системный промпт для указания роли ассистента
    use_data - имя файла для включения полезной информации в системный промпт
    """
    def __init__(self, prompt_file):
        """
        Инициализация сервиса LLM.

        Аргументы:
            prompt_file (str): Путь к файлу с системным промптом для LLM
                (относительно директории проекта или абсолютный).
        """
        # Читаем системный промпт из файла и сохраняем в атрибут sys_prompt
        prompt_path = Path(prompt_file)
        if not prompt_path.is_absolute():
            prompt_path = BASE_DIR / prompt_path
        with open(prompt_path, encoding='utf-8') as f:
            self.sys_prompt = f.read()

        try:
            # Создаём клиента OpenAI с ключом и базовым URL OpenAI-совместимого API
            self.client = openai.OpenAI(
                api_key=LLM_API_KEY,
                base_url=LLM_BASE_URL,
                # OpenCode Go требует идентификатор сессии в заголовке запроса
                default_headers={"x-opencode-session": str(uuid.uuid4())},
            )
            self.model = LLM_MODEL

        except Exception as e:
            logger.error(f"Ошибка при авторизации модели. Проверьте настройки аккаунта и область действия ключа API. {str(e)}")
            raise

    def chat(self, message, history):
        # Берем последние два сообщения из истории, чтобы не перегружать запрос
        messages = [
            {"role": "system", "content": self.sys_prompt}
        ] + history[-4:] + [{"role": "user", "content": message}]
        logger.debug(f"Messages: {messages}")
        try:
            # Обращаемся к API
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.3,
                max_tokens=1500,
            )
            logger.debug(f"Response: {response}")
            content = response.choices[0].message.content
            if not content:
                return "Не удалось получить ответ модели."
            # Возвращаем ответ
            return content.strip()

        except Exception as e:
            logger.error(f"Ошибка LLM: {str(e)}")
            return f"Произошла ошибка: {str(e)}"


class OllamaService:
    """
    Сервис для взаимодействия с локальным Ollama API.
    """
    def __init__(self, prompt_file, base_url="http://localhost:11434", model="gemma3:1b"):
        """
        Аргументы:
            prompt_file (str): Путь к файлу с системным промптом.
            base_url (str): URL Ollama API.
            model (str): Название модели Ollama.
        """
        prompt_path = Path(prompt_file)
        if not prompt_path.is_absolute():
            prompt_path = BASE_DIR / prompt_path
        with open(prompt_path, encoding='utf-8') as f:
            self.sys_prompt = f.read()
        self.base_url = base_url
        self.model = model

    def chat(self, message, history):
        """
        Отправляет сообщение в Ollama и получает ответ.

        Аргументы:
            message (str): Сообщение пользователя.
            history (list): История сообщений (список dict с ключами 'role' и 'content').

        Возвращает:
            str: Ответ Ollama.
        """
        # Формируем сообщения для Ollama (system prompt + история + новое сообщение)
        messages = [{"role": "system", "content": self.sys_prompt}] + history[-4:] + [{"role": "user", "content": message}]
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False
        }
        try:
            response = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=60)
            response.raise_for_status()
            data = response.json()
            return data["message"]["content"]
        except Exception as e:
            logger.error(f"Ollama error: {str(e)}")
            return f"Ошибка Ollama: {str(e)}"


llm_1 = LLMService('prompts/prompt_1.txt')


def chat_with_llm(user_message, history):
    """
    Чат с использованием сервиса LLM.
    К переменной history добавляется сообщение пользователя и ответ LLM.
    Аргументы:
        user_message (str): Сообщение пользователя.
        history (list): История сообщений.
    Возвращает:
        str: Ответ LLM.
    """
    llm_response = llm_1.chat(user_message, history)
    history.append({"role": "user", "content": user_message})  # добавляем сообщение пользователя в историю
    history.append({"role": "assistant", "content": llm_response})
    return llm_response
