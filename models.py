import os
import uuid
from pathlib import Path

from flask_sqlalchemy import SQLAlchemy
import openai
import dotenv
import logging

# Настройка логгирования
logging.basicConfig(level=logging.ERROR, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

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
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-v4.1-flash")

if not LLM_API_KEY:
    raise KeyError(
        "Переменная окружения LLM_API_KEY не найдена в файле .env. Проверьте его содержимое."
    )


# Инициализируем SQLAlchemy для работы с базой данных через Flask
db = SQLAlchemy()


class ChatHistory(db.Model):
    """
    Модель SQLAlchemy для хранения истории общения пользователя с LLM.

    Атрибуты:
        id (int): Уникальный идентификатор записи.
        user_message (str): Сообщение пользователя.
        llm_reply (str): Ответ языковой модели.
        timestamp (datetime): Время создания записи.
    """
    id = db.Column(db.Integer, primary_key=True)  # Уникальный идентификатор
    user_message = db.Column(db.Text, nullable=False)  # Текст сообщения пользователя
    llm_reply = db.Column(db.Text, nullable=False)  # Ответ модели
    timestamp = db.Column(db.DateTime, server_default=db.func.now())  # Временная метка создания записи


class LLMService:
    """
    Класс для взаимодействия с внешней языковой моделью через OpenAI-совместимый API
    (OpenCode Go, OpenAI, OpenRouter, Ollama и др.).

    Атрибуты:
        sys_prompt (str): Системный промпт для LLM.
        client: Клиент OpenAI для обращения к API.
        model (str): Идентификатор используемой LLM модели.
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

    def chat(self, message):
        """
        Отправляет сообщение к языковой модели и возвращает её ответ.

        Аргументы:
            message (str): Сообщение пользователя.

        Возвращает:
            str: Ответ языковой модели или сообщение об ошибке.
        """
        try:
            # Выполняем запрос к API языковой модели
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.sys_prompt},
                    {"role": "user", "content": message},
                ],
                temperature=1.0,      # Параметр креативности
                max_tokens=2048,      # Максимальная длина ответа
            )

            content = response.choices[0].message.content
            if not content:
                raise ValueError("Модель вернула пустой ответ")

            # Возвращаем текст ответа модели
            return content.strip()

        except Exception as e:
            # В случае ошибки возвращаем её описание
            logger.error(f"Произошла ошибка: {str(e)}")
            return f"Произошла ошибка: {str(e)}"


llm_1 = LLMService('prompts/prompt_1.txt')


def chat_with_llm(user_message):
    """
    Чат с использованием сервиса LLM.

    Аргументы:
        user_message (str): Сообщение пользователя.

    Возвращает:
        str: Ответ LLM.
    """
    response = llm_1.chat(user_message)
    return response
