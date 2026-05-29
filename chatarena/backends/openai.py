from typing import Any, List
import json
import logging
import os
import re
import sys
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import SSLError as RequestsSSLError
from tenacity import retry, stop_after_attempt, wait_random_exponential
from urllib3.util.retry import Retry

from .base import IntelligenceBackend
from ..message import Message


def _load_project_env():
    """Load key=value pairs from the repo .env and prefer them over inherited env vars."""
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if not env_path.exists():
        return

    try:
        from dotenv import load_dotenv  # type: ignore
    except ImportError:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("\"'")
            if key:
                os.environ[key] = value
    else:
        load_dotenv(env_path, override=True)


def _normalize_api_base_url(url: str):
    if not url:
        return None
    normalized = url.strip().strip("\"'")
    if normalized.endswith("/chat/completions"):
        normalized = normalized[: -len("/chat/completions")]
    return normalized.rstrip("/")


def _decode_json_response(response: requests.Response):
    """Decode OpenAI-compatible JSON conservatively across imperfect gateways."""
    raw_bytes = response.content or b""
    attempted = set()
    for encoding in ("utf-8", "utf-8-sig", response.encoding, response.apparent_encoding):
        if not encoding:
            continue
        normalized = str(encoding).strip().lower()
        if not normalized or normalized in attempted:
            continue
        attempted.add(normalized)
        try:
            raw_text = raw_bytes.decode(normalized)
            return json.loads(raw_text), raw_text
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    raw_text = response.text
    return json.loads(raw_text), raw_text


_load_project_env()
_OPENAI_API_KEY = os.environ.get("API_KEY")
_OPENAI_API_BASE_URL = _normalize_api_base_url(os.environ.get("API_BASE_URL"))
_OPENAI_MODEL = os.environ.get("MODEL")
_OPENAI_CHAT_COMPLETIONS_URL = (
    _OPENAI_API_BASE_URL.rstrip("/") + "/chat/completions"
    if _OPENAI_API_BASE_URL
    else None
)


try:
    import openai
except ImportError:
    is_openai_available = False
    logging.warning("openai package is not installed")
else:
    openai.api_key = _OPENAI_API_KEY
    if _OPENAI_API_BASE_URL:
        openai.api_base = _OPENAI_API_BASE_URL.rstrip("/")
    if openai.api_key is None:
        logging.warning("OpenAI API key is not set. Configure API_KEY.")
        is_openai_available = False
    else:
        is_openai_available = True


DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 256
DEFAULT_MODEL = "gpt-5.1-2025-11-13"
DEFAULT_RETRY_ATTEMPTS = int(os.environ.get("OPENAI_HTTP_RETRY_ATTEMPTS", "3"))
DEFAULT_RETRY_WAIT_MIN_SECONDS = float(os.environ.get("OPENAI_HTTP_RETRY_WAIT_MIN_SECONDS", "5"))
DEFAULT_RETRY_WAIT_MAX_SECONDS = float(os.environ.get("OPENAI_HTTP_RETRY_WAIT_MAX_SECONDS", "15"))
DEFAULT_CONNECT_TIMEOUT_SECONDS = float(os.environ.get("OPENAI_HTTP_CONNECT_TIMEOUT_SECONDS", "30"))
DEFAULT_READ_TIMEOUT_SECONDS = float(os.environ.get("OPENAI_HTTP_READ_TIMEOUT_SECONDS", "180"))
DEFAULT_SESSION_POOL_CONNECTIONS = int(os.environ.get("OPENAI_HTTP_POOL_CONNECTIONS", "8"))
DEFAULT_SESSION_POOL_MAXSIZE = int(os.environ.get("OPENAI_HTTP_POOL_MAXSIZE", "16"))
DEFAULT_TRANSPORT_RETRY_TOTAL = int(os.environ.get("OPENAI_HTTP_TRANSPORT_RETRY_TOTAL", "2"))
DEFAULT_TRANSPORT_RETRY_BACKOFF_SECONDS = float(os.environ.get("OPENAI_HTTP_TRANSPORT_RETRY_BACKOFF_SECONDS", "1.0"))
DEFAULT_TRANSPORT_RETRY_STATUS_FORCELIST = tuple(
    int(item.strip())
    for item in os.environ.get("OPENAI_HTTP_TRANSPORT_RETRY_STATUS_FORCELIST", "429,500,502,503,504").split(",")
    if item.strip()
)

STOP = ("<EOS>", "[EOS]", "(EOS)")
END_OF_MESSAGE = "<EOS>"


class OpenAIChat(IntelligenceBackend):
    """
    Thin OpenAI backend.
    Agent-side modules own reasoning / prompt orchestration; the backend only sends
    chat-completion requests and provides a few text-cleaning helpers.
    """

    stateful = False
    type_name = "openai-chat"

    @staticmethod
    def _build_http_session() -> requests.Session:
        session = requests.Session()
        retry = Retry(
            total=DEFAULT_TRANSPORT_RETRY_TOTAL,
            connect=DEFAULT_TRANSPORT_RETRY_TOTAL,
            read=DEFAULT_TRANSPORT_RETRY_TOTAL,
            status=DEFAULT_TRANSPORT_RETRY_TOTAL,
            backoff_factor=DEFAULT_TRANSPORT_RETRY_BACKOFF_SECONDS,
            allowed_methods=frozenset({"POST"}),
            status_forcelist=DEFAULT_TRANSPORT_RETRY_STATUS_FORCELIST,
            raise_on_status=False,
            respect_retry_after_header=True,
        )
        adapter = HTTPAdapter(
            max_retries=retry,
            pool_connections=DEFAULT_SESSION_POOL_CONNECTIONS,
            pool_maxsize=DEFAULT_SESSION_POOL_MAXSIZE,
        )
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        return session

    def __init__(
        self,
        args,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        model: str = None,
        **kwargs,
    ):
        if not args or (args and not args.use_api_server):
            assert is_openai_available, "openai package is not installed or the API key is not set"
        super().__init__(args, temperature=temperature, max_tokens=max_tokens, model=model, **kwargs)
        self.client = None
        if is_openai_available and hasattr(openai, "OpenAI"):
            client_kwargs = {"api_key": _OPENAI_API_KEY}
            if _OPENAI_API_BASE_URL:
                client_kwargs["base_url"] = _OPENAI_API_BASE_URL.rstrip("/")
            self.client = openai.OpenAI(**client_kwargs)

        self.temperature = args.temperature if args else temperature
        self.max_tokens = args.max_tokens if args else max_tokens
        self.model = model or _OPENAI_MODEL or DEFAULT_MODEL
        self.http_session = self._build_http_session()

    @staticmethod
    def _message_content(message):
        return message.content[0] if isinstance(message.content, (list, tuple)) else message.content

    @staticmethod
    def _strip_response_prefix(text: str) -> str:
        return re.sub(r"^\s*(\[)?[a-zA-Z0-9\s]*(\])?:\s*", "", text or "")

    @staticmethod
    def _strip_end_token(text: str) -> str:
        return re.sub(rf"{END_OF_MESSAGE}$", "", text or "").strip()

    @classmethod
    def _clean_response(cls, text: str) -> str:
        return cls._strip_end_token(cls._strip_response_prefix(text))

    @staticmethod
    def _repair_score(text: str) -> int:
        """Higher score means the text looks more like intended readable output."""
        if not text:
            return 0
        suspicious_chars = (
            "\u00c3",
            "\u00c2",
            "\u00e2",
            "\u00e5",
            "\u00e6",
            "\u00e7",
            "\u00e8",
            "\u00e9",
            "\u00ef",
            "\u00f0",
            "\u20ac",
            "\u2122",
            "\u0153",
            "\u0161",
            "\u0178",
        )
        preferred_punct = ".,!?;:'\"()[]{}-_/\\@#%&*+=<>`~ \n\r\t，。！？；：、“”‘’（）【】《》"
        cjk_count = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        ascii_word_count = sum(1 for ch in text if ch.isascii() and (ch.isalpha() or ch.isdigit()))
        punct_count = sum(1 for ch in text if ch in preferred_punct)
        suspicious_count = sum(text.count(ch) for ch in suspicious_chars)
        replacement_count = text.count("\ufffd")
        return cjk_count * 4 + ascii_word_count + punct_count * 2 - suspicious_count * 3 - replacement_count * 6

    @staticmethod
    def _looks_like_mojibake(text: str) -> bool:
        if not text:
            return False
        markers = (
            "Ã",
            "Â",
            "â€™",
            "â€œ",
            "â€",
            "â€”",
            "â€“",
            "æ",
            "å",
            "ç",
            "è",
            "é",
            "ï",
            "�",
        )
        return any(marker in text for marker in markers)

    @classmethod
    def _repair_mojibake(cls, text: str) -> str:
        """Repair UTF-8 text that was decoded as cp1252/latin-1, including multi-pass cases."""
        if not text:
            return text
        if not cls._looks_like_mojibake(text):
            return text
        candidates = [text]
        frontier = [text]
        seen = {text}
        for _ in range(2):
            next_frontier = []
            for current in frontier:
                for encoding in ("cp1252", "latin-1"):
                    try:
                        repaired = current.encode(encoding).decode("utf-8")
                    except (UnicodeEncodeError, UnicodeDecodeError):
                        continue
                    if repaired not in seen:
                        seen.add(repaired)
                        candidates.append(repaired)
                        next_frontier.append(repaired)
            frontier = next_frontier
            if not frontier:
                break
        original_score = cls._repair_score(text)
        best = max(candidates, key=cls._repair_score)
        return best if cls._repair_score(best) >= original_score + 2 else text

    @staticmethod
    def _maybe_fix_mojibake(text: str) -> str:
        """Repair common UTF-8 text that was accidentally decoded as Latin-1/CP1252."""
        if not text:
            return text
        has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in text)
        if has_cjk or not OpenAIChat._looks_like_mojibake(text):
            return text
        try:
            repaired = text.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return text
        return repaired if repaired != text else text

    @staticmethod
    def _coerce_text_content(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            chunks = []
            for item in content:
                if isinstance(item, str):
                    chunks.append(item)
                elif isinstance(item, dict):
                    text = item.get("text") or item.get("content") or ""
                    if isinstance(text, list):
                        text = " ".join(str(x) for x in text if x)
                    chunks.append(str(text))
                else:
                    chunks.append(str(item))
            return "\n".join(chunk for chunk in chunks if chunk).strip()
        if isinstance(content, dict):
            text = content.get("text") or content.get("content") or ""
            if isinstance(text, list):
                return " ".join(str(x) for x in text if x).strip()
            return str(text).strip()
        return str(content)

    def _history_to_messages(
        self,
        agent_name: str,
        role_desc: str,
        history_messages: List[Message],
        global_prompt: str = None,
        request_msg: Message = None,
    ):
        messages = []
        if global_prompt:
            messages.append({"role": "system", "content": global_prompt})
        if role_desc:
            messages.append({"role": "system", "content": role_desc})

        for msg in history_messages or []:
            content = self._message_content(msg)
            role = "assistant" if msg.agent_name == agent_name else "user"
            messages.append({"role": role, "content": f"{msg.agent_name}: {content}{END_OF_MESSAGE}"})

        if request_msg:
            messages.append({"role": "system", "content": self._message_content(request_msg)})
        return messages

    @retry(
        stop=stop_after_attempt(DEFAULT_RETRY_ATTEMPTS),
        wait=wait_random_exponential(
            min=DEFAULT_RETRY_WAIT_MIN_SECONDS,
            max=DEFAULT_RETRY_WAIT_MAX_SECONDS,
        ),
        reraise=True,
    )
    def _get_response(self, messages, method, max_tokens=None, T=None):
        max_toks = self.max_tokens if max_tokens is None else max_tokens
        temperature = self.temperature if T is None else T
        print(f"  Temperature: {temperature}, Max_tokens: {max_toks}", file=sys.stderr)
        print(f"  Model: {self.model}, Message count: {len(messages or [])}", file=sys.stderr)

        if method == 0:
            if self.client is not None:
                try:
                    completion = self.client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_toks,
                        stop=list(STOP),
                        timeout=180,
                    )
                    response = self._coerce_text_content(completion.choices[0].message.content)
                except Exception:
                    logging.exception("OpenAI SDK request failed: model=%s", self.model)
                    raise
            else:
                try:
                    completion = openai.ChatCompletion.create(
                        model=self.model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_toks,
                        stop=STOP,
                        request_timeout=180,
                    )
                    response = self._coerce_text_content(completion.choices[0]["message"]["content"])
                except Exception:
                    logging.exception("Legacy OpenAI SDK request failed: model=%s", self.model)
                    raise
        else:
            url = _OPENAI_CHAT_COMPLETIONS_URL
            if not url:
                raise ValueError("API server mode requires API_BASE_URL.")
            headers = {"Content-Type": "application/json"}
            if _OPENAI_API_KEY:
                headers["Authorization"] = f"Bearer {_OPENAI_API_KEY}"
            payload = json.dumps(
                {
                    "model": self.model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_toks,
                    "stop": STOP,
                },
                ensure_ascii=False,
            )
            print(f"  HTTP POST: {url}", file=sys.stderr)
            try:
                completion = self.http_session.post(
                    url=url,
                    data=payload,
                    headers=headers,
                    timeout=(DEFAULT_CONNECT_TIMEOUT_SECONDS, DEFAULT_READ_TIMEOUT_SECONDS),
                )
                print(f"  HTTP status: {completion.status_code}", file=sys.stderr)
                print(
                    "  HTTP response meta: "
                    f"content-type={completion.headers.get('Content-Type')} "
                    f"encoding={completion.encoding} "
                    f"apparent={completion.apparent_encoding}",
                    file=sys.stderr,
                )
                completion.raise_for_status()
                body, raw_text = _decode_json_response(completion)
                print(f"  HTTP body chars: {len(raw_text)}", file=sys.stderr)
                response = self._coerce_text_content(body["choices"][0]["message"]["content"])
            except requests.Timeout:
                logging.exception("OpenAIChat HTTP timeout: url=%s", url)
                raise
            except (RequestsSSLError, RequestsConnectionError):
                logging.exception("OpenAIChat transport error: url=%s model=%s", url, self.model)
                self.http_session.close()
                self.http_session = self._build_http_session()
                raise
            except requests.HTTPError:
                body = ""
                try:
                    body = completion.text[:500]
                except Exception:
                    body = "<unavailable>"
                logging.exception("OpenAIChat HTTP error: url=%s body=%s", url, body)
                raise
            except UnicodeDecodeError:
                body = completion.content[:500]
                logging.exception("OpenAIChat HTTP decode error: url=%s raw=%s", url, body)
                raise
            except json.JSONDecodeError:
                body = completion.text[:500]
                logging.exception("OpenAIChat HTTP JSON decode error: url=%s body=%s", url, body)
                raise
            except Exception:
                logging.exception("OpenAIChat HTTP request failed: url=%s", url)
                raise

        cleaned = self._repair_mojibake((response or "").strip())
        print(f"  Response chars: {len(cleaned)}", file=sys.stderr)
        return cleaned

    def complete(self, messages, max_tokens=None, temperature=None, *args, **kwargs) -> str:
        conn_method = kwargs.pop("method", None)
        if conn_method is None:
            arg = kwargs.pop("arg", None)
            conn_method = getattr(arg, "use_api_server", 0) if arg else 0
        response = self._get_response(messages, conn_method, max_tokens=max_tokens, T=temperature)
        return self._clean_response(response)

    def query(
        self,
        agent_name: str,
        role_desc: str,
        history_messages: List[Message],
        global_prompt: str = None,
        request_msg: Message = None,
        *args,
        **kwargs,
    ) -> str:
        messages = self._history_to_messages(
            agent_name=agent_name,
            role_desc=role_desc,
            history_messages=history_messages,
            global_prompt=global_prompt,
            request_msg=request_msg,
        )
        arg = kwargs.get("arg") if "arg" in kwargs else (args[0] if args else None)
        return self.complete(messages, arg=arg)

    def extract_text(self, s):
        s = self._repair_mojibake(s)
        patterns = [
            r': "(.+?)"',
            r"content: (.+)",
            r"content:\n(.+)",
            r"content:\n\n(.+)",
            r"content: \n(.+)",
            r"night: (.+)",
            r"night:\n(.+)",
            r"night:\n\n(.+)",
            r"night: \n(.+)",
            r"daytime: (.+)",
            r"daytime:\n(.+)",
            r"daytime:\n\n(.+)",
            r"daytime: \n(.+)",
            r'"(.+)"',
            r'"(.+)',
        ]

        for pattern in patterns:
            match = re.search(pattern, s)
            if match:
                return self._repair_mojibake(match.group(1))
        return self._repair_mojibake(s)
