import os
import sys
import unicodedata
from typing import List, Optional


_TEXT_REPLACEMENTS = {
    "\ufeff": "",
    "\u00a0": " ",
    "\u200b": "",
    "\u2013": "-",
    "\u2014": "-",
    "\u2015": "-",
    "\u2212": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2026": "...",
    "â€”": "-",
    "â€“": "-",
    "â€˜": "'",
    "â€™": "'",
    "â€œ": '"',
    "â€\x9d": '"',
    "â€¦": "...",
    "éˆ¥?": "-",
    "鈥?": "-",
    "鈥�": "-",
    "ï»¿": "",
}


def normalize_text_for_log(value):
    """Repair common mojibake and fold fragile punctuation to stable forms."""
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)

    text = value.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFKC", text)
    for src, dst in _TEXT_REPLACEMENTS.items():
        text = text.replace(src, dst)
    return text


def configure_utf8_stdio():
    """Best-effort UTF-8 setup for Windows consoles and redirected streams."""
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.kernel32.SetConsoleCP(65001)
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        except Exception:
            pass

    for stream_name in ("stdin", "stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is None or not hasattr(stream, "reconfigure"):
            continue
        try:
            if stream_name == "stdin":
                stream.reconfigure(encoding="utf-8", errors="replace")
            else:
                stream.reconfigure(encoding="utf-8", errors="backslashreplace")
        except Exception:
            pass


class AttributedDict(dict):
    """
    A dict class whose keys are automatically set as attributes of the class.
    Serializable to JSON.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def __setattr__(self, key, value):
        self[key] = value

    def __getattr__(self, key):
        if key in self:
            return self[key]
        raise AttributeError

    def __delattr__(self, key):
        del self[key]

    # check whether the key is string when adding the key
    def __setitem__(self, key, value):
        if not isinstance(key, str):
            raise ValueError("The key must be a string")
        super().__setitem__(key, value)

    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self[key] = value


def extract_message_text(message) -> str:
    content = message.content[0] if isinstance(message.content, (list, tuple)) else message.content
    return normalize_text_for_log(str(content or "").replace("<EOS>", "").strip())


def build_public_conversation_lines(observation) -> List[str]:
    lines: List[str] = []
    for message in observation or []:
        if getattr(message, "visible_to", "all") != "all":
            continue
        speaker = normalize_text_for_log(str(getattr(message, "agent_name", "") or "").strip() or "Unknown")
        content = extract_message_text(message)
        if not content:
            continue
        lines.append(f"{speaker}: {content}")
    return lines


def build_wolf_private_coordination_payload(
    observation,
    agent_name: str,
    role: str,
    system_name: str = "System",
) -> Optional[dict]:
    if str(role or "").strip().lower() != "werewolf":
        return None

    private_lines: List[str] = []
    moderator_lines: List[str] = []
    team_lines: List[str] = []

    for message in observation or []:
        visible_to = getattr(message, "visible_to", "all")
        if visible_to == "all":
            continue
        if isinstance(visible_to, (list, tuple, set)) and agent_name not in visible_to:
            continue
        speaker = normalize_text_for_log(str(getattr(message, "agent_name", "") or "").strip() or "Unknown")
        content = extract_message_text(message)
        if not content:
            continue
        rendered = f"{speaker}: {content}"
        private_lines.append(rendered)
        if speaker == system_name:
            moderator_lines.append(rendered)
        else:
            team_lines.append(rendered)

    if not private_lines:
        return None

    return {
        "private_messages": private_lines,
        "moderator_messages": moderator_lines,
        "team_messages": team_lines,
    }
