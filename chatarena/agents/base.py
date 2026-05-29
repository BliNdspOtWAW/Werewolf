from abc import ABC, abstractmethod
from dataclasses import dataclass
import os
import threading
from typing import List, Optional
import uuid

from ..backends import IntelligenceBackend
from ..config import Configurable
from ..message import Message, MessagePool, QuestionPool
from ..utils import normalize_text_for_log


SIGNAL_END_OF_CONVERSATION = f"<<<<<<END_OF_CONVERSATION>>>>>>{uuid.uuid4()}"


@dataclass
class AgentContext:
    arg: object
    agent_name: str
    role_desc: str
    global_prompt: str
    backend: IntelligenceBackend
    query_module: "QueryModule"
    observation: List[Message]
    msgs: MessagePool
    ques: Optional[QuestionPool]
    turns: int
    day_night: str
    role: str
    alives: List[str]
    query_state: object = None
    log_handle: object = None

    @property
    def state(self) -> tuple:
        return (self.turns, self.day_night, self.role, self.alives)


class AgentLogger:
    _log_lock = threading.Lock()

    @staticmethod
    def open_log_handle(arg, agent_name: str):
        if not arg:
            return None
        log_stem = getattr(arg, "log_file_stem", None) or str(arg.current_game_number)
        file_handle = open(os.path.join(arg.logs_path_to, log_stem + ".md"), "a", encoding="utf-8")
        with AgentLogger._log_lock:
            file_handle.write(f"**{normalize_text_for_log(agent_name)}**:  \n")
            file_handle.flush()
        return file_handle

    @staticmethod
    def write_log(file_handle, label: str, content: str, trailing_blank_line: bool = False):
        if not file_handle:
            return
        safe_label = normalize_text_for_log(label)
        safe_content = normalize_text_for_log(content)
        with AgentLogger._log_lock:
            if "\n" in safe_content:
                file_handle.write(f"- **{safe_label}**:\n{safe_content}")
                if not safe_content.endswith("\n"):
                    file_handle.write("\n")
                if trailing_blank_line:
                    file_handle.write("\n")
                file_handle.flush()
                return
            suffix = "  \n\n" if trailing_blank_line else "  \n"
            file_handle.write(f"- **{safe_label}**: {safe_content}{suffix}")
            file_handle.flush()

    @staticmethod
    def format_log_entry(label: str, content: str, trailing_blank_line: bool = False) -> str:
        safe_label = normalize_text_for_log(label)
        safe_content = normalize_text_for_log(content)
        if "\n" in safe_content:
            block = f"- **{safe_label}**:\n{safe_content}"
            if not safe_content.endswith("\n"):
                block += "\n"
            if trailing_blank_line:
                block += "\n"
            return block
        suffix = "  \n\n" if trailing_blank_line else "  \n"
        return f"- **{safe_label}**: {safe_content}{suffix}"

    @staticmethod
    def write_block(file_handle, block: str):
        if not file_handle or not block:
            return
        safe_block = normalize_text_for_log(block)
        with AgentLogger._log_lock:
            file_handle.write(safe_block)
            file_handle.flush()

    @staticmethod
    def write_agent_block(arg, agent_name: str, block: str):
        if not arg or not block:
            return
        log_stem = getattr(arg, "log_file_stem", None) or str(arg.current_game_number)
        path = os.path.join(arg.logs_path_to, log_stem + ".md")
        safe_agent = normalize_text_for_log(agent_name)
        safe_block = normalize_text_for_log(block)
        with AgentLogger._log_lock:
            with open(path, "a", encoding="utf-8") as file_handle:
                file_handle.write(f"**{safe_agent}**:  \n")
                file_handle.write(safe_block)
                file_handle.flush()


class QueryModule(ABC):
    @abstractmethod
    def run(self, context: AgentContext):
        raise NotImplementedError


class ObservationModule(ABC):
    @abstractmethod
    def build_context(
        self,
        arg,
        agent_name: str,
        role_desc: str,
        global_prompt: str,
        backend: IntelligenceBackend,
        query_module: QueryModule,
        observation: List[Message],
        msgs: MessagePool,
        ques: Optional[QuestionPool],
        state: tuple,
    ) -> AgentContext:
        raise NotImplementedError


class BeliefModule(ABC):
    @abstractmethod
    def update(self, context: AgentContext):
        raise NotImplementedError

    def reset(self):
        pass


class WorldModelModule(ABC):
    @abstractmethod
    def update(self, context: AgentContext, belief_state):
        raise NotImplementedError

    def reset(self):
        pass


class ProbeModule(ABC):
    @abstractmethod
    def run(self, context: AgentContext, belief_state=None, world_state=None):
        raise NotImplementedError


class RewardModule(ABC):
    @abstractmethod
    def score(self, context: AgentContext, belief_state=None, world_state=None, probe_state=None):
        raise NotImplementedError


class ActionModule(ABC):
    @abstractmethod
    def act(
        self,
        context: AgentContext,
        query_state=None,
        belief_state=None,
        world_state=None,
        probe_state=None,
        reward_state=None,
    ) -> str:
        raise NotImplementedError


class ModularAgent(ABC):
    @abstractmethod
    def act(
        self,
        observation: List[Message],
        msgs: MessagePool,
        ques: Optional[QuestionPool],
        state: tuple = (0, "daytime", "", []),
    ) -> str:
        raise NotImplementedError

    @abstractmethod
    def reset(self):
        raise NotImplementedError


class Agent(Configurable):
    @abstractmethod
    def __init__(self, name: str, role_desc: str, global_prompt: str = None, *args, **kwargs):
        super().__init__(name=name, role_desc=role_desc, global_prompt=global_prompt, **kwargs)
        self.name = name
        self.role_desc = role_desc
        self.global_prompt = global_prompt
