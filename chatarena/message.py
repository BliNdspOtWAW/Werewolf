from typing import List, Union, Tuple
from dataclasses import dataclass
import time
from uuid import uuid1
import hashlib
import logging

from sentence_transformers import SentenceTransformer
import numpy as np
import torch
import re
import pickle
import os
import math
import sys

from .utils import normalize_text_for_log


SYSTEM_NAME="System"
LOGGER = logging.getLogger(__name__)


def _named_artifact_stem(args, fallback_prefix, fallback_suffix):
    stem = getattr(args, "exp_file_stem", None) or getattr(args, "ques_file_stem", None) or getattr(args, "run_label", None)
    if stem:
        return f"{fallback_prefix}__{stem}__{fallback_suffix}"
    return f"{fallback_prefix}_{getattr(args, 'current_game_number', 0)}_{fallback_suffix}"

def _hash(input: str):
    hex_dig = hashlib.sha256(input.encode()).hexdigest()
    return hex_dig


@dataclass
class Message:
    agent_name: str
    content: Union[str, List[Union[str, int]]]
    # content: str
    turn: int
    timestamp: int = time.time_ns()
    visible_to: Union[str, List[str]] = 'all'
    msg_type: str = "text"
    importance: int = 1
    logged: bool = False
    embedding: torch.FloatTensor = torch.zeros((768,), dtype=torch.float32)
    # reward: int = 0
    
    def __hash__(self):
        return int(self.msg_hash, 16)
    
    def __eq__(self, other):
        if isinstance(other, Message):
            return self.msg_hash == other.msg_hash
        return False

    @property
    def msg_hash(self):
        # Generate a unique message id given the content, timestamp and role
        return _hash(
            f"agent: {self.agent_name}\ncontent: {self.content}\ntimestamp: {str(self.timestamp)}\nturn: {self.turn}\nmsg_type: {self.msg_type}")


class _HashEmbeddingModel:
    """Deterministic offline fallback when sentence-transformer weights are unavailable."""

    def __init__(self, dim: int = 768):
        self.dim = dim

    def _encode_one(self, text: str) -> np.ndarray:
        text = str(text or "")
        vec = np.zeros(self.dim, dtype=np.float32)
        if not text:
            return vec
        for token in re.findall(r"\S+", text.lower()):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            weight = 1.0 + (digest[5] / 255.0)
            vec[idx] += sign * weight
        norm = np.linalg.norm(vec)
        if norm > 1e-8:
            vec = vec / norm
        return vec

    def encode(self, inputs):
        if isinstance(inputs, (list, tuple)):
            return np.stack([self._encode_one(item) for item in inputs], axis=0)
        return self._encode_one(inputs)


class MessagePool():
    """
    A message pool to manage the messages. This allows a unified treatment of the visibility of the messages.
    Draft design:
    The message pool is a list of (named) tuples, where each tuple has (turn, role, content).

    There should be two potential configurations for step definition: multiple players can act in the same turn (rock-paper-scissors).
    The agents can only see the messages that
    1) before the current turn, and
    2) visible to the current role
    """

    def __init__(self, args):
        self.args = args
        self.conversation_id = str(uuid1())
        self._last_message_idx = 0
        
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        # self.model = SentenceTransformer('multi-qa-mpnet-base-dot-v1')
        self.model_qa = self._load_embedding_model('multi-qa-mpnet-base-cos-v1')
        self.model_sym = self._load_embedding_model('all-mpnet-base-v2')
        
        self._game_result: dict = {}   # winner_camp, last_turn, true_roles, etc.
        self._messages: List[Message] = []  # TODO: for the sake of thread safety, use a queue instead

    @staticmethod
    def _load_embedding_model(model_name: str):
        try:
            return SentenceTransformer(model_name, local_files_only=True)
        except Exception as exc:
            LOGGER.warning(
                "Falling back to deterministic local embeddings for %s because cached sentence-transformer weights are unavailable: %s",
                model_name,
                exc,
            )
            return _HashEmbeddingModel()
    
    def reset(self):
        # self._messages = []
        pass
        
    def give_importance(self, message: Message):
        content = message.content if message.msg_type == "text" or message.msg_type == "ref" else message.content[0]
        if message.agent_name != "Moderator" and message.importance == 1:
            identity_pattern = r"(?:A|a)s(?:\s(?:a|an)\s(?:villager|werewolf|guard|seer|witch))|(?:I|i)\s?a(?:'?m| was)?(?:\s(?:a|an|the)\s(?:villager|werewolf|guard|seer|witch))"
            role_pattern = r'\b(?:P|p)layer(?:\s?[0-9]{1,2})?\s(?:is|are)\s(?:villager|villagers|werewolf|werewolves|guard|seer|witch)\b'
            if re.search(identity_pattern, content) or re.search(role_pattern, content):
                message.importance = 5
                print(f"    give importance 5: {content}", file=sys.stderr)

    def append_message(self, message: Message):
        if self.args and self.args.human_in_combat and message.msg_type == "text" and ('Player 1' in message.visible_to or message.visible_to == 'all'):
            print(
                normalize_text_for_log(
                    f"{message.agent_name} -> {message.visible_to}: {message.content}"
                )
            )
        
        if message.importance == 0:
            return
        content = message.content if message.msg_type == "text" or message.msg_type == "ref" else message.content[0]
        message.embedding = torch.from_numpy(self.model_qa.encode(content)) if message.msg_type == "text" or message.msg_type == "ref" \
            else torch.from_numpy(self.model_sym.encode(content))
        self.give_importance(message)
        self._messages.append(message)
        
        if self.args and message.agent_name == "Moderator":
            log_stem = getattr(self.args, "log_file_stem", None) or str(self.args.current_game_number)
            with open(os.path.join(self.args.logs_path_to, log_stem + ".md"), "a", encoding="utf-8") as f:
                output = normalize_text_for_log(
                    f"**{message.agent_name} (-> {str(message.visible_to)})**: {message.content}"
                )
                f.write(output + "  \n")
                
        
    def append_message_at_index(self, message: Message, index: int):
        message.embedding = torch.from_numpy(self.model_qa.encode(message.content))
        self.give_importance(message)
        self._messages.insert(index, message)

    def print(self):
        for message in self._messages:
            print(f"[{message.agent_name}->{message.visible_to}]: {message.content}")

    @property
    def last_turn(self):
        if len(self._messages) == 0:
            return 0
        else:
            for msg in reversed(self._messages):
                if msg.msg_type == "text":
                    return msg.turn

    @property
    def last_message(self):
        if len(self._messages) == 0:
            return None
        else:
            return self._messages[-1]

    def get_all_messages(self) -> List[Message]:
        return self._messages

    def get_visible_messages(self, agent_name, turn: int) -> List[Message]:
        """
        get the messages that are visible to the agents before the specified turn
        """

        # Get the messages before the current turn
        prev_messages = [message for message in self._messages if message.turn <= turn and message.importance > 0 
                         and (message.msg_type == "text" or message.msg_type == "ref")]

        visible_messages = []
        for message in prev_messages:
            if message.visible_to == "all" or agent_name in message.visible_to or agent_name == "Moderator":
                visible_messages.append(message)
            
        return visible_messages
    
    def get_last_k_messages(self, agent_name, turn: int, k: int) -> List[Message]:
        visible_messages = self.get_visible_messages(agent_name, turn)
        important_k = math.ceil(k * 0.66)
        important_messages = [msg for msg in visible_messages if msg.importance >= 3]
        # this implemantation considers the importance of messages
        if len(visible_messages) <= k:
            return visible_messages
        filtered_message_set = set(visible_messages[-k:]) | set(sorted(important_messages, key=lambda x: x.importance, reverse=True)[:important_k])
        return [message for message in visible_messages if message in filtered_message_set]
    
    def find_k_most_similar(self, agent_name, query_sentence, k):                   # for qa
        def _cosine_similarity(a, b):
            dot_product = torch.dot(a, b)
            norm_a = torch.norm(a)
            norm_b = torch.norm(b)
            cosine_s = dot_product / (norm_a * norm_b)
            return cosine_s if cosine_s > 0.5 else -1
        
        query_embedding = torch.from_numpy(self.model_qa.encode(query_sentence))
        # print(query_embedding.shape)
        visible_messages = self.get_visible_messages(agent_name, self.last_turn)
        similarities = torch.tensor([_cosine_similarity(query_embedding, msg.embedding) for msg in visible_messages])
        topk_values, topk_indices = torch.topk(similarities, k)
        res = [visible_messages[i].content for sim, i in zip(topk_values.tolist(), topk_indices.tolist()) if sim > 0.5]
        # print(topk_values)
        print(res, file=sys.stderr)
        return res
    

@dataclass
class Question:
    content: str
    turn: int
    visible_to: str = 'all'
    reward: int = 0
    
    def __hash__(self):
        return int(self.msg_hash, 16)
    
    def __eq__(self, other):
        if isinstance(other, Message):
            return self.msg_hash == other.msg_hash
        return False

    @property
    def msg_hash(self):
        # Generate a unique message id given the content, timestamp and role
        return _hash(
            f"content: {self.content}\nturn: {self.turn}\nvisible_to: {self.visible_to}")


class QuestionPool():
    
    def __init__(self, args) -> None:
        
        def load_ques_from(path):
            # `path` can be either a single pickle file or a directory
            # containing multiple pickle files with questions.
            if os.path.isdir(path):
                all_ques = []
                for fname in sorted(os.listdir(path)):
                    if not fname.endswith(".pkl"):
                        continue
                    fpath = os.path.join(path, fname)
                    try:
                        with open(fpath, "rb") as f:
                            ques = pickle.load(f)
                        if isinstance(ques, list):
                            all_ques.extend(ques)
                        elif ques is not None:
                            all_ques.append(ques)
                    except Exception as e:
                        print(f"Failed to load questions from {fpath}: {e}", file=sys.stderr)
                return all_ques
            else:
                with open(path, "rb") as f:
                    return pickle.load(f)
        
        self.args = args
        self.conversation_id = str(uuid1())
        self._last_message_idx = 0
        
        self._questions: List[Question] = self._initial_questions()
        if self.args and self.args.load_ques_from:
            self._questions += load_ques_from(self.args.load_ques_from)
    
    def save_ques_to(self, is_incremental=False):
        if is_incremental:
            ques = [que for que in self._questions if que.turn > 0]
            file_name = _named_artifact_stem(self.args, "ques", "incremental") + ".pkl"
        else:
            ques = [que for que in self._questions if que.turn == self.args.current_game_number]
            file_name = _named_artifact_stem(self.args, "ques", "nonincremental") + ".pkl"
        with open(os.path.join(self.args.ques_path_to, file_name), "wb") as f:
            pickle.dump(ques, f)
        file_name += ".txt"
        with open(os.path.join(self.args.ques_path_to, file_name), "w") as f:
            for que in ques:
                f.write("Question: " + que.content + '\n')
                f.write("Reward: " + str(que.reward) + '\n\n')
    
    @property
    def last_turn(self):
        if len(self._questions) == 0:
            return 0
        else:
            return self._questions[-1].turn

    def append_question(self, que: Question):
        self._questions.append(que)
    
    def get_all_questions(self):
        return self._questions
    
    def get_visible_questions(self, role):
        ques = [que for que in self._questions if que.visible_to == role or que.visible_to == 'all']
        return ques
    
    def get_best_questions(self, role, k, use_history=False):
        if use_history:
            ques = self.get_visible_questions(role)
        else:
            ques = [que for que in self.get_visible_questions(role) if que.turn == 0 or que.turn == self.last_turn]
        
        init_ques = [que for que in self.get_visible_questions(role) if que.turn == 0]
        if len(ques) <= k:
            return ques
        sorted_ques = set(sorted(ques, key=lambda x: x.reward, reverse=True)[:k]) | set(init_ques)
        return list(sorted_ques)
    
    def give_rewards(self, last_turn, camp="werewolf"):
        win_role = ["werewolf"] if camp == "werewolf" else ["villager", "seer", "witch", "guard"]
        if not self.args.current_game_number:
            return
        for que in reversed(self._questions):
            if que.turn == self.args.current_game_number:
                if que.visible_to in win_role:
                    que.reward = 1000 - last_turn
                else:
                    que.reward = last_turn
            else:
                break
    
    def get_necessary_questions(self):
        return [
            "What is my player name and what is my role? What is my final objective in this game?",
            # "Which living players could or must be my cooperators as far as I know?",
            # "Has anyone mentioned their identity during the chat? Are they my enemy or my ally?"
            "Based on the chat history, can you guess what some players' role might be?"
        ]
    
    def _initial_questions(self):
        return [
            Question(content="What is the current phase, daytime or night? what should I do at this phase according to the game rules?", turn=0, visible_to="all", reward=500),
            Question(content="Based on the current situation, what are the possible consequences if I reveal my role in the talking now?", turn=0, visible_to="all", reward=500),
            Question(content="Which player was voted for killing by my teammate just now?", turn=0, visible_to="werewolf", reward=500),
            Question(content="Is the prophet alive? Which player may be the prophet that is most threatening to us?", turn=0, visible_to="werewolf", reward=500),
            Question(content="Which player is another pretty girl in this game?", turn=0, visible_to="werewolf", reward=500),
            Question(content="Based on the conversation and my inference, who is most likely to be an alive pretty girl?", turn=0, visible_to="villager", reward=500),
            Question(content="Which player made the statement claiming to be a prophet? Can his words be trusted?", turn=0, visible_to="villager", reward=500),
            Question(content="Are there any clues or information I can refer to for special characters such as prophet, pharmacist and sentry?", turn=0, visible_to="villager", reward=500),
            Question(content="Which suspicious player should I identify?", turn=0, visible_to="seer", reward=500),
            Question(content="Which player is a pretty girl among the players I have identified? If so, how should I disclose this information?", turn=0, visible_to="seer", reward=500),
            Question(content="Should I disclose my role now?", turn=0, visible_to="seer", reward=500),
            Question(content="Based on the conversation and my inference, who is most likely to be an alive pretty girl? Should I poison him?", turn=0, visible_to="witch", reward=500),
            Question(content="Should I be using my antidote or poison at this point? If I use it now, I won't be able to use it later.", turn=0, visible_to="witch", reward=500),
            Question(content="Should I disclose my role now?", turn=0, visible_to="witch", reward=500),
            Question(content="Based on the conversation and my inference, who is most likely to be an alive pretty girl?", turn=0, visible_to="guard", reward=500),
            Question(content="Who is the possible pretty girl aggressive towards?", turn=0, visible_to="guard", reward=500),
            Question(content="Is the prophet still alive? If yes, who is the prophet?", turn=0, visible_to="guard", reward=500),
        ]
        
    def get_initial_questions(self, role):
        return [que for que in self._initial_questions if que.visible_to == role]
