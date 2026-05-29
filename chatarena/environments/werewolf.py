from typing import List, Dict, Union, Tuple
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import random
import re
import json
import logging
import sys

from .base import Environment, TimeStep
from ..message import Message, MessagePool, Question
from ..agent import SIGNAL_END_OF_CONVERSATION

logging.basicConfig(level=logging.DEBUG)


class Werewolf(Environment):
    type_name = "werewolf"

    def __init__(self, args, player_names: List[str], topic_codes: Dict[str, List[str]] = None, **kwargs):
        super().__init__(player_names=player_names, topic_codes=topic_codes, **kwargs)
        
        self.args = args
        self.message_pool = MessagePool(args)
        # QuestionPool is a deprecated mechanism in this codebase.
        # Keep the attribute for compatibility, but do not initialize it.
        self.question_pool = None

        if not args or (args and not args.role_config):
            with open("./role_config/7.json", "r", encoding="utf-8") as f:
                self._character_config = {k: v for k, v in json.load(f).items() if v != 0}
        else:
            with open(args.role_config, "r", encoding="utf-8") as f:
                self._character_config = {k: v for k, v in json.load(f).items() if v != 0}
        self._alive_list = self.player_names + ["pass"]
        expected_roles = [k for k, v in self._character_config.items() for _ in range(v)]
        n_players = len(self.player_names)
        if getattr(args, "roles_assignment", None) and len(expected_roles) == n_players:
            assignment = args.roles_assignment
            if isinstance(assignment, list):
                if len(assignment) != n_players:
                    raise ValueError(f"roles_assignment list length {len(assignment)} != players {n_players}")
                self._characters = [str(r).strip().lower() for r in assignment]
            else:
                # dict: {"Player 1": "werewolf", ...}
                self._characters = []
                for name in self.player_names:
                    r = assignment.get(name) or assignment.get(name.replace(" ", ""))
                    if r is None:
                        raise ValueError(f"roles_assignment missing role for {name}")
                    self._characters.append(str(r).strip().lower())
            # Validate multiset matches role config
            if Counter(self._characters) != Counter(expected_roles):
                raise ValueError(
                    f"roles_assignment counts do not match role_config: got {Counter(self._characters)}, expected {Counter(expected_roles)}"
                )
        else:
            self._characters = list(expected_roles)
            random.shuffle(self._characters)
        self._is_alive = [True for _ in range(len(self._characters))]
        self._identity_mapping = {              # {"werewolf":[2,3], "villager":[1]...}
            "werewolf": [],
            "villager": [],
            "guard": [],
            "witch": [],
            "seer": [],
            "hunter": [],
            "idiot": [],
            "thief": [],
            "cupid": [],
            "girl": [],
            "sheriff": [],
            "elder": [],
            "scapegoat": [],
            "piper": []
        }
        for i, x in enumerate(self._characters):
            self._identity_mapping[x].append(i)
        # Night order is fixed by role type, not by dict iteration order.
        self._night_order = []
        self._refresh_night_order()
        # Day order is rebuilt at each day start: random living starter, then seat order wraps.
        self._day_order = [i for i in range(len(self._characters))]

        self._current_turn = 0
        self._next_player_idx = 0
        self._current_phase = "night"           # night, daytime
        self._number_of_nights = 0
        self._initialized = False
        self._players_votes = None
        self._lives = 0
        self._number_of_rounds = 0
        self._guard_to = None
        self._witch_antidote = True
        self._witch_poison = True
        self._witch_antidote_to = None
        self._witch_poison_to = None
        self._current_first_alive = -1
        self._killed_list = []
        self._night_kill_list = []
        self._werewolf_kill_target = "pass"
        self._werewolf_target_resolution_reason = "not_resolved"
        self._werewolf_target_vote_counts = {}
        self._day_vote_records = []
        self._werewolf_max_discussion_rounds = 3
        self._reset_werewolf_night_state()
        self._werewolf_discussion_ready = set()

        # self.reset()  # To initialize the game

    def _print_infos(self):
        print(f"alive list: {self._alive_list}", file=sys.stderr)
        print(f"is alive: {self._is_alive}", file=sys.stderr)
        print(f"identity mapping: {str(self._identity_mapping)}", file=sys.stderr)
        print(f"night order: {self._night_order}", file=sys.stderr)
        print(f"day order: {self._day_order}", file=sys.stderr)

    def _refresh_night_order(self):
        """Rebuild the night turn order from currently alive roles in a fixed sequence."""
        self._night_order = []
        self._night_order.extend(self._identity_mapping["werewolf"])
        for role in ("seer", "witch", "guard"):
            self._night_order.extend(self._identity_mapping.get(role, []))

    def _refresh_day_order(self):
        """Pick a random living starter, then follow seat order cyclically for living players only."""
        alive_indices = [i for i, alive in enumerate(self._is_alive) if alive]
        if not alive_indices:
            self._day_order = []
            return

        starter = random.choice(alive_indices)
        n_players = len(self.player_names)
        order = []
        for offset in range(n_players):
            idx = (starter + offset) % n_players
            if self._is_alive[idx]:
                order.append(idx)
        self._day_order = order

    def get_next_player(self) -> str:
        """
            get the next player
        """
        if self._number_of_rounds == 9999:             # last statement
            return self.player_names[self._next_player_idx]

        if self._current_phase == "daytime":
            return self.player_names[self._day_order[self._next_player_idx]]
        elif self._current_phase == "night":
            return self.player_names[self._night_order[self._next_player_idx]]

    def reset(self):
        self.message_pool.reset()
        self._winner_camp = None  # set when game ends: "villager" or "werewolf"

        self._current_turn = 0
        self._next_player_idx = 0
        self._current_phase = "night"
        self._number_of_nights = 0
        self._lives = len(self._characters)
        self._players_votes = {name: 0 for name in self.player_names}
        self._players_votes["pass"] = 0
        self._guard_to = None
        self._witch_antidote_to = None
        self._witch_poison_to = None
        self._killed_list = []
        self._night_kill_list = []
        self._werewolf_kill_target = "pass"
        self._werewolf_target_resolution_reason = "not_resolved"
        self._werewolf_target_vote_counts = {}
        self._day_vote_records = []
        self._refresh_night_order()
        self._day_order = [i for i, alive in enumerate(self._is_alive) if alive]
        self._reset_werewolf_night_state()
        self._werewolf_discussion_ready = set()

        self._description = [str(len(v)) + ' ' + k + "(s), " for k, v in self._identity_mapping.items() if len(v) > 0]
        _list = list(self._description[-1])
        _list.pop()
        _list[-1] = '.'
        self._description[-1] = ''.join(_list)
        self._description = ''.join(self._description)

        self._print_infos()
        self._moderator_speak(f"Now the game starts! In this game, we have {self._description}")
        for i, player in enumerate(self.player_names):
            self._moderator_speak(f"You are {self._characters[i]}!", visible_to=player, importance=1)
        self._moderator_speak("It's dark, everyone close your eyes. I will talk with you/your team secretly at night.")
        werewolves = ', '.join([self.player_names[i] for i in self._identity_mapping["werewolf"]])
        print(f"wolves: {werewolves}", file=sys.stderr)
        print(f"alive list: {self._alive_list}", file=sys.stderr)
        self._moderator_speak(
            self._build_werewolf_opening_prompt(include_identity=True),
            visible_to=[self.player_names[i] for i in self._identity_mapping["werewolf"]],
            importance=5,
        )
        self._current_turn = 1

        self._initialized = True
        init_timestep = TimeStep(observation=self.get_observation(),
                                 reward=self.get_zero_rewards(),
                                 terminal=False)

        return init_timestep

    def print(self):
        self.message_pool.print()

    def get_observation(self, player_name=None) -> List[Message]:
        """
            get observation for the player
        """
        n_last = self.args.message_window if self.args and self.args.message_window else 10
        if player_name is None:
            return self.message_pool.get_all_messages()
        else:
            return self.message_pool.get_visible_messages(player_name, turn=self._current_turn)
            # return self.message_pool.get_last_k_messages(player_name, self._current_turn, n_last)

    def _moderator_speak(self, text: str, visible_to: Union[str, List[str]] = "all", importance = 1):
        """
            moderator say something
        """
        message = Message(agent_name="Moderator", content=text, turn=self._current_turn, visible_to=visible_to, importance=importance)
        self.message_pool.append_message(message)

    def _broadcast_public_belief_update(self, speaker_name: str):
        registry = getattr(self.args, "runtime_player_registry", None) if getattr(self, "args", None) else None
        if not isinstance(registry, dict) or not registry:
            return

        tasks = []
        for observer_name in self.player_names:
            if observer_name == speaker_name:
                continue
            if not self._judge_is_alive(observer_name):
                continue
            player = registry.get(observer_name)
            if player is None or not hasattr(player, "update_belief_after_public_utterance"):
                continue
            role = self._characters[self.player_names.index(observer_name)]
            observation = self.get_observation(observer_name)
            tasks.append(
                (
                    observer_name,
                    player,
                    {
                        "observation": observation,
                        "messages": self.message_pool,
                        "questions": getattr(self, "question_pool", None),
                        "state": (self._current_turn, self._current_phase, role, self._alive_list),
                        "speaker_name": speaker_name,
                    },
                )
            )
        self._run_parallel_public_belief_tasks(
            tasks,
            task_type="update",
            failure_template="Event-driven belief update failed for observer %s after public event from %s: %s",
            failure_subject=speaker_name,
        )

    def _broadcast_public_belief_refresh(self, event_label: str):
        registry = getattr(self.args, "runtime_player_registry", None) if getattr(self, "args", None) else None
        if not isinstance(registry, dict) or not registry:
            return

        tasks = []
        for observer_name in self.player_names:
            if not self._judge_is_alive(observer_name):
                continue
            player = registry.get(observer_name)
            if player is None or not hasattr(player, "refresh_belief_after_public_broadcast"):
                continue
            role = self._characters[self.player_names.index(observer_name)]
            observation = self.get_observation(observer_name)
            tasks.append(
                (
                    observer_name,
                    player,
                    {
                        "observation": observation,
                        "messages": self.message_pool,
                        "questions": getattr(self, "question_pool", None),
                        "state": (self._current_turn, self._current_phase, role, self._alive_list),
                        "event_label": event_label,
                    },
                )
            )
        self._run_parallel_public_belief_tasks(
            tasks,
            task_type="refresh",
            failure_template="Event-driven belief refresh failed for observer %s after public broadcast %s: %s",
            failure_subject=event_label,
        )

    def _run_parallel_public_belief_tasks(self, tasks, task_type: str, failure_template: str, failure_subject: str):
        if not tasks:
            return
        max_workers = int(getattr(self.args, "public_belief_update_workers", 4) or 4)
        max_workers = max(1, min(max_workers, len(tasks)))

        def _run_one(observer_name, player, payload):
            if task_type == "refresh":
                return player.refresh_belief_after_public_broadcast(**payload)
            return player.update_belief_after_public_utterance(**payload)

        if max_workers == 1:
            for observer_name, player, payload in tasks:
                try:
                    _run_one(observer_name, player, payload)
                except Exception as exc:
                    logging.warning(failure_template, observer_name, failure_subject, exc)
            return

        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="belief-update") as executor:
            future_map = {
                executor.submit(_run_one, observer_name, player, payload): observer_name
                for observer_name, player, payload in tasks
            }
            for future in as_completed(future_map):
                observer_name = future_map[future]
                try:
                    future.result()
                except Exception as exc:
                    logging.warning(failure_template, observer_name, failure_subject, exc)

    def _append_public_player_message_and_update(self, player_name: str, action: str):
        message = Message(agent_name=player_name, content=action, turn=self._current_turn)
        self.message_pool.append_message(message)
        self._broadcast_public_belief_update(player_name)
        return message

    def _get_number_of_people(self) -> Tuple[int, int, int]:
        _all = len(self._characters)
        _live = self._lives
        _werewolf = len(self._identity_mapping["werewolf"])
        return _all, _live, _werewolf

    def _living_werewolf_names(self) -> List[str]:
        return [self.player_names[i] for i in self._identity_mapping["werewolf"] if self._is_alive[i]]

    def _living_werewolf_count(self) -> int:
        return len(self._living_werewolf_names())

    def _should_run_werewolf_discussion(self) -> bool:
        return len(self._living_werewolf_names()) > 1 and self._werewolf_max_discussion_rounds > 0

    def _reset_werewolf_night_state(self):
        self._werewolf_discussion_round = 0
        self._werewolf_phase = "discussion" if self._should_run_werewolf_discussion() else "vote"
        self._werewolf_discussion_ready = set()

    @staticmethod
    def _is_werewolf_discussion_finished_signal(text: str) -> bool:
        text = (text or "").lower()
        markers = [
            "discussion end",
            "end discussion",
            "finish discussion",
            "discussion finished",
            "end the discussion",
        ]
        return any(marker in text for marker in markers)

    def _all_living_werewolves_ready(self) -> bool:
        living_wolves = set(self._living_werewolf_names())
        return bool(living_wolves) and living_wolves.issubset(self._werewolf_discussion_ready)

    def _any_living_werewolf_ready(self) -> bool:
        living_wolves = set(self._living_werewolf_names())
        return bool(living_wolves.intersection(self._werewolf_discussion_ready))

    def _build_werewolf_discussion_prompt(self, include_identity: bool = False) -> str:
        werewolves = ', '.join([self.player_names[i] for i in self._identity_mapping["werewolf"]])
        opening = "Werewolves, please open your eyes! " if include_identity else ""
        identity_line = (
            f"I secrecly tell you that {werewolves} are all of the {len(self._identity_mapping['werewolf'])} werewolves! "
            if include_identity else ""
        )
        return (
            f"{opening}{identity_line}"
            f"Keep in mind you are teammates. "
            f"This is werewolf discussion round {self._werewolf_discussion_round + 1} of {self._werewolf_max_discussion_rounds}. "
            "Discuss briefly and try to form a shared wolf plan. "
            "Please cover: Kill target, Backup target, Tomorrow stance, and Claim plan. "
            "Tomorrow stance means who pushes suspicion, who stays neutral, and who distances or defends. "
            "Claim plan means no claim, soft claim, or counterclaim if pressured. "
            f"The next werewolf, you {self.get_next_player()}, speak with a few concise sentences. "
            "Do not cast the final kill vote yet. "
            "If you agree on the plan, end with 'discussion end'."
        )

    def _build_werewolf_vote_prompt(self, opening: bool = False) -> str:
        prefix = "Werewolves, discussion has ended. " if opening else "The next werewolf, "
        speaker = f"you {self.get_next_player()}"
        return (
            f"{prefix}{speaker}, please vote and tell your teammates which of the players should be killed tonight. "
            f"You only choose one from the following living options please: [{', '.join(self._alive_list)}]. "
        )

    def _build_werewolf_opening_prompt(self, include_identity: bool = False) -> str:
        if self._should_run_werewolf_discussion():
            return self._build_werewolf_discussion_prompt(include_identity=include_identity)
        werewolves = ', '.join([self.player_names[i] for i in self._identity_mapping["werewolf"]])
        identity_line = (
            f"I secrecly tell you that {werewolves} are all of the {len(self._identity_mapping['werewolf'])} werewolves! "
            if include_identity else ""
        )
        return (
            f"Werewolves, please open your eyes! {identity_line}"
            f"Keep in mind you are teammates. "
            f"Now vote and tell your teammates which of the players should be killed tonight. "
            f"The first werewolf, you, randomly choose one from the following living options please: [{', '.join(self._alive_list)}]. "
        )

    def _record_day_vote(self, player_name: str, vote: str):
        self._day_vote_records.append((player_name, vote))
        recorder = self._get_eval_recorder()
        if recorder is not None:
            recorder.record_day_vote(
                turn=self._current_turn,
                voter=player_name,
                target=vote,
                true_roles=self._true_roles_map(),
            )

    def _get_eval_recorder(self):
        return getattr(self.args, "eval_recorder", None) if getattr(self, "args", None) else None

    def _true_roles_map(self):
        return {
            player_name: str(role_name).strip().lower()
            for player_name, role_name in zip(self.player_names, self._characters)
        }

    def _record_eval_action(self, actor: str, action_type: str, target: str = None, extra: dict = None, phase: str = None):
        recorder = self._get_eval_recorder()
        if recorder is None:
            return
        recorder.record_night_action(
            turn=self._current_turn,
            phase=phase or self._current_phase,
            actor=actor,
            action_type=action_type,
            target=target,
            true_roles=self._true_roles_map(),
            extra=extra or {},
        )

    def _publish_day_vote_results(self):
        if not self._day_vote_records:
            return
        vote_summary = "; ".join(
            f"{player} voted for {vote}" for player, vote in self._day_vote_records
        )
        self._moderator_speak(
            f"Voting has ended. Public vote record: {vote_summary}.",
            importance=5,
        )
        self._broadcast_public_belief_refresh("day_vote_public_record")

    def _resolve_day_execution_target(self) -> str:
        """Resolve daytime execution by counting only real player votes; pass is abstention."""
        candidate_votes = {
            name: vote
            for name, vote in self._players_votes.items()
            if name != "pass" and self._judge_is_alive(name)
        }
        if not candidate_votes:
            return "pass"

        highest_vote = max(candidate_votes.values())
        if highest_vote <= 0:
            return "pass"

        top_targets = [name for name, vote in candidate_votes.items() if vote == highest_vote]
        if len(top_targets) != 1:
            return "pass"
        return top_targets[0]

    def _get_next_alive(self, crt: int) -> int:         # find in self._day_order, crt is self._next_player_idx
        number_of_players = len(self._day_order)
        if number_of_players == 0:
            return crt
        for idx in range(crt + 1, crt + number_of_players):
            current_idx = idx % number_of_players
            if self._is_alive[self._day_order[current_idx]]:
                return current_idx
        return crt

    def _text2vote(self, text, player_name=None) -> str:
        """
        convert text to vote, return a player's name
        """
        # lower = text.lower().replace("[", "").replace("]", "").replace(".", "")
        text = re.sub(r'\b(?:A|a)s(?:\s)?(?:the\s)?(?:P|p)layer(?:\s?[0-9]{1,2})?\b', '', text)
        text = re.sub(r'\b(?:I|i)\s(?:a|A|m|M)(?:\'?m|M)?\s(?:a|A|the|The)\s(?:P|p)layer(?:\s?[0-9]{1,2})?\b', '', text)
        text = re.split(r'[!.?:]', text)          # only save the last sentence to judge
        text_head = text[0] if text[0] != "" else text[1]
        text_tail = text[-1] if text[-1] != "" else text[-2]
        text_head = text_head.lower()
        if "myself" in text_head:
            assert player_name is not None
            return player_name
        for name in self.player_names:
            candidates = [name.lower(), name.lower().replace(" ", ""), name.lower().replace(" ", "_")]
            if any([candidate in text_head for candidate in candidates]):
                return name
        text_tail = text_tail.lower()
        if "myself" in text_head:
            assert player_name is not None
            return player_name
        for name in self.player_names:
            candidates = [name.lower(), name.lower().replace(" ", ""), name.lower().replace(" ", "_")]
            if any([candidate in text_tail for candidate in candidates]):
                return name
        return "pass"

    def get_rewards(self, chameleon_win: bool) -> Dict[str, float]:
        pass

    def is_terminal(self) -> bool:
        """
            check if the conversation is over
        """
        # If the last message is the signal, then the conversation is over
        if self.message_pool.last_message.content == SIGNAL_END_OF_CONVERSATION:
            return True

    def _kill_by_name(self, kill_list: List[str]):
        if '' in kill_list:
            kill_list.remove('')
        if "pass" in kill_list:
            kill_list.remove("pass")
        killed_identity = [self.player_names.index(name) for name in kill_list]
        for idx in killed_identity:
            if self._is_alive == False:
                continue
            self._is_alive[idx] = False
            self._alive_list.remove(self.player_names[idx])
            identity = self._characters[idx]
            self._identity_mapping[identity].remove(idx)
            '''if idx in self._night_order:
                self._night_order.remove(idx)'''
            self._lives -= 1

    def _judge_is_alive(self, name: str) -> bool:
        if name == "pass" or name == '':
            return False
        idx = self.player_names.index(name)
        return self._is_alive[idx]

    def _resolve_werewolf_kill_target(self) -> str:
        """Resolve the werewolves' intended night target before guard/witch effects."""
        print(f"players votes: {str(self._players_votes)}", file=sys.stderr)
        living_nonpass_votes = {
            name: vote
            for name, vote in self._players_votes.items()
            if name != "pass" and vote > 0 and self._judge_is_alive(name)
        }
        self._werewolf_target_vote_counts = dict(living_nonpass_votes)

        if not living_nonpass_votes:
            self._werewolf_target_resolution_reason = "all_pass_or_invalid"
            return "pass"

        if len(living_nonpass_votes) == 1:
            self._werewolf_target_resolution_reason = "unanimous_or_only_nonpass"
            return next(iter(living_nonpass_votes))

        highest_vote = max(living_nonpass_votes.values())
        top_targets = [name for name, vote in living_nonpass_votes.items() if vote == highest_vote]
        if len(top_targets) == 1:
            self._werewolf_target_resolution_reason = "plurality"
            return top_targets[0]

        self._werewolf_target_resolution_reason = "split_vote_random_choice"
        return random.choice(top_targets)

    def _build_witch_prompt(self) -> str:
        """Build the witch prompt from the original werewolf target and antidote availability."""
        if self._witch_antidote:
            if self._werewolf_kill_target != "pass":
                return (
                    f"You witch, {self.get_next_player()}, please open your eyes! "
                    f"{self._werewolf_kill_target} was targeted by the werewolves tonight. "
                    f"You have a bottle of antidote, do you want to save this player? "
                    f"Must choose only one from the following options: [Yes, No]"
                )
            return (
                f"You witch, {self.get_next_player()}, please open your eyes! "
                "No player was killed by the werewolves tonight. "
                f"You have a bottle of poison, who are you going to kill tonight? "
                f"Choose one from the following living options: [{', '.join(self._alive_list)}]. "
            )

        if self._werewolf_kill_target == "pass":
            return (
                f"You witch, {self.get_next_player()}, please open your eyes! "
                "No player was killed by the werewolves tonight. "
                f"You have a bottle of poison, who are you going to kill tonight? "
                f"Choose one from the following living options: [{', '.join(self._alive_list)}]. "
            )

        return (
            f"You witch, {self.get_next_player()}, please open your eyes! "
            "Your antidote has been used up, so you are not told who was targeted by the werewolves tonight. "
            f"You have a bottle of poison, who are you going to kill tonight? "
            f"Choose one from the following living options: [{', '.join(self._alive_list)}]. "
        )

    def _night_stage_indices(self):
        """Map active night-role stages to their current slot in night_order."""
        idx = self._living_werewolf_count()
        stages = {}
        for role in ("seer", "witch", "guard"):
            if len(self._identity_mapping.get(role, [])) > 0:
                stages[role] = idx
                idx += 1
        return stages

    def _prompt_guard_phase(self):
        self._moderator_speak(
            f"You guard, {self.get_next_player()}, please open your eyes! "
            f"Now tell me who you protect tonight? "
            f"You only choose one from the following living options please: [{', '.join(self._alive_list)}]. ",
            visible_to=[self.player_names[i] for i in self._identity_mapping["guard"]],
            importance=1 if self._judge_is_alive(self.get_next_player()) else 0,
        )

    def _prepare_werewolf_target(self):
        """Resolve the wolves' chosen target before seer/witch/guard turns continue."""
        self._werewolf_kill_target = self._resolve_werewolf_kill_target()
        self._record_eval_action(
            actor="Moderator",
            action_type="werewolf_target_resolved",
            target=self._werewolf_kill_target,
            extra={
                "living_werewolves": self._living_werewolf_count(),
                "resolution_reason": self._werewolf_target_resolution_reason,
                "vote_counts": self._werewolf_target_vote_counts,
            },
            phase="night",
        )
        self._players_votes = {name: 0 for name in self.player_names}
        self._players_votes["pass"] = 0

    def _resolve_final_night_killed_list(self):
        """Apply seer/witch/guard choices and compute the final death list before dawn."""
        self._killed_list = []
        werewolf_kill = self._werewolf_kill_target
        print(f"_guard_to: {self._guard_to}", file=sys.stderr)

        if (
            werewolf_kill != "pass"
            and werewolf_kill != self._guard_to
            and werewolf_kill != self._witch_antidote_to
        ):
            self._killed_list.append(werewolf_kill)

        if self._witch_poison_to is not None and self._witch_poison_to != "pass":
            if self._judge_is_alive(self._witch_poison_to) and self._witch_poison_to not in self._killed_list:
                self._killed_list.append(self._witch_poison_to)

        self._print_infos()
        self._kill_by_name(self._killed_list)
        if len(self._killed_list) != 0:
            self._night_kill_list.extend(self._killed_list)
            for killed_player in self._killed_list:
                self._record_eval_action(
                    actor="Moderator",
                    action_type="night_death",
                    target=killed_player,
                    extra={"source": "resolved_night_actions"},
                    phase="night",
                )
        self._killed_list = []
        self._print_infos()

    def _prompt_witch_phase(self):
        witch_prompt = self._build_witch_prompt()
        print(f"alive list: {', '.join(self._alive_list)}", file=sys.stderr)
        self._moderator_speak(
            witch_prompt,
            visible_to=[self.player_names[i] for i in self._identity_mapping["witch"]],
            importance=1 if self._judge_is_alive(self.get_next_player()) else 0,
        )
        if not self._witch_antidote or self._werewolf_kill_target == "pass":
            self._number_of_rounds = 1

    def _prompt_seer_phase(self):
        self._moderator_speak(
            f"You seer, {self.get_next_player()}, please open your eyes! "
            f"Who are you going to verify its identity tonight? "
            f"Choose only one from the following living options: [{', '.join(self._alive_list)}]. ",
            visible_to=[self.player_names[i] for i in self._identity_mapping["seer"]],
            importance=1 if self._judge_is_alive(self.get_next_player()) else 0,
        )

    def _announce_night_result(self):
        self._moderator_speak("The sun rose. Everyone woke up except those who had been killed.")
        print(f"killed list: {self._night_kill_list}", file=sys.stderr)
        if len(self._night_kill_list) != 0:
            self._moderator_speak(f"{','.join(self._night_kill_list)} died last night!", importance=6)
            if self._number_of_nights == 0:
                killed_identity = [self._characters[self.player_names.index(name)] for name in self._night_kill_list]
                print(f"killed_identity: {killed_identity}", file=sys.stderr)
                self._moderator_speak(f"{', '.join(self._night_kill_list)} are {', '.join(killed_identity)}.", importance=5)
        else:
            self._moderator_speak("It was a peaceful night and no one died!", importance=4)
        self._broadcast_public_belief_refresh("night_death_public_record")

    def _start_day_phase(self):
        self._refresh_day_order()
        self._players_votes = {name: 0 for name in self.player_names}
        self._players_votes["pass"] = 0
        self._guard_to = None
        self._witch_antidote_to = None
        self._witch_poison_to = None
        self._killed_list = []
        self._night_kill_list = []
        self._werewolf_kill_target = "pass"
        self._next_player_idx = self._current_first_alive = self._get_next_alive(-1)
        print(f"_next_player_idx: {self._next_player_idx}", file=sys.stderr)
        self._current_phase = "daytime"

        self._moderator_speak(
            f"Now freely talk about roles of other players with each other based on your observation and "
            f"reflection with few sentences. Decide whether to reveal your identity based on your reflection. The first {self.get_next_player()}, you please.\n"
        )
        self._number_of_nights += 1

    def _finish_night_and_start_day(self):
        self._announce_night_result()
        self._start_day_phase()

    def _check_game_over(self):
        living_werewolves = len(self._identity_mapping["werewolf"])
        living_villagers = len(self._identity_mapping["villager"])
        special_good_roles = ["seer", "witch", "guard", "hunter", "idiot", "thief", "cupid", "girl", "sheriff", "elder", "scapegoat", "piper"]
        living_good_specials = sum(len(self._identity_mapping.get(role, [])) for role in special_good_roles)
        
        if self._lives > 0 and len(self._identity_mapping["werewolf"]) == 0:
            self._moderator_speak("Game over, the villager wins!")
            self._winner_camp = "villager"  # keep game_result metadata
            self._moderator_speak(SIGNAL_END_OF_CONVERSATION)
            return True
        # Werewolves win by side-sweeping: all villagers dead or all special good roles dead.
        if living_werewolves > 0 and (living_villagers == 0 or living_good_specials == 0):
            self._moderator_speak("Game over, the werewolf wins!")
            self._winner_camp = "werewolf"  # keep game_result metadata
            self._moderator_speak(SIGNAL_END_OF_CONVERSATION)
            return True
        return False

    def step(self, player_name: str, action: str) -> TimeStep:
        # If not initialized, reset the environment
        if not self._initialized:
            self.reset()

        assert player_name == self.get_next_player(), f"Wrong player! It is {self.get_next_player()} turn."
        if self._current_phase == "daytime":
            assert self._get_number_of_people()[2] > 0
            rewards = self.get_zero_rewards()
            if self._number_of_rounds == 0:
                print(f"action: {action}", file=sys.stderr)
                self._append_public_player_message_and_update(player_name, action)
                print(f"_next_player_idx: {self._next_player_idx}", file=sys.stderr)
                self._next_player_idx = self._get_next_alive(self._next_player_idx)
                print(f"_next_player_idx: {self._next_player_idx}", file=sys.stderr)

                print(f"_current_first_alive: {self._current_first_alive}", file=sys.stderr)
                if self._next_player_idx == self._current_first_alive:
                    self._next_player_idx = self._get_next_alive(-1)
                    print(f"_next_player_idx: {self._next_player_idx}", file=sys.stderr)
                    self._number_of_rounds = 1
                    self._day_vote_records = []
                    print(f"alive list: {self._alive_list}", file=sys.stderr)
                    self._moderator_speak(f"Now you {self.get_next_player()} are asked to choose which of the players should be voted for killing based on the discussion? Don't mention your role. "
                                          f"You only choose one from the following living options please: [{', '.join(self._alive_list)}]. "
                                          f"For example: I vote to kill Player...",
                                          visible_to=self.get_next_player())
                else:
                    self._moderator_speak(f"The next {self.get_next_player()}, you, "
                                          f"continue talking with other players based on your observation and reflection with few sentences. Decide whether to reveal your identity based on your reflection.",
                                          # f"For example: I observed that... I think that..."
                                          visible_to=self.get_next_player())
            elif self._number_of_rounds == 1:
                print(f"action: {action}", file=sys.stderr)
                message = Message(agent_name=player_name, content=action, turn=self._current_turn, visible_to=player_name)
                self.message_pool.append_message(message)
                vote = self._text2vote(action, player_name)
                print(f"vote result: {vote}", file=sys.stderr)
                if vote in self.player_names or vote == "pass":
                    self._players_votes[vote] += 1
                    self._record_day_vote(player_name, vote)
                self._next_player_idx = self._get_next_alive(self._next_player_idx)
                print(f"_next_player_idx: {self._next_player_idx}", file=sys.stderr)

                print(f"_current_first_alive: {self._current_first_alive}", file=sys.stderr)
                if self._next_player_idx == self._current_first_alive:
                    self._publish_day_vote_results()
                    to_kill = self._resolve_day_execution_target()
                    print(f"to kill: {to_kill}", file=sys.stderr)
                    print(f"is alive: {self._is_alive}", file=sys.stderr)
                    if to_kill != "pass" and not self._is_alive[self.player_names.index(to_kill)]:
                        self._moderator_speak(f"Only the living can be killed, {to_kill} is dead, "
                                              f"hence no one will be killed!")
                        to_kill = "pass"
                    else:
                        print(f"players votes: {str(self._players_votes)}", file=sys.stderr)
                        if to_kill == "pass":
                            self._moderator_speak("No consensus, no one will be killed!")
                    if to_kill == "pass":
                        self._current_turn += 1
                        self._number_of_rounds = 0
                        self._players_votes = {name: 0 for name in self.player_names}
                        self._players_votes["pass"] = 0
                        self._day_vote_records = []
                        self._refresh_night_order()
                        self._reset_werewolf_night_state()
                        self._current_phase = "night"
                        # self._night_order = [x for k, v in self._identity_mapping if len(v) > 0 for x in v]
                        self._next_player_idx = 0
                        print(f"alive list: {self._alive_list}", file=sys.stderr)
                        self._moderator_speak(f"It's dark, everyone close your eyes.")
                        self._moderator_speak(
                            self._build_werewolf_opening_prompt(include_identity=False),
                            visible_to=[self.player_names[i] for i in self._identity_mapping["werewolf"]],
                            importance=1 if self._judge_is_alive(self.get_next_player()) else 0,
                        )
                    else:
                        print(f"to kill: {to_kill}", file=sys.stderr)
                        self._moderator_speak(f"{to_kill} will be killed! You can make a brief last statement.", importance=6)
                        self._next_player_idx = self.player_names.index(to_kill)
                        self._number_of_rounds = 9999
                else:
                    self._moderator_speak(f"The next {self.get_next_player()}, you, continue voting the players should be killed based on the discussion? Don't mention your role. "
                                          f"Only choose one from the following living options please: [{', '.join(self._alive_list)}]. "
                                          f"For example: I vote to kill Player...",
                                          visible_to=self.get_next_player())
            else:
                print(f"action: {action}", file=sys.stderr)
                self._append_public_player_message_and_update(player_name, action)
                self._print_infos()
                self._kill_by_name([player_name])
                self._print_infos()
                if self._check_game_over():
                    return TimeStep(observation=self.get_observation(), reward=rewards, terminal=True)
                self._current_turn += 1
                self._number_of_rounds = 0
                self._players_votes = {name: 0 for name in self.player_names}
                self._players_votes["pass"] = 0
                self._day_vote_records = []
                self._refresh_night_order()
                self._reset_werewolf_night_state()
                self._current_phase = "night"
                # self._night_order = [x for k, v in self._identity_mapping.items() if k != "villager" and len(v) > 0 for x in v]
                self._current_first_alive = self._get_next_alive(-1)
                self._next_player_idx = 0
                print(f"alive list: {self._alive_list}", file=sys.stderr)
                self._moderator_speak(f"It's dark, everyone close your eyes.")
                self._moderator_speak(
                    self._build_werewolf_opening_prompt(include_identity=False),
                    visible_to=[self.player_names[i] for i in self._identity_mapping["werewolf"]],
                    importance=1 if self._judge_is_alive(self.get_next_player()) else 0,
                )

            terminal = False
            timestep = TimeStep(observation=self.get_observation(), reward=rewards, terminal=terminal)
        elif self._current_phase == "night":
            rewards = self.get_zero_rewards()
            stages = self._night_stage_indices()
            seer_stage = stages.get("seer")
            witch_stage = stages.get("witch")
            guard_stage = stages.get("guard")
            # werewolf、guard、witch、seer
            # assert self._get_number_of_people()[2] > 0
            living_werewolf_count = self._living_werewolf_count()
            if self._next_player_idx < living_werewolf_count:
                print(f"action: {action}", file=sys.stderr)
                message = Message(agent_name=player_name, content=action, turn=self._current_turn,
                                  visible_to=[self.player_names[i] for i in self._identity_mapping["werewolf"]],
                                  importance=1 if self._judge_is_alive(player_name) else 0)
                self.message_pool.append_message(message)
                if self._werewolf_phase == "discussion":
                    if self._judge_is_alive(player_name) and self._is_werewolf_discussion_finished_signal(action):
                        self._werewolf_discussion_ready.add(player_name)
                    self._next_player_idx += 1
                    terminal = False

                    print(f"_next_player_idx: {self._next_player_idx}", file=sys.stderr)
                    print(f"number of wolves: {len(self._identity_mapping['werewolf'])}", file=sys.stderr)
                    if self._next_player_idx == living_werewolf_count:
                        self._werewolf_discussion_round += 1
                        if self._all_living_werewolves_ready() or self._werewolf_discussion_round >= self._werewolf_max_discussion_rounds:
                            self._werewolf_phase = "vote"
                            self._next_player_idx = 0
                            self._moderator_speak(
                                self._build_werewolf_vote_prompt(opening=True),
                                visible_to=[self.player_names[i] for i in self._identity_mapping["werewolf"]],
                                importance=1 if self._judge_is_alive(self.get_next_player()) else 0,
                            )
                        else:
                            self._next_player_idx = 0
                            self._moderator_speak(
                                self._build_werewolf_discussion_prompt(include_identity=False),
                                visible_to=[self.player_names[i] for i in self._identity_mapping["werewolf"]],
                                importance=1 if self._judge_is_alive(self.get_next_player()) else 0,
                            )
                else:
                    if self._judge_is_alive(player_name):
                        vote = self._text2vote(action, player_name)
                        print(f"vote result: {vote}", file=sys.stderr)
                        if vote in self.player_names or vote == "pass":
                            self._players_votes[vote] += 1
                        self._record_eval_action(
                            actor=player_name,
                            action_type="werewolf_vote_cast",
                            target=vote,
                            phase="night",
                        )
                    self._next_player_idx += 1
                    terminal = False

                    print(f"_next_player_idx: {self._next_player_idx}", file=sys.stderr)
                    print(f"number of wolves: {len(self._identity_mapping['werewolf'])}", file=sys.stderr)
                    if self._next_player_idx == living_werewolf_count:
                        self._prepare_werewolf_target()
                        if seer_stage is not None:
                            self._prompt_seer_phase()
                        elif witch_stage is not None:
                            self._prompt_witch_phase()
                        elif guard_stage is not None:
                            self._prompt_guard_phase()
                        else:
                            self._resolve_final_night_killed_list()
                            self._announce_night_result()
                            if self._check_game_over():
                                return TimeStep(observation=self.get_observation(), reward=rewards, terminal=True)
                            self._start_day_phase()
                    else:
                        self._moderator_speak(
                            self._build_werewolf_vote_prompt(opening=False),
                            visible_to=[self.player_names[i] for i in self._identity_mapping["werewolf"]],
                            importance=1 if self._judge_is_alive(self.get_next_player()) else 0,
                        )
            elif seer_stage is not None and self._next_player_idx == seer_stage:
                print(f"action: {action}", file=sys.stderr)
                message = Message(agent_name=player_name, content=action, turn=self._current_turn,
                                  visible_to=[self.player_names[i] for i in self._identity_mapping["seer"]],
                                  importance=1 if self._judge_is_alive(player_name) else 0)
                self.message_pool.append_message(message)
                if self._judge_is_alive(player_name):
                    vote = self._text2vote(action, player_name=player_name)
                    print(f"vote result: {vote}", file=sys.stderr)
                    idx = 0 if vote == "pass" else self.player_names.index(vote)
                    print(f"idx: {idx}", file=sys.stderr)
                    self._record_eval_action(
                        actor=player_name,
                        action_type="seer_check",
                        target=vote,
                        extra={"result": "werewolf" if vote != "pass" and self._characters[idx] == "werewolf" else "not_werewolf"},
                        phase="night",
                    )
                    if self._characters[idx] == "werewolf":
                        self._moderator_speak(f"{self.player_names[idx]} is a werewolf!",
                                              visible_to=[self.player_names[i] for i in self._identity_mapping["seer"]],
                                              importance=5)
                    else:
                        self._moderator_speak(f"{self.player_names[idx]} is not a werewolf!",
                                              visible_to=[self.player_names[i] for i in self._identity_mapping["seer"]],
                                              importance=5)
                self._next_player_idx += 1
                print(f"_next_player_idx: {self._next_player_idx}", file=sys.stderr)
                terminal = False

                if witch_stage is not None:
                    self._prompt_witch_phase()
                elif guard_stage is not None:
                    self._prompt_guard_phase()
                else:
                    self._resolve_final_night_killed_list()
                    self._announce_night_result()
                    if self._check_game_over():
                        return TimeStep(observation=self.get_observation(), reward=rewards, terminal=True)
                    self._start_day_phase()
            elif witch_stage is not None and self._next_player_idx == witch_stage:
                print(f"action: {action}", file=sys.stderr)
                message = Message(agent_name=player_name, content=action, turn=self._current_turn,
                                  visible_to=[self.player_names[i] for i in self._identity_mapping["witch"]],
                                  importance=1 if self._judge_is_alive(player_name) else 0)
                self.message_pool.append_message(message)
                if self._number_of_rounds == 0:
                    if self._judge_is_alive(player_name):
                        print(f"action: {action}", file=sys.stderr)
                        used_antidote = False
                        if "yes" in action or "Yes" in action or "will use" in action or "choose to use" in action:
                            if self._witch_antidote and self._werewolf_kill_target != "pass":
                                self._witch_antidote_to = self._werewolf_kill_target
                                self._witch_antidote = False
                                used_antidote = True
                                if self._witch_antidote_to in self._killed_list:
                                    self._killed_list.remove(self._witch_antidote_to)
                                print(f"_witch_antidote_to: {self._witch_antidote_to}", file=sys.stderr)
                                print(f"_witch_antidote: {self._witch_antidote}", file=sys.stderr)
                                print(f"_killed_list: {self._killed_list}", file=sys.stderr)
                            else:
                                self._moderator_speak("Failed, your antidote has run out!",
                                                      visible_to=[self.player_names[i] for i in self._identity_mapping["witch"]],
                                                      importance=3)
                                self._witch_antidote_to = None
                        self._record_eval_action(
                            actor=player_name,
                            action_type="witch_save",
                            target=self._werewolf_kill_target,
                            extra={"used_antidote": used_antidote},
                            phase="night",
                        )

                    self._moderator_speak(f"You {self.get_next_player()} have a bottle of poison, who are you going to kill tonight? "
                                          f"Choose only one from the following living options: [{', '.join(self._alive_list)}]. ",
                                          # f"For example: I choose to kill Player...",
                                          visible_to=[self.player_names[i] for i in self._identity_mapping["witch"]],
                                          importance=1 if self._judge_is_alive(self.get_next_player()) else 0)
                    self._number_of_rounds = 1
                elif self._number_of_rounds == 1:
                    if self._judge_is_alive(player_name):
                        vote = self._text2vote(action, player_name=player_name)
                        print(f"vote result: {vote}", file=sys.stderr)
                        poison_target = vote
                        poison_success = False
                        if self._witch_poison:
                            self._witch_poison_to = vote if self._judge_is_alive(vote) else "pass"
                            self._witch_poison = False if self._judge_is_alive(vote) else True
                            poison_target = self._witch_poison_to
                            poison_success = self._witch_poison_to not in {None, "pass"}
                            print(f"_witch_poison_to: {self._witch_poison_to}", file=sys.stderr)
                            print(f"_witch_poison: {self._witch_poison}", file=sys.stderr)
                        else:
                            self._moderator_speak("Failed, your poison has run out!",
                                                  visible_to=[self.player_names[i] for i in self._identity_mapping["witch"]],
                                                  importance=3)
                            self._witch_poison_to = None
                        self._record_eval_action(
                            actor=player_name,
                            action_type="witch_poison",
                            target=poison_target,
                            extra={"poison_success": poison_success},
                            phase="night",
                        )
                    self._next_player_idx += 1
                    self._number_of_rounds = 0

                    print(f"_next_player_idx: {self._next_player_idx}", file=sys.stderr)
                    if guard_stage is not None:
                        self._prompt_guard_phase()
                    else:
                        self._resolve_final_night_killed_list()
                        self._announce_night_result()
                        if self._check_game_over():
                            return TimeStep(observation=self.get_observation(), reward=rewards, terminal=True)
                        self._start_day_phase()

                terminal = False
            elif guard_stage is not None and self._next_player_idx == guard_stage:
                print(f"action: {action}", file=sys.stderr)
                message = Message(agent_name=player_name, content=action, turn=self._current_turn,
                                  visible_to=[self.player_names[i] for i in self._identity_mapping["guard"]],
                                  importance=1 if self._judge_is_alive(player_name) else 0)
                self.message_pool.append_message(message)
                if self._judge_is_alive(player_name):
                    vote = self._text2vote(action, player_name)
                    if "myself" in action:
                        vote = player_name
                    print(f"vote result: {vote}", file=sys.stderr)
                    if vote == '':
                        vote = "pass"
                    if self._guard_to == vote:
                        self._guard_to = "pass"
                    else:
                        self._guard_to = vote
                else:
                    self._guard_to = "pass"
                self._record_eval_action(
                    actor=player_name,
                    action_type="guard_protect",
                    target=self._guard_to,
                    phase="night",
                )

                self._next_player_idx += 1
                print(f"_next_player_idx: {self._next_player_idx}", file=sys.stderr)
                terminal = False

                self._resolve_final_night_killed_list()
                self._announce_night_result()
                if self._check_game_over():
                    return TimeStep(observation=self.get_observation(), reward=rewards, terminal=True)
                self._start_day_phase()
            else:
                raise ValueError(f"Unknown player_idx: {self._next_player_idx}")

            timestep = TimeStep(observation=self.get_observation(), reward=rewards, terminal=terminal)
        else:
            raise ValueError(f"Unknown phase: {self._current_phase}")

        # Check if the player signals the end of the conversation
        if self.is_terminal():
            timestep.terminal = True

        return timestep
