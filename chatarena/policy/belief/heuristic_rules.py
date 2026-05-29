from collections import defaultdict


ROLE_ALIASES = {
    "seer": "seer",
    "prophet": "seer",
    "witch": "witch",
    "guard": "guard",
    "hunter": "hunter",
}


class BeliefHeuristicRuleAdjuster:
    def __init__(self, belief_state):
        self.belief_state = belief_state

    @staticmethod
    def _normalize_role_name(role_name: str) -> str:
        normalized = str(role_name or "").strip().lower()
        return ROLE_ALIASES.get(normalized, normalized)

    def _alive_or_known(self, player: str) -> bool:
        event_summary = getattr(self.belief_state, "event_summary", None)
        alive_players = set(getattr(event_summary, "alive_players", []) or self.belief_state.public_facts.get("alive_players", []))
        return not alive_players or player in alive_players

    def _collect_claims_by_role(self) -> dict:
        grouped = defaultdict(list)
        event_summary = getattr(self.belief_state, "event_summary", None)
        events = getattr(event_summary, "hard_events", []) if event_summary is not None else []
        for event in events or []:
            if str(getattr(event, "type", "") or "").strip().lower() != "role_claim":
                continue
            claimer = getattr(event, "actor", None)
            claimed_role = self._normalize_role_name(getattr(event, "role", None))
            if not claimer or not claimed_role or not self._alive_or_known(claimer):
                continue
            grouped[claimed_role].append(
                {
                    "claimer": claimer,
                    "claimed_role": claimed_role,
                    "content": getattr(event, "evidence_text", ""),
                    "turn": getattr(event, "turn", 0),
                }
            )
        return grouped

    def _apply_uncontested_special_claim_rule(self) -> dict:
        claim_groups = self._collect_claims_by_role()
        trusted_claimers = {}

        for role_name, claims in claim_groups.items():
            if role_name not in {"seer", "witch", "guard"}:
                continue
            unique_claimers = []
            seen = set()
            for claim in claims:
                claimer = claim.get("claimer")
                if claimer and claimer not in seen:
                    unique_claimers.append(claimer)
                    seen.add(claimer)
            if len(unique_claimers) != 1:
                continue

            claimer = unique_claimers[0]
            updates = {"werewolf": "low"}
            if role_name == "seer":
                updates.update({"seer": "high", "villager": "low"})
            elif role_name == "witch":
                updates.update({"witch": "high", "villager": "low"})
            elif role_name == "guard":
                updates.update({"guard": "high", "villager": "low"})

            self.belief_state.apply_role_rule_adjustment(
                claimer,
                updates,
                f"Uncontested {role_name} claim increased credibility.",
                f"Only one active {role_name} claim detected with no public counter-claim.",
                top_role_override=role_name,
            )
            trusted_claimers[role_name] = claimer

        return trusted_claimers

    def _apply_silver_water_rule(self):
        saved_players = self.belief_state.private_facts.get("witch_saved_players", [])
        for item in saved_players:
            player = item.get("player")
            if not player:
                continue
            self.belief_state.apply_role_rule_adjustment(
                player,
                {
                    "werewolf": "ruled_out",
                    "villager": "high",
                    "seer": "medium",
                    "witch": "medium",
                    "guard": "medium",
                },
                "Witch antidote target treated as likely good silver water.",
                (
                    "Private witch knowledge indicates this player was the antidote save target"
                    + (" on a peaceful night." if item.get("peaceful_night_confirmed") else ".")
                ),
            )

    def _apply_trusted_seer_blackcheck_rule(self, trusted_claimers: dict):
        seer_claimer = trusted_claimers.get("seer")
        if not seer_claimer:
            return

        event_summary = getattr(self.belief_state, "event_summary", None)
        events = getattr(event_summary, "hard_events", []) if event_summary is not None else []
        for event in events or []:
            if str(getattr(event, "type", "") or "").strip().lower() != "check_claim":
                continue
            actor = getattr(event, "actor", None)
            target = getattr(event, "target", None)
            result = str(getattr(event, "result", "") or "").lower()
            if actor != seer_claimer or not target:
                continue
            if result != "werewolf":
                continue
            self.belief_state.apply_role_rule_adjustment(
                target,
                {
                    "werewolf": "high",
                    "villager": "low",
                    "seer": "low",
                    "witch": "low",
                    "guard": "low",
                },
                "Trusted seer black-check raised werewolf suspicion.",
                f"{seer_claimer}'s uncontested seer claim publicly black-checked this player.",
                top_role_override="werewolf",
            )

    def apply(self):
        trusted_claimers = self._apply_uncontested_special_claim_rule()
        self._apply_silver_water_rule()
        self._apply_trusted_seer_blackcheck_rule(trusted_claimers)
