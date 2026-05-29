from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from itertools import combinations
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .social_event import BeliefGraphState, SocialEvent


def rank_dict_desc(d: Dict, topk: int | None = None):
    items = sorted(d.items(), key=lambda x: x[1], reverse=True)
    return items if topk is None else items[:topk]


def state_to_dict(state: BeliefGraphState) -> Dict:
    return {
        "players": state.players,
        "W_pos_social": {f"{i}-{j}": w for (i, j), w in state.W_pos_social.items()},
        "W_working_trust": {f"{i}-{j}": w for (i, j), w in state.W_working_trust.items()},
        "W_neg_social": {f"{i}-{j}": w for (i, j), w in state.W_neg_social.items()},
        "anchor_scores": state.anchor_scores,
        "claims_by_role": state.claims_by_role,
        "check_messages": [
            {"source": source, "target": target, "sign": sign, "weight": weight}
            for source, target, sign, weight in state.check_messages
        ],
        "belief_scores": state.belief_scores,
        "node_gap": state.node_gap,
        "edge_gap": {f"{i}-{j}": q for (i, j), q in state.edge_gap.items()},
        "local_conflicts": [{"nodes": list(nodes), "score": score} for nodes, score in state.local_conflicts],
    }


class SignedBeliefGraph:
    UNIQUE_ROLES = {"seer", "witch", "guard", "hunter", "idiot"}

    def __init__(
        self,
        players: Iterable[str],
        lambda_anchor: float = 3.0,
        beta_negative: float = 1.0,
        clamp_score: bool = True,
        lambda_social: float = 1.0,
        lambda_working_trust: float = 0.35,
        lambda_claim: float = 1.0,
        lambda_check: float = 3.0,
        claim_pair_weight: float = 1.0,
        anchor_scores: Optional[Dict[str, float]] = None,
        max_message_iters: int = 12,
        message_tol: float = 1e-4,
    ) -> None:
        self.players = list(players)
        self.player_to_idx = {p: i for i, p in enumerate(self.players)}
        self.idx_to_player = {i: p for p, i in self.player_to_idx.items()}
        self.beta_negative = beta_negative
        self.clamp_score = clamp_score
        self.lambda_social = lambda_social
        self.lambda_working_trust = lambda_working_trust
        self.lambda_claim = lambda_claim
        self.lambda_anchor = lambda_anchor
        self.lambda_check = lambda_check if lambda_check is not None else lambda_anchor
        self.claim_pair_weight = claim_pair_weight
        self.anchor_scores = {
            player: float(np.clip(score, -1.0, 1.0))
            for player, score in dict(anchor_scores or {}).items()
            if player in self.player_to_idx
        }
        self.max_message_iters = max_message_iters
        self.message_tol = message_tol
        self.state = BeliefGraphState(players=self.players, anchor_scores=dict(self.anchor_scores))

    def build_from_events(self, events: List[SocialEvent]) -> BeliefGraphState:
        self.state = BeliefGraphState(players=self.players, anchor_scores=dict(self.anchor_scores))
        for event in events:
            self._apply_event(event)
        self._solve_belief()
        self._compute_node_gap()
        self._compute_edge_gap()
        self._compute_local_conflicts(max_subgraph_size=3)
        return self.state

    def _apply_event(self, event: SocialEvent) -> None:
        et = event.type
        s = event.source
        t = event.target
        c = float(event.confidence)

        if et == "support" and s is not None and t is not None:
            self._add_positive_edge(s, t, 1.0 * c)
        elif et == "working_trust" and s is not None and t is not None:
            self._add_working_trust_edge(s, t, 1.0 * c)
        elif et == "attack" and s is not None and t is not None:
            self._add_negative_edge(s, t, 1.0 * c)
        elif et == "vote" and s is not None and t is not None:
            self._add_negative_edge(s, t, 0.6 * c)
        elif et == "check_good" and s is not None and t is not None:
            self._add_check_message(s, t, +1, 1.0 * c)
        elif et == "check_bad" and s is not None and t is not None:
            self._add_check_message(s, t, -1, 1.0 * c)
        elif et == "flip_good" and t is not None and t in self.player_to_idx:
            self._add_check_message(t, t, +1, 2.0 * c)
        elif et == "flip_bad" and t is not None and t in self.player_to_idx:
            self._add_check_message(t, t, -1, 2.0 * c)
        elif et == "claim_role":
            role = str(event.meta.get("role", "")).strip().lower()
            if s is not None and role:
                self._add_claim(s, role)

    def _sorted_edge_key(self, i: str, j: str) -> Tuple[str, str]:
        return (i, j) if i < j else (j, i)

    def _add_positive_edge(self, i: str, j: str, w: float) -> None:
        if i == j:
            return
        key = self._sorted_edge_key(i, j)
        self.state.W_pos_social[key] = self.state.W_pos_social.get(key, 0.0) + w

    def _add_negative_edge(self, i: str, j: str, w: float) -> None:
        if i == j:
            return
        key = self._sorted_edge_key(i, j)
        self.state.W_neg_social[key] = self.state.W_neg_social.get(key, 0.0) + w

    def _add_working_trust_edge(self, i: str, j: str, w: float) -> None:
        if i == j:
            return
        key = self._sorted_edge_key(i, j)
        self.state.W_working_trust[key] = self.state.W_working_trust.get(key, 0.0) + w

    def _add_claim(self, player: str, role: str) -> None:
        claims = self.state.claims_by_role.setdefault(role, [])
        if player not in claims:
            claims.append(player)

    def _add_check_message(self, source: str, target: str, sign: int, weight: float) -> None:
        if source not in self.player_to_idx or target not in self.player_to_idx:
            return
        self.state.check_messages.append((source, target, int(np.sign(sign) or 1), float(weight)))

    def _build_social_laplacian(self) -> np.ndarray:
        n = len(self.players)
        W_pos = np.zeros((n, n), dtype=float)
        W_neg = np.zeros((n, n), dtype=float)

        for (i, j), w in self.state.W_pos_social.items():
            ii = self.player_to_idx[i]
            jj = self.player_to_idx[j]
            W_pos[ii, jj] += w
            W_pos[jj, ii] += w

        for (i, j), w in self.state.W_working_trust.items():
            ii = self.player_to_idx[i]
            jj = self.player_to_idx[j]
            W_pos[ii, jj] += self.lambda_working_trust * w
            W_pos[jj, ii] += self.lambda_working_trust * w

        for (i, j), w in self.state.W_neg_social.items():
            ii = self.player_to_idx[i]
            jj = self.player_to_idx[j]
            W_neg[ii, jj] += w
            W_neg[jj, ii] += w

        d_pos = np.sum(W_pos, axis=1)
        d_neg = np.sum(W_neg, axis=1)
        L_pos = np.diag(d_pos) - W_pos
        L_neg = np.diag(d_neg) + W_neg
        return self.lambda_social * (L_pos + self.beta_negative * L_neg)

    def _build_claim_laplacian(self) -> np.ndarray:
        n = len(self.players)
        L_claim = np.zeros((n, n), dtype=float)
        for role, claimants in self.state.claims_by_role.items():
            if role not in self.UNIQUE_ROLES:
                continue
            if len(claimants) < 2:
                continue
            for i, j in combinations(claimants, 2):
                ii = self.player_to_idx[i]
                jj = self.player_to_idx[j]
                gamma = self.claim_pair_weight
                L_claim[ii, ii] += gamma
                L_claim[jj, jj] += gamma
                L_claim[ii, jj] -= gamma
                L_claim[jj, ii] -= gamma
        return self.lambda_claim * L_claim

    def _solve_belief(self) -> None:
        n = len(self.players)
        base_A = self._build_social_laplacian() + self._build_claim_laplacian()
        f = np.zeros(n, dtype=float)
        for player, score in self.anchor_scores.items():
            f[self.player_to_idx[player]] = score

        for _ in range(self.max_message_iters):
            A = np.array(base_A, copy=True)
            b = np.zeros(n, dtype=float)
            reliability = 0.5 * (1.0 + np.clip(f, -1.0, 1.0))

            for player, score in self.anchor_scores.items():
                idx = self.player_to_idx[player]
                A[idx, idx] += self.lambda_anchor
                b[idx] += self.lambda_anchor * score

            for source, target, sign, weight in self.state.check_messages:
                src_idx = self.player_to_idx[source]
                tgt_idx = self.player_to_idx[target]
                m_ij = float(sign) * float(reliability[src_idx])
                scaled_weight = self.lambda_check * float(weight)
                A[tgt_idx, tgt_idx] += scaled_weight
                b[tgt_idx] += scaled_weight * m_ij

            A = A + 1e-6 * np.eye(n)

            try:
                new_f = np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                new_f = np.linalg.pinv(A).dot(b)

            if self.clamp_score:
                new_f = np.clip(new_f, -1.0, 1.0)

            if np.max(np.abs(new_f - f)) <= self.message_tol:
                f = new_f
                break
            f = new_f

        self.state.belief_scores = {p: float(f[self.player_to_idx[p]]) for p in self.players}

    def _compute_node_gap(self) -> None:
        deg = defaultdict(float)
        for (i, j), w in self.state.W_pos_social.items():
            deg[i] += w
            deg[j] += w
        for (i, j), w in self.state.W_working_trust.items():
            deg[i] += self.lambda_working_trust * w
            deg[j] += self.lambda_working_trust * w
        for (i, j), w in self.state.W_neg_social.items():
            deg[i] += w
            deg[j] += w
        for role, claimants in self.state.claims_by_role.items():
            if role not in self.UNIQUE_ROLES:
                continue
            for player in claimants:
                deg[player] += self.lambda_claim
        for source, target, _sign, weight in self.state.check_messages:
            deg[source] += 0.5 * self.lambda_check * weight
            deg[target] += 0.5 * self.lambda_check * weight

        max_deg = max(deg.values()) if deg else 1.0
        node_gap = {}
        for p in self.players:
            if p in self.anchor_scores:
                node_gap[p] = 0.0
                continue
            f = self.state.belief_scores.get(p, 0.0)
            uncertainty = 1.0 - abs(f)
            centrality = deg[p] / max(max_deg, 1e-8)
            node_gap[p] = float(uncertainty * (0.3 + 0.7 * centrality))
        self.state.node_gap = node_gap

    def _compute_edge_gap(self) -> None:
        edge_gap = {}
        all_keys = set(self.state.W_pos_social.keys()) | set(self.state.W_working_trust.keys()) | set(self.state.W_neg_social.keys())
        for role, claimants in self.state.claims_by_role.items():
            if role not in self.UNIQUE_ROLES:
                continue
            for i, j in combinations(claimants, 2):
                all_keys.add(self._sorted_edge_key(i, j))
        for source, target, _sign, _weight in self.state.check_messages:
            all_keys.add(self._sorted_edge_key(source, target))

        for key in all_keys:
            i, j = key
            wp = self.state.W_pos_social.get(key, 0.0)
            wt = self.state.W_working_trust.get(key, 0.0)
            wn = self.state.W_neg_social.get(key, 0.0)
            fi = self.state.belief_scores.get(i, 0.0)
            fj = self.state.belief_scores.get(j, 0.0)
            claim_conflict = 0.0
            for role, claimants in self.state.claims_by_role.items():
                if role in self.UNIQUE_ROLES and i in claimants and j in claimants:
                    claim_conflict += self.lambda_claim * self.claim_pair_weight
            message_residual = 0.0
            for source, target, sign, weight in self.state.check_messages:
                edge_key = self._sorted_edge_key(source, target)
                if edge_key != key:
                    continue
                source_score = self.state.belief_scores.get(source, 0.0)
                predicted = float(sign) * (1.0 + source_score) / 2.0
                if target == i:
                    residual = abs(fi - predicted)
                else:
                    residual = abs(fj - predicted)
                message_residual += self.lambda_check * weight * residual

            sign_conflict = min(wp, wn)
            working_conflict = min(wt, wn)
            endpoint_uncertainty = 1.0 - abs(fi * fj)
            q = (
                sign_conflict
                + 0.25 * working_conflict
                + 0.5 * endpoint_uncertainty
                + 0.2 * (wp + wn)
                + 0.08 * wt
                + 0.5 * claim_conflict
                + 0.3 * message_residual
            )
            edge_gap[key] = float(q)
        self.state.edge_gap = edge_gap

    def _compute_local_conflicts(self, max_subgraph_size: int = 3) -> None:
        scores = []
        for size in range(3, max_subgraph_size + 1):
            for nodes in combinations(self.players, size):
                score = self._subgraph_conflict_score(nodes)
                scores.append((tuple(nodes), float(score)))
        scores.sort(key=lambda x: x[1], reverse=True)
        self.state.local_conflicts = scores[:10]

    def _subgraph_conflict_score(self, nodes: Tuple[str, ...]) -> float:
        score = 0.0
        for i, j in combinations(nodes, 2):
            key = self._sorted_edge_key(i, j)
            fi = self.state.belief_scores.get(i, 0.0)
            fj = self.state.belief_scores.get(j, 0.0)
            wp = self.state.W_pos_social.get(key, 0.0)
            wt = self.state.W_working_trust.get(key, 0.0)
            wn = self.state.W_neg_social.get(key, 0.0)
            score += wp * (fi - fj) ** 2
            score += self.lambda_working_trust * wt * (fi - fj) ** 2
            score += self.beta_negative * wn * (fi + fj) ** 2
            score += 0.5 * min(wp, wn)
            score += 0.15 * min(wt, wn)
            for role, claimants in self.state.claims_by_role.items():
                if role in self.UNIQUE_ROLES and i in claimants and j in claimants:
                    score += self.lambda_claim * self.claim_pair_weight * (fi - fj) ** 2
            for source, target, sign, weight in self.state.check_messages:
                if target not in nodes:
                    continue
                if self._sorted_edge_key(source, target) != key:
                    continue
                predicted = float(sign) * (1.0 + self.state.belief_scores.get(source, 0.0)) / 2.0
                score += self.lambda_check * weight * (self.state.belief_scores.get(target, 0.0) - predicted) ** 2
        return score


class SignedBeliefGraphRuntime:
    def __init__(self, **solver_kwargs):
        self.solver_kwargs = solver_kwargs

    def run(
        self,
        players: List[str],
        events: List[SocialEvent],
        anchor_scores: Optional[Dict[str, float]] = None,
    ) -> BeliefGraphState:
        solver = SignedBeliefGraph(players=players, anchor_scores=anchor_scores, **self.solver_kwargs)
        return solver.build_from_events(events)
