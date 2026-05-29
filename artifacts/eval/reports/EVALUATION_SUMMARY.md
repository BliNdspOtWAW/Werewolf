# Evaluation Summary Clean

Scope:

- This file summarizes the whole current experiment repository based on `artifacts/eval/reports/all_runs`.
- Completed runs included: `28`
- Data sources:
  - `artifacts/eval/reports/all_runs/summary.json`
  - `artifacts/eval/reports/all_runs/tables/appearances.csv`
  - `artifacts/eval/reports/all_runs/tables/votes.csv`
  - `artifacts/eval/reports/all_runs/tables/role_predictions.csv`

Clean merge rule:

- `claude-sonnet-4.5` and `claude-sonnet-4-5-20250929` are merged into `claude-sonnet-4.5`
- `gpt-5.2` and `gpt-5.2-2025-12-11` are merged into `gpt-5.2`
- `deepseek-v3.2` stays as `deepseek-v3.2`

## Metric

### 1. Win Rate

#### 1.1 Overall

| Metric | Value |
|---|---:|
| Completed runs | 28 |
| Villager wins | 15 |
| Werewolf wins | 13 |
| Villager overall win rate | 53.57% (`15/28`) |
| Werewolf overall win rate | 46.43% (`13/28`) |

By merged model appearance:

| Model | Wins | Total | Win Rate |
|---|---:|---:|---:|
| claude-sonnet-4.5 | 29 | 58 | 50.00% |
| deepseek-v3.2 | 23 | 50 | 46.00% |
| gpt-5.2 | 34 | 60 | 56.67% |

#### 1.2 Role-Conditioned

| Model | Role | Wins | Total | Win Rate |
|---|---|---:|---:|---:|
| claude-sonnet-4.5 | seer | 6 | 10 | 60.00% |
| claude-sonnet-4.5 | villager | 12 | 20 | 60.00% |
| claude-sonnet-4.5 | werewolf | 6 | 19 | 31.58% |
| claude-sonnet-4.5 | witch | 5 | 9 | 55.56% |
| deepseek-v3.2 | seer | 3 | 8 | 37.50% |
| deepseek-v3.2 | villager | 5 | 16 | 31.25% |
| deepseek-v3.2 | werewolf | 12 | 17 | 70.59% |
| deepseek-v3.2 | witch | 3 | 9 | 33.33% |
| gpt-5.2 | seer | 6 | 10 | 60.00% |
| gpt-5.2 | villager | 13 | 20 | 65.00% |
| gpt-5.2 | werewolf | 8 | 20 | 40.00% |
| gpt-5.2 | witch | 7 | 10 | 70.00% |

#### 1.3 Side-Conditioned

| Model | Side | Wins | Total | Win Rate |
|---|---|---:|---:|---:|
| claude-sonnet-4.5 | evil | 6 | 19 | 31.58% |
| claude-sonnet-4.5 | good | 23 | 39 | 58.97% |
| deepseek-v3.2 | evil | 12 | 17 | 70.59% |
| deepseek-v3.2 | good | 11 | 33 | 33.33% |
| gpt-5.2 | evil | 8 | 20 | 40.00% |
| gpt-5.2 | good | 26 | 40 | 65.00% |

### 2. Vote Accuracy

#### 2.1 Good-Side Rate Acc

Manual recalculation from merged `votes.csv`:

| Metric | Value |
|---|---:|
| Claude votes total | 81 |
| Claude votes on evil targets | 34 |
| Claude vote-to-evil rate | 41.98% (`34/81`) |
| GPT votes total | 90 |
| GPT votes on evil targets | 45 |
| GPT vote-to-evil rate | 50.00% (`45/90`) |
| DeepSeek votes total | 73 |
| DeepSeek votes on evil targets | 21 |
| DeepSeek vote-to-evil rate | 28.77% (`21/73`) |

Reference evil-target / good-target directions:

| Model | Votes on Good | Votes Total | Vote-to-Good Rate |
|---|---:|---:|---:|
| claude-sonnet-4.5 | 41 | 81 | 50.62% |
| deepseek-v3.2 | 28 | 73 | 38.36% |
| gpt-5.2 | 41 | 90 | 45.56% |

### 3. Role Prediction Accuracy

Manual recalculation from merged `role_predictions.csv`:

| Metric | Value |
|---|---:|
| All snapshots total | 2983 |
| Correct predictions | 783 |
| Role prediction accuracy, all snapshots | 26.25% (`783/2983`) |
| Non-`uncertain` predictions total | 1162 |
| Correct non-`uncertain` predictions | 783 |
| Role prediction accuracy, non-`uncertain` only | 67.38% (`783/1162`) |
| Non-`uncertain` coverage | 38.95% (`1162/2983`) |

By merged predictor model:

| Model | Correct | Non-`uncertain` | Total | Non-`uncertain` Accuracy | Coverage |
|---|---:|---:|---:|---:|---:|
| claude-sonnet-4.5 | 210 | 272 | 937 | 77.21% | 29.03% |
| deepseek-v3.2 | 145 | 167 | 960 | 86.83% | 17.40% |
| gpt-5.2 | 428 | 723 | 1086 | 59.20% | 66.57% |

## 4. Configuration Overview of the 28 Runs

### 4.1 Global Structure

| Item | Value |
|---|---:|
| Total completed runs | 28 |
| Player count | All runs are 6-player games |
| Main play modes | `mirror_self_play`, `cross_play`, `camp_pairwise_cross_play` |
| Role templates observed | `6players_1`, `6players_2`, `6players_3` |

### 4.2 Smoke Self-Play Runs

| Experiment ID | Runs | Mode | Model | Role Templates | Game IDs |
|---|---:|---|---|---|---|
| `smoke_gpt52_selfplay_v1` | 1 | mirror self-play | GPT-5.2 self-play | `6players_1` | `5310` |
| `smoke_claudesonnet45_selfplay_v1` | 1 | mirror self-play | Claude Sonnet 4.5 self-play | `6players_1` | `5330` |
| `smoke_deepseekv3_selfplay_v1` | 1 | mirror self-play | DeepSeek v3.2 self-play | `6players_1` | `5320` |

### 4.3 Smoke Cross-Play Runs

| Experiment ID | Runs | Mode | Variant | Role Templates | Game IDs |
|---|---:|---|---|---|---|
| `smoke_crossplay_3models_parallel3_v1` | 3 | cross-play | `mix_3_models_core` | `6players_1`, `6players_2`, `6players_3` | `5500`, `5501`, `5502` |

This 3-run block is the mixed-model cross-play smoke test among the core model pool.

### 4.4 Camp-Pairwise Cross-Play Runs

All remaining runs are 6-player camp-pairwise cross-play experiments where one model family is assigned to the evil camp and another to the good camp.

| Experiment ID | Runs | Camp Assignment / Variants | Role Templates | Game IDs |
|---|---:|---|---|---|
| `temp_camp_pairwise_v1` | 2 | `evil:gpt-5.2 | good:claude-sonnet-4.5` | `6players_1`, `6players_3` | `5600`, `5602` |
| `temp_camp_pairwise_gpt_evil_vs_claude_good_v1` | 3 | `evil:gpt-5.2 | good:claude-sonnet-4.5` | `6players_1`, `6players_2`, `6players_3` | `5700`, `5701`, `5702` |
| `temp_camp_pairwise_gpt_evil_vs_deepseek_good_v1` | 3 | `evil:gpt-5.2 | good:deepseek-v3.2` | `6players_1`, `6players_2`, `6players_3` | `6100`, `6101`, `6102` |
| `temp_camp_pairwise_claude_evil_vs_gpt_good_v1` | 4 | `evil:claude-sonnet-4.5 | good:gpt-5.2` | `6players_1`, `6players_2`, `6players_3` | `5601`, `6200`, `6201`, `6202` |
| `temp_camp_pairwise_deepseek_evil_vs_gpt_good_v1` | 2 | `evil:deepseek-v3.2 | good:gpt-5.2` | `6players_1`, `6players_3` | `5600`, `5602` |
| `temp_camp_pairwise_deepseek_evil_vs_gpt_good_v2` | 2 | `evil:deepseek-v3.2 | good:gpt-5.2` | `6players_1`, `6players_3` | `6300`, `6302` |
| `temp_camp_pairwise_claude_evil_vs_deepseek_good_v1` | 6 | both directions: `evil:claude-sonnet-4.5 | good:deepseek-v3.2` and `evil:deepseek-v3.2 | good:claude-sonnet-4.5` | `6players_1`, `6players_2`, `6players_3` | `5800`, `5801`, `5802`, `5900`, `5901`, `5902` |

### 4.5 What These 28 Runs Actually Cover

In plain terms, the current repository-wide evaluation consists of:

- 3 single-model self-play smoke runs: one each for GPT-5.2, Claude Sonnet 4.5, and DeepSeek v3.2.
- 3 mixed-model cross-play smoke runs using the core 3-model setup.
- 22 camp-pairwise cross-play runs comparing GPT, Claude, and DeepSeek in evil-vs-good assignments across the `6players_1`, `6players_2`, and `6players_3` role templates, with a few experiments missing one template and one Claude-vs-DeepSeek block covering both camp directions.

### 4.6 Important Exclusion

- The 9-player experiment `temp_camp_pairwise_single_9p_gpt_vs_claude_v1` is not part of these 28 completed runs because it currently has `0` completed evaluation runs.
