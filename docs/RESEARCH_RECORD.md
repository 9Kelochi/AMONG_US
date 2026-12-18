# Research record — final V5 project

This record is based on the original files included in the student's uploaded project archive. It is not a finished 15-page report. The authoritative numeric sources are `../results/experiment_index.csv`, the original per-version `summary.json` files, the model metrics and the raw experiment logs. Keep the report's claims limited to the evidence below.

## Research question and implementation

Can reinforcement learning improve strategic communication and game-winning performance in a multi-agent social deduction environment?

- Engine: open-source SocialDeductionLLM `StringAmogus`, a grid-based simulator. The copy and license in `opensource/` are unchanged from the supplied archive. The agents, model, diagnostic scripts, experiments and replay viewer are custom-developed with AI assistance.
- Dataset: AmongUs-X meeting logs. Preprocessing records 8,720 logs seen, 12,174 retained meetings and 164,217 retained turns across train/validation/test splits. These are preprocessing statistics, not the number of examples actually used by supervised learning. Split assignment uses a hash of the source parent group. The raw dataset is missing from this ZIP; processed data and statistics are included.
- Supervised speaker: randomly initialized GRU encoder-decoder with role conditioning; 6,000-token vocabulary, embedding 128, hidden size 192, context limit 320, reply limit 100. Detector: bag-of-words neural classifier trained with role labels; the classifier input uses public speech, not true target roles. The checkpoint metadata identifies epoch 5, and five epochs are recorded in history.
- Supervised training examples: 118,539 train; 16,660 validation; 13,199 test. Held-out detector accuracy 92.70%, balanced accuracy 91.15%, F1 0.8788, speaker perplexity 7.7169. These are AmongUs-X held-out metrics, not game-environment accuracy. Source: `models/metrics.json`, `models/history.json`, `models/agent.pt`.
- Q-learning: compact state of capped living-player count, own-turn indicator, capped public accusation pressure; five strategy labels (unfiltered, defend, accuse, grounding filter, silent), four generated candidates per decision. Strategy labels can realize identical messages. Alpha 0.2, gamma 0.9, epsilon 1.0 to 0.1. V1/V5 reward = 2 × raw discussion reward / initial crew count plus terminal +1 win, -1 crew win, 0 timeout. V2 evaluated alternative reward shaping using actual meeting survival, crew ejections and votes against the impostor. The neural weights remain frozen during tabular training.

## Formal experiment history

| Version | Training games | Evaluation games | Main finding | Evaluation seeds |
|---|---:|---:|---|---|
| V1 | 200 | 400 | Q-learning 3% wins vs random 7%; discussion reward 0.1242 vs 0.0730. No win-rate improvement demonstrated. | 20000–20099 |
| V2 | 200 | 500 | On fresh matched seeds V1 7% vs V2 3%; increased defensive behavior, no significant win-rate improvement. | 30000–30099 |
| V3 | 0 | 200 | Greedy vs isolated kill 6% vs 2%; nonwitness votes against impostor about 95% in both. | 40000–40099 |
| V4 | 0 | 400 | Original 10%, role mask 64%, grounded 75%, combined 73%; strong effects of language architecture with frozen Q-table. | 50000–50099 |
| V5 | 2,000 | 2,400 | New Q-learning outperformed random strategy in both revised architectures. | 70000–70299 |
| **Total** | **2,400** | **3,900** | **6,300 formal game runs** | |

Initial baseline games, smoke tests and demo replays are excluded. `agent_results.jsonl` and `baseline_neural.jsonl` are byte-identical copies, retained for archival completeness. Repeated seeds across experimental conditions are intentional paired comparisons, not unique independent seeds. Formal logs have been checked for record counts, ordered seed ranges and agreement with summary win rates and discussion rewards.

## V5 final results (300 games per condition)

| Condition | Role mask wins/rate | Grounded wins/rate |
|---|---:|---:|
| Unfiltered | 180/300 (60.00%) | 196/300 (65.33%) |
| Random strategy | 164/300 (54.67%) | 186/300 (62.00%) |
| Frozen V1 Q-table | 178/300 (59.33%) | 224/300 (74.67%) |
| Newly trained V5 Q-table | 186/300 (62.00%) | 228/300 (76.00%) |

The primary comparisons were newly trained Q vs random selection within each architecture. Role masking: +7.33 percentage points, Holm-adjusted p=0.0183161. Grounded: +14.00 percentage points, adjusted p=6.51306e-9. Exact paired McNemar tests, matched initial seeds. Each architecture trained on 1,000 episodes (60000–60999) from an empty Q-table. The final checkpoints contain 2,094 and 2,062 Q-updates, respectively. All compared conditions use the same neural checkpoint and original game engine. The grounded architecture applies the hybrid GRU-intent/observation-template realization to both roles. Role masking changes only the impostor's speech-conditioning role to crewmate; actual role stays private and unchanged.

Grounded V5 also exceeded unfiltered response selection in observed win rate (76% vs 65.33%, exploratory paired p=1.94e-8). V5 did not significantly outperform the frozen V1 Q-table in win rate within either architecture. Do not equate V4's architectural improvement with the causal effect of RL.

## Limitations

- One trained Q-table per V5 architecture; multiple independent training runs are needed to quantify training variability.
- The original detector was not trained on grid-grounded template dialogue. High performance in the grounded setting could partly reflect detector distribution mismatch, not broadly generalizable deception.
- The ungrounded neural model produces old-map references and inconsistent speech. Grounded templates avoid selected detected text errors but are repetitive; automatic checks do not prove all claims are accurate.
- Strategy labels can produce the same realized statement, limiting effective action diversity. The compact state is partially observable and the system is not a general conversational LLM.
- Meeting survival and vote fractions are descriptive and votes from the same game are not independent. Statistical significance refers to the observed paired simulated runs, not humans.
- The original training hardware/software versions were not fully recorded. CPU/GPU numerical differences may affect exact reproducibility. The raw dataset is not included; source citation/license/version need confirmation.

## Presentation

The primary replay is `replays/grounded_q_new_71000.html`: the impostor survives a vote and wins in 104 engine steps. The other three saved replays are illustrative comparisons, not the basis for the reported aggregate win rates. Use the final V5 evaluation table for the main evidence and the V1–V4 progression to explain why architecture changes were necessary. The deliverables still to be written are the 15-page report and 7-minute presentation; neither is represented as completed by this source organization step.
