# outlier

Local-first, privacy-respecting CLI and Agent Skill for analyzing X (Twitter) posts via the **official X API v2** (pay-per-use), identifying normalized viral *outliers*, distilling repeatable structural patterns into playbooks, and drafting posts from a core idea.

## Key Design Principles

- **100% Official X API v2 & ToS-compliant:** Uses only official `https://api.x.com/2` endpoints with App-Only Bearer Token authentication (`X_BEARER_TOKEN`). No scraping, no session cookies.
- **Strict Cost Control:** Every live fetch is gated by `outlier estimate`, `--dry-run`, and hard per-run `--max-cost` USD ceilings, with local SQLite caching so you never pay twice for the same posts or users.
- **Statistically Honest Outlier Scoring ($0 local):** Normalizes engagement against follower scale and each author's own median (when available) + bookmark/share quality weighting, so mediocre posts from massive accounts do not pollute your patterns.
- **Prompt-Injection Hardened:** Exported reports strip invisible Unicode characters, defuse XML tag breakouts, anonymize handles by default, and wrap untrusted text in `<untrusted_post>` sandboxes.

## Quickstart (Zero Cost Demo)

```bash
uv sync
uv run outlier init          # creates data/, reports/, playbooks/ and data/outlier.db
uv run outlier demo
uv run outlier score demo-tech-es
uv run outlier report demo-tech-es          # writes reports/demo-tech-es.md by default
uv run outlier reports                      # list generated reports
uv run outlier playbooks                    # list saved playbooks
```

## Live X API v2 Usage

1. Obtain an App-Only Bearer Token from [X Developer Console](https://console.x.com/) and set `X_BEARER_TOKEN` in `.env`.
2. Estimate cost **before** fetching:
   ```bash
   uv run outlier estimate --query "agentes IA" --region latam --max-posts 100
   # Optional: live 7-day volume check ($0.005)
   uv run outlier estimate --query "agentes IA" --region latam --max-posts 100 --live-count
   ```
3. Fetch with a hard budget cap:
   ```bash
   uv run outlier fetch \
     --dataset ai-agents-latam \
     --query "agentes IA" \
     --region latam \
     --max-posts 100 \
     --max-cost 1.50
   ```
4. Score and export locally ($0):
   ```bash
   uv run outlier score ai-agents-latam
   uv run outlier report ai-agents-latam                  # writes reports/ai-agents-latam.md
   uv run outlier report ai-agents-latam --format json    # writes reports/ai-agents-latam.json
   uv run outlier report ai-agents-latam --stdout         # print to stdout instead of writing
   uv run outlier reports                                 # list reports in reports/
   uv run outlier reports show ai-agents-latam
   ```
5. Manage playbooks in `playbooks/` by default:
   ```bash
   uv run outlier playbooks                               # list playbooks in playbooks/
   uv run outlier playbooks save ai-agents-latam --file draft.md
   uv run outlier playbooks show ai-agents-latam
   uv run outlier playbooks path ai-agents-latam
   ```
6. Audit cumulative spend:
   ```bash
   uv run outlier usage
   uv run outlier usage --live --days 7
   ```
7. Wipe local workspace artifacts (`data/`, `reports/`, `playbooks/` in the current directory only):
   ```bash
   uv run outlier wipe --dry-run
   uv run outlier wipe          # interactive confirmation
   uv run outlier wipe --yes    # non-interactive confirmation
   ```
   `outlier` always keeps mutable state (`data/`, `reports/`, `playbooks/`) strictly in the current working directory (while reading `.env` and `regions.toml` with fallback to `OUTLIER_HOME`/repo). `outlier wipe` verifies that `data/outlier.db` carries Outlier's SQLite `application_id` before removing anything, and preserves `.env` and `regions.toml`.

## Semantic Enrichment (Optional)

By default, Outlier scores and computes structural lifts deterministically at $0. To upgrade keyword heuristics into full LLM semantic features (hook archetype, content format, specificity, concrete proof, semantic engagement/rage-bait filtering) cached permanently in SQLite (`post_annotations`):

- **Agent-in-the-loop (zero extra API keys):**
  ```bash
  uv run outlier annotate status demo-tech-es
  uv run outlier annotate export demo-tech-es --limit 40
  # Classify the sanitized <untrusted_post> batch and import JSON:
  uv run outlier annotate import demo-tech-es --file annotations.json
  ```
- **Standalone CLI (Ollama local at $0 or any OpenAI-compatible API):**
  ```bash
  # Local Ollama ($0, no API key required):
  uv run outlier enrich demo-tech-es --base-url http://localhost:11434/v1 --model qwen2.5:7b

  # Remote OpenAI-compatible API (reads OUTLIER_LLM_API_KEY / OPENAI_API_KEY from .env):
  uv run outlier enrich demo-tech-es --dry-run
  uv run outlier enrich demo-tech-es --max-cost 0.10
  ```

## Linking the Agent Skill to Pi

When ready to expose the `outlier` skill to Pi:

```bash
ln -s /home/carlosreyesweb/repos/personal/outlier/skills/outlier ~/.pi/agent/skills/outlier
```
