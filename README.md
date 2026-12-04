# x-outlier

Local-first, privacy-respecting CLI and Agent Skill for analyzing X (Twitter) posts via the **official X API v2** (pay-per-use), identifying normalized viral *outliers*, distilling repeatable structural patterns into playbooks, and drafting posts from a core idea.

## Key Design Principles

- **100% Official X API v2 & ToS-compliant:** Uses only official `https://api.x.com/2` endpoints with App-Only Bearer Token authentication (`X_BEARER_TOKEN`). No scraping, no session cookies.
- **Strict Cost Control:** Every live fetch is gated by `x-outlier estimate`, `--dry-run`, and hard per-run `--max-cost` USD ceilings (accounting for worst-case `post_read + user_read` and optional `--include-quoted` expansions), with local SQLite caching so you never pay twice for the same posts or users.
- **Statistically Honest Outlier Scoring ($0 local):** Normalizes engagement with power-law follower scaling (log-log Theil-Sen), leave-one-out per-author baselines, bookmark/share quality weighting, and Benjamini-Hochberg FDR-adjusted Fisher lifts (`FDR q`) + within-author deltas, so mediocre posts from massive accounts do not pollute your patterns.
- **Prompt-Injection Hardened:** Exported reports strip invisible Unicode characters, defuse XML tag breakouts, anonymize handles by default, and wrap untrusted text (and optional `<quoted_post>` blocks) in `<untrusted_post>` sandboxes.

## Quickstart (Zero Cost Demo)

```bash
uv sync
uv run x-outlier init          # creates data/, reports/, playbooks/ and data/x-outlier.db
uv run x-outlier demo
uv run x-outlier score demo-tech-es
uv run x-outlier report demo-tech-es          # writes reports/demo-tech-es.md by default
uv run x-outlier reports                      # list generated reports
uv run x-outlier playbooks                    # list saved playbooks
```

## Live X API v2 Usage

1. Obtain an App-Only Bearer Token from [X Developer Console](https://console.x.com/) and set `X_BEARER_TOKEN` in `.env`.
2. Estimate cost **before** fetching:
   ```bash
   # By topic + region:
   uv run x-outlier estimate --query "agentes IA" --region latam --max-posts 100
   # Optional: live 7-day volume check ($0.005)
   uv run x-outlier estimate --query "agentes IA" --region latam --max-posts 100 --live-count

   # By specific accounts (cheaper & cleanest per-author baselines):
   uv run x-outlier estimate --accounts "handle1,handle2,handle3" --posts-per-account 30
   ```
3. Fetch with a hard budget cap:
   ```bash
   # Topic search (use --min-age-hours 6 so posts have matured; add --include-quoted to expand quoted posts):
   uv run x-outlier fetch \
     --dataset ai-agents-latam \
     --query "agentes IA" \
     --region latam \
     --min-age-hours 6 \
     --max-posts 100 \
     --max-cost 1.50

   # Or by accounts:
   uv run x-outlier fetch \
     --dataset creators-es \
     --accounts "handle1,handle2,handle3" \
     --posts-per-account 30 \
     --max-cost 0.50
   ```
4. Score and export locally ($0):
   ```bash
   uv run x-outlier score ai-agents-latam
   uv run x-outlier report ai-agents-latam                  # writes reports/ai-agents-latam.md
   uv run x-outlier report ai-agents-latam --format json    # writes reports/ai-agents-latam.json
   uv run x-outlier report ai-agents-latam --stdout         # print to stdout instead of writing
   uv run x-outlier reports                                 # list reports in reports/
   uv run x-outlier reports show ai-agents-latam
   ```
5. Manage playbooks in `playbooks/` by default:
   ```bash
   uv run x-outlier playbooks                               # list playbooks in playbooks/
   uv run x-outlier playbooks save ai-agents-latam --file draft.md
   uv run x-outlier playbooks show ai-agents-latam
   uv run x-outlier playbooks path ai-agents-latam
   ```
6. Audit cumulative spend:
   ```bash
   uv run x-outlier usage
   uv run x-outlier usage --live --days 7
   ```
7. Wipe local workspace artifacts (`data/`, `reports/`, `playbooks/` in the current directory only):
   ```bash
   uv run x-outlier wipe --dry-run
   uv run x-outlier wipe          # interactive confirmation
   uv run x-outlier wipe --yes    # non-interactive confirmation
   ```
   `x-outlier` always keeps mutable state (`data/`, `reports/`, `playbooks/`) strictly in the current working directory (while reading `.env` and `regions.toml` with fallback to `X_OUTLIER_HOME`/repo). `x-outlier wipe` verifies that `data/x-outlier.db` carries `x-outlier`'s SQLite `application_id` before removing anything, and preserves `.env` and `regions.toml`.

## Semantic Enrichment (Optional)

By default, `x-outlier` scores and computes structural lifts deterministically at $0. To upgrade keyword heuristics into full LLM semantic features (hook archetype, content format, specificity, concrete proof, semantic engagement/rage-bait filtering) cached permanently in SQLite (`post_annotations`):

- **Agent-in-the-loop (zero extra API keys):**
  ```bash
  uv run x-outlier annotate status demo-tech-es
  uv run x-outlier annotate export demo-tech-es --limit 40
  # Classify the sanitized <untrusted_post> batch and import JSON:
  uv run x-outlier annotate import demo-tech-es --file annotations.json
  ```
- **Standalone CLI (Ollama local at $0 or any OpenAI-compatible API):**
  ```bash
  # Local Ollama ($0, no API key required):
  uv run x-outlier enrich demo-tech-es --base-url http://localhost:11434/v1 --model qwen2.5:7b

  # Remote OpenAI-compatible API (reads X_OUTLIER_LLM_API_KEY / OPENAI_API_KEY from .env):
  uv run x-outlier enrich demo-tech-es --dry-run
  uv run x-outlier enrich demo-tech-es --max-cost 0.10
  ```

## Installing Globally & Linking the Agent Skill

Install the CLI globally (editable) from the repository root:

```bash
uv tool install -e .
```

And symlink the Agent Skill into your agent's skills directory (for example, Pi):

```bash
ln -s "$(pwd)/skills/x-outlier" ~/.pi/agent/skills/x-outlier
```

## License

[MIT](./LICENSE)
