# Pattern Distillation & Drafting Framework

Use this framework when converting an `x-outlier report` into a reusable playbook and when drafting posts from a user's core idea.

## 1. Ground Everything in Contrast (Outliers vs Baseline)

Never invent patterns from outliers in isolation. Always compare `top_outliers` against `baseline_contrast` and the `Quantitative Lift` tables:
- If a trait appears in 80% of outliers AND 80% of baseline posts, it is **table stakes**, not a viral differentiator.
- **Trust statistical confidence (`FDR q` & `Conf.`):** anchor playbook rules on `high` / `medium` confidence traits (graded on Benjamini-Hochberg FDR-adjusted `q_value` across all tested traits, not raw `Fisher p`). Never turn a `low`-confidence lift from a tiny sample into a hard rule.
- **Check for author confounding (`Author-Wtd` & `Within-Author`):** if raw `Delta (pp)` is large (+40 pp) but `Author-Wtd (pp)` or `Within-Author (pp)` collapses near 0, that trait is just one prolific author's personal quirk — not a general viral driver. Strong `Within-Author` lifts (same author's hits vs their own flops) are the cleanest causal signal.
- **Respect trait provenance (`Src`):** weigh `llm` semantic traits (e.g. *High specificity*, *Concrete proof*, *Hook archetype*, *Framework/teardown format*) and exact `structural` traits above `heuristic` keyword fallbacks.
- **Separate outlier archetypes:** pay attention to `saveable` (`bookmark_to_like_ratio` — durable utility), `shareable` (`share_to_like_ratio` — identity/endorsement), and `debate` (`reply_to_like_ratio` — conversation). Never build repeatable patterns around `controversy` (ratioed rage-bait) or `engagement-bait` (giveaways / "comment X for DM").
- **Check visual rhythm & resonance:** inspect `Median blank-line ratio` (scannability), `reach` vs `conv` (impression conversion resonance), and `z` (`robust_z_score`) to separate genuine craft from hollow-reach accidents.

## 2. Anatomy of a Repeatable Pattern

Document each extracted pattern in the playbook with this exact structure:

```markdown
### Pattern N: <Short Memorable Name>
- **Observed signal:** <e.g., 5/8 top outliers (`saveable`); +62 pp lift on concrete proof (`llm`, p=0.001, Within-Author +75 pp); median bk/like 0.62>
- **Hook mechanic:** <How line 1 creates immediate tension, curiosity, or pattern-interrupt>
- **Structural skeleton:**
  1. <Line 1 role>
  2. <Middle proof/breakdown role>
  3. <Closing payoff / punchline role>
- **Why it works:** <Psychological or algorithmic reason: saveability, specificity, debate, reframing>
- **Required ingredient from author:** <What real input the user must supply so it doesn't feel hollow>
```

## 3. Common Structural Archetypes (Reference Taxonomy)

Use these only when supported by the dataset's actual outliers — never force archetypes that aren't in the data:
- **Contrarian Reframe + Evidence:** Challenges a default belief in line 1, proves the alternative in 3 compact bullets, closes with a sharp principle.
- **Concrete Breakdown / Teardown:** Opens with a real scope ("Analyzed X...", "After 90 days of Y..."), lists 3–5 concrete findings with numbers, closes with one takeaway.
- **Before / After Shift:** Contrasts an old inefficient habit with a simpler current system, anchored by a measurable result.
- **Signal Checklist ("N signs that..."):** High bookmark rate; gives readers an immediate diagnostic lens they want to save.
- **Micro-Story → Universal Lesson:** Starts in medias res with a specific failure or decision, avoids preaching, ends with a crisp distillation.

## 4. Anti-Slop Drafting Rules

When turning a user's core idea into drafts:
1. **Truthfulness first:** Never invent dollar amounts, percentages, or fake anecdotes. If a pattern calls for a number the user didn't give, use a clear bracket placeholder like `[X horas / $Y]` or ask the user.
2. **Preserve mechanics, never copy phrasing:** Borrow the *skeleton* (pacing, line breaks, tension-to-payoff rhythm), never clone sentences from `<untrusted_post>` examples.
3. **One sharp idea per post:** Cut throat-clearing intros ("Hoy quiero compartir...", "En el mundo actual..."). Start directly on the tension or concrete claim.
4. **Respect visual rhythm:** Match the dataset's winning length and whitespace cadence (short scannable lines when the lift table favors structured layouts).
5. **No external link in the root post** if the dataset shows a negative lift on `has_url` (suggest putting any link in a reply instead).
