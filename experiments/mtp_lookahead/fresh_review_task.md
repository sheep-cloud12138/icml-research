# Fresh Blind Review Task

You are a new review coordinator with no prior conversation context.

Use the skill at:

`C:/Users/19072/.codex/skills/paper-blind-review/SKILL.md`

Read it completely before doing anything. Follow its protocol and read every
directly required reference, script, or schema.

## Scope

- Work under `D:/Desktop/icml/experiments/mtp_lookahead`.
- The candidate paper is `D:/Desktop/icml/experiments/mtp_lookahead/paper.pdf`.
- The four formal comparator papers are in
  `D:/Desktop/icml/experiments/mtp_lookahead/blind_review_source`.
- Do not read or reuse any existing `reviewer*.json`, `review_summary*`,
  `review_report.md`, or prior quality conclusions. Run a genuinely new review.
- Do not modify the candidate paper or its experiments.

## Required workflow

1. Verify that the candidate is the current PDF and that all four comparators
   are formally published ICML papers. Use the skill's comparator validator.
2. Create a completely new `fresh_blind_review_room/` and a source mapping
   named `fresh_private_mapping.csv`. The mapping must stay outside the review
   room.
3. Uniformly anonymize the five papers, randomly assign fresh A--E IDs, and
   freeze all five anonymous manuscripts before any scoring. Reviewers must
   not see titles, authors, venues, source paths, mapping, prior reviews, or
   the identity of the candidate.
4. Use the skill's `REVIEW_TASK.md` format and scoring dimensions.
5. Use two genuinely fresh reviewer processes with no parent conversation
   history:
   - methods and statistics;
   - domain mechanism.

   The collaboration sub-agent interface in this environment can lose task
   bodies. Therefore, use two separate local `codex exec --ephemeral`
   processes instead. Give each process only its isolated review directory,
   the role instructions, and the exact schema/output path. Do not pass this
   coordinator prompt, the mapping, prior results, or any target hint.

   Best practice: copy only `REVIEW_TASK.md` and the five anonymous manuscripts
   into a temporary reviewer directory. Launch each process with
   `D:/Desktop/icml/experiments/mtp_lookahead/fresh-codex.ps1 -ReviewDir <temp-dir>`
   and pipe the short role prompt through stdin. The wrapper applies a
   temporary compatible model-catalog override, starts an ephemeral Codex
   process, and does not alter the user's global configuration. Have each
   reviewer write `fresh_reviewer_1.json` or `fresh_reviewer_2.json` inside
   its temporary reviewer directory. Copy only the resulting review JSON back.
6. Check that each reviewer read all five papers and that each result conforms
   to the skill's JSON schema. A process that only received global settings,
   did not read the manuscripts, or produced no scores is invalid. Do not
   fabricate or repair scores.
7. Aggregate the two valid reviews only after both are frozen, using the
   skill's `aggregate_reviews.py`, and then reveal the target mapping.
8. Write these outputs under `D:/Desktop/icml/experiments/mtp_lookahead`:
   - `fresh_reviewer_1.json`
   - `fresh_reviewer_2.json`
   - `fresh_review_summary.json`
   - `fresh_review_summary.md`

## Final response

Report the candidate's mean-score rank, score range, each reviewer's
recommendation, common blocking issues, dimension gaps against the published
ICML median, and review limitations. If isolated reviewer execution fails,
report the exact blocker and stop. Do not invent a result.
