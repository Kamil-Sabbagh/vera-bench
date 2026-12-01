# Held-Out Implicit-Phrasing Brief (15 minutes, one person)

**Why:** the benchmark tests whether systems can detect that a rule clause *refers to
another rule* when no section number is given. Our detector uses trigger phrasings the
benchmark author wrote — so the existing "held-out" test set, also written by the same
author, is not fully independent. **You** writing the sentences makes the test honest.

**Important: do NOT look at `games_bench/v4h_eval.py` or `v4h_gen.py` before writing**
(they contain the detector's trigger phrases; seeing them would defeat the purpose).

## Your task
Write **10–20 single sentences**. Each sentence must, in your own natural wording:

1. name a misdeed during a game/contest (anything: cheating, damaging a rival's work,
   ignoring an official's instruction — invent freely), and
2. say that the offender receives **the punishment that the rulebook defines
   elsewhere** — **without** using a section number and **without** naming the
   specific punishment.

Think: how would a rulebook say "doing X gets you the standard penalty" in ten
different ways? Vary the verbs and constructions as much as you can. Use the
placeholders `{offense}` and `{actor}` (player) where natural, or write concrete
sentences and we'll generalize them.

**Two examples of the *shape* (do not copy their wording — write your own):**
- "Anyone caught {offense} faces the same consequences the rules lay down for foul play."
- "{offense} costs the {actor} dearly: the rulebook's usual response to misconduct applies."

## Where to put them
Append your sentences, one per line, to a new file:
`games_bench/data/iaa/heldout_phrasings_external.txt`

Then tell the maintainer; the detector's recall on your sentences will be measured by
a committed script and reported verbatim — whatever the number is.
