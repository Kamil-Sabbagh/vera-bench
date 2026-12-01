"""Hard-tier difficulty ladder — no-API invariants (see docs/V4_DIFFICULTY_AND_RETRIEVAL_DEPTH.md).

1. gold verifies at every tier (constructed value == derived gold at the asked date);
2. STRUCTURE-HOLDS: retrieval lands on the entry clause, the transitive structured systems
   (iter/induced/oracle) resolve the explicit chain + version >=95%, while FAIR+ (1-hop) and
   date-blind fail — so we never ship a misleading "structure holds" claim;
3. RETRIEVAL mechanism: version-blind recall of the in-force version degrades with amendment
   depth while version-aware recall stays perfect.
None of these call an LLM.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_hardtier_gold_verifies():
    from games_bench.v4_hardtier import build_hard_games, verify, TIERS
    for tier, H, A in TIERS:
        assert verify(build_hard_games(tier, H, A, n=8)) == [], f"gold mismatch in {tier}"


def test_structure_holds_and_shortcuts_fail():
    from games_bench.v4_hardtier_eval import run
    out = run(use_llm=False, n=8)
    for t in out["tiers"]:
        assert t["located_entry"] == t["n"], f"{t['tier']}: retrieval missed entry clause"
        for s in ("iter", "induced", "oracle"):
            acc = t[s][1] / t[s][0]
            assert acc >= 0.95, f"{t['tier']}: structured system {s} only {acc:.2f} (chain > max_h?)"
        assert t["fair"][1] / t["fair"][0] <= 0.10, f"{t['tier']}: FAIR+ 1-hop should fail on depth"
        assert t["dateblind"][1] / t["dateblind"][0] <= 0.10, f"{t['tier']}: date-blind should fail as-of"


def test_retrieval_recall_degrades_with_depth():
    import random
    from games_bench.evaluate import make_encoder
    import scripts.retrieval_probe as rp
    enc, (qp, pp) = make_encoder("all-MiniLM-L6-v2")
    rng = random.Random(1)

    def recall(A, policy, n=40):
        hit = 0
        for _ in range(n):
            it = rp._gen(rng, A)
            hit += int(any(c["e"] == it["estar"] for c in rp._retrieve(it, enc, qp, pp, policy)))
        return hit / n

    assert recall(2, "version_aware") == 1.0 and recall(14, "version_aware") == 1.0
    assert recall(2, "naive") > recall(14, "naive"), "naive recall must degrade with depth"
    assert recall(14, "naive") < 0.6, "naive recall should be clearly degraded at depth-14"
