from itertools import combinations
def canonical_preference_pairs(records: list) -> dict:
    """
    Returns a dict with pairs: a list of prompt_id, winner_id, loser_id dictionaries.
    """
    pairs = []

    for record in records:
        # sorted() returns a new list, so the input order is preserved
        ranked = sorted(record["candidates"], key=lambda c: c["rank"])

        for winner, loser in combinations(ranked, 2):
            pairs.append({
                "prompt_id": record["prompt_id"],
                "winner_id": winner["id"],
                "loser_id": loser["id"],
            })

    return {"pairs": pairs}
