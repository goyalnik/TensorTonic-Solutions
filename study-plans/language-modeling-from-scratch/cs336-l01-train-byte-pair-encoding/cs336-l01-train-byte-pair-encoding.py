from collections import Counter
from heapq import heappush, heappop

def train_bpe(corpus: list[str], vocab_size: int) -> dict:
    """
    Returns a dictionary of learned vocab entries and ordered merges.
    """
    seqs = [list(text.encode("utf-8")) for text in corpus]
    token_bytes = {i: bytes([i]) for i in range(256)}
    vocab, merges = [], []
 
    counts = Counter()
    where = {}  # pair -> indices of strings that may contain it
    for k, seq in enumerate(seqs):
        for pair in zip(seq, seq[1:]):
            counts[pair] += 1
            where.setdefault(pair, set()).add(k)
 
    def rank(token):
        # Smaller rank means lexicographically greater bytes (for the min-heap).
        return tuple(255 - b for b in token_bytes[token]) + (256,)
 
    heap = []
 
    def push(pair):
        if counts[pair] > 0:
            heappush(heap, (-counts[pair], rank(pair[0]), rank(pair[1]), pair))
 
    for pair in counts:
        push(pair)
 
    new_id = 256
    while new_id < vocab_size and heap:
        negative_count, _, _, pair = heappop(heap)
        if -negative_count != counts[pair]:
            continue  # stale entry
 
        left, right = pair
        token_bytes[new_id] = token_bytes[left] + token_bytes[right]
        vocab.append([new_id, list(token_bytes[new_id])])
        merges.append([left, right, new_id])
 
        changed = set()
        for k in where[pair]:
            seq = seqs[k]
            merged, i = [], 0
            while i < len(seq):
                if i + 1 < len(seq) and seq[i] == left and seq[i + 1] == right:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(seq[i])
                    i += 1
            if len(merged) == len(seq):
                continue
 
            delta = Counter(zip(merged, merged[1:]))
            delta.subtract(zip(seq, seq[1:]))
            for p, d in delta.items():
                if d:
                    counts[p] += d
                    changed.add(p)
                    if d > 0:
                        where.setdefault(p, set()).add(k)
            seqs[k] = merged
 
        for p in changed:
            push(p)
        new_id += 1
 
    return {"vocab": vocab, "merges": merges}
