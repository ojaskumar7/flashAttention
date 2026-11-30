# Tiled attention demo

This project is one small Python file, `flash_attention_demo.py`. It computes
attention two different ways and checks that both give the same answer. NumPy
only; no PyTorch.

Attention takes three tables: queries `Q`, keys `K` and values `V`. Each row of
the answer is a weighted average of the rows of `V`. The weights come from how
well each query matches each key.

## Version 1: the reference

`reference_attention` is the plain textbook formula:

1. Multiply `Q` by the transpose of `K`, then divide by `sqrt(d)`, where `d` is
   the width of a row. This gives the full score matrix: one score for every
   query/key pair.
2. Shift each row so its largest score is zero. This keeps `exp` from
   overflowing; it does not change the result.
3. Exponentiate and divide each row by its sum. Now each row is a set of
   weights that add to one.
4. Multiply the weights by `V`.

This is easy to read, but it builds the whole score matrix at once. For a
sequence of `n` tokens that is an `n x n` table, which gets large quickly.

## Version 2: the streaming version

`streaming_attention` gets the same answer without ever building the full
score matrix. It walks `K` and `V` in chunks (tiles) and keeps three running
summaries for every query row:

- `m`: the largest score seen so far.
- `l`: the sum of `exp(score - m)` seen so far.
- `u`: the running weighted sum of the value rows.

When a new chunk arrives it may contain a large score that raises `m`. The old
summaries were scaled against the old `m`, so they are rescaled by
`exp(old_m - new_m)` before the new chunk is added. A chunk that is smaller
than `tile_size` at the end is handled by shrinking its stop index. The final
answer is `u / l`.

The only time the code has to guard is when a row has seen no valid score yet:
its `m` is still negative infinity, and subtracting infinities would produce
`NaN`. `new_m_safe` replaces that case with zero, which makes the stale terms
drop out cleanly.

## Causal mask

With `causal=True`, a query may only look at keys at or before its own
position. Both versions set the score of every later key to negative infinity
before the softmax. In the reference that is the upper triangle of the score
matrix. In the streaming version it is `key_index > query_index` inside each
tile. Negative infinity becomes weight zero after `exp`, so future tokens
contribute nothing.

## The check

`compare` builds random `Q`, `K` and `V` for a given sequence length `n`, width
`d` and tile size, runs both versions, and reports two numbers:

- **max absolute error**: the largest single difference between the outputs.
- **relative error**: the length of the difference vector divided by the
  length of the reference vector.

`main` runs eight shapes, each with and without the causal mask. Every case
uses the same random seed for both versions, so they see identical input. The
worst numbers seen were about `9e-16` absolute and `5e-16` relative, which is
ordinary float64 rounding. Each case must produce finite errors, and the script
asserts both errors stay under `1e-10`.

There is also one hand-worked case of two tokens, with a known answer. Both
versions are checked against that answer, so a masking mistake made the same
way in both versions still fails the test.

`streaming_attention` also checks that `Q`, `K` and `V` have the same shape; a
mismatch is a loud error instead of a quietly wrong answer.

Run it with:

```
python3 flash_attention_demo.py
```

## Known limits

- The demo handles one sequence, not batches or multiple heads.
- Rows whose length is not a multiple of the tile size are covered and tested.
- The reference is intentionally `O(n^2)`; it exists only as a correctness
  oracle for small inputs.
