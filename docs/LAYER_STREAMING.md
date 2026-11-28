# Layer streaming — the Aqueduct method

## The problem

Training a transformer needs, per parameter: weight (4B), gradient (4B),
Adam m and v (8B) = **16 bytes/param**, plus per-token activations. A 7B
model needs ~112 GB of training state before activations. Aqueduct's answer
is not a smaller model — it's moving the state through RAM like water
through a channel (hence the name).

## The pump

`aq_stream.[ch]` treats every transformer block as a movable unit with four
independently spillable categories:

```
FORWARD  for i in 0..L:
           load layer i          (weights from spill file)
           spill activation_i    (input of layer i, to spill file)
           run layer i           (records tape nodes)
           deload layer i        (free weights; grads+moments stay)
         run head (norm_f + lm_head; always resident)

BACKWARD walk tape in reverse; before each layer's first node:
           reload layer i
         after crossing into layer i-1 (ACTCHAIN):
           deload layer i

OPTIMIZE for i in 0..L:
           ensure grads(+moments) loaded for i, step, spill back
```

Peak live memory ≈ `max_layer(weights + grads + moments) + activations`,
independent of `L`.

## Modes

| mode | when | peak RAM |
| --- | --- | --- |
| RESIDENT | everything fits | full training state |
| STREAM | ~1.5 layers fit | ~1 layer state + activations |
| ACTCHAIN | less | same, activations recomputed/spilled |

Selection: `aq_stream_auto_mode(model, budget)`.

## Correctness

STREAM gradients are **bit-identical** to RESIDENT gradients (verified in
`tests/test_stream.c`: max diff 0.000e+00 across all parameter tensors),
because the tape's per-node saved activations are retained regardless of
weight location — only the *weights* move.

## Spill files

`<dir>/<id>.spill`: `[8B magic][8B elems][8B CRC-64][data]`. Ids < 1,000,000
are per-step activations (recycled); 1,000,000+ weights, 2,000,000+ grads,
3,000,000+ optimizer moments (m at +0, v at +1 per layer). Weights spill on
first deload and are re-written after optimizer steps touch them.

## ACTCHAIN optimizer pass (v0.2)

`aq_stream_optimize` steps the optimizer one layer at a time:

```
for each layer i:
    load weights_i (spill file)      load grads_i (spill file)
    load moments_i (m/v spill files; zero-init on first pass)
    aq_opt_step_subset(params_of_layer_i)     // contiguous DFS range
    spill moments_i, deload weights_i, spill grads_i
update resident tail (embeddings, final norm) in one pass
```

The LR schedule advances once per pass (`aq_opt_begin_pass`), not per subset.
Verified: STREAM gradients are bit-identical to RESIDENT; ACTCHAIN trains to
loss 3.48 -> 2.20 on the stream test with 17.5 MiB of spill traffic.
