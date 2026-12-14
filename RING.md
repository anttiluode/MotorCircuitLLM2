# A compass can be readable while a controller turns only left

[Recorded summary](ring/summary.txt) · [Action logits](ring/policy.json) · [Held-out heading prompts](ring/validation.json) · [Geometry training](ring/learning.json)

A closed-loop diagnostic on frozen Qwen3-1.7B. The companion [Claude experiment](https://github.com/anttiluode/MotorCircuitLLM2Claude/blob/131e4a988e77d6321e42fa145166eacc46d0017b/results_sense/summary.txt) used two trained sensory tokens and a different task. Its location score was 376/384 but its turn parser counted 0/144 correct right turns. This experiment instead edits a two-dimensional residual projection without a trained sensory interface. The similar directional asymmetry motivates a control, not a claim that the mechanisms coincide.

## Arrival can conceal failure

Eight possible initial headings × eight targets. Each trial is a heading alignment task on a circle, with no obstacles or translation. At each step the model gets the target in text. We take its top token over the entire vocabulary, allowing exact left, right and stay variants. A turn changes physical heading by 45 degrees. A stay ends the episode and succeeds only at the target. An invalid action or eight decisions without a correct stop fails. Opposite headings allow either turn. Shortest counts include the eight already aligned starts.

| Heading supplied | Correct stops /64 | Shortest stops /64 | Correct first right /24 unique right cases |
|---|---:|---:|---:|
| Unknown, no edit | 0 | 0 | 0 |
| Ideal heading written into plane | 0 | 0 | 0 |
| Qwen sensor + phase integrator | 0 | 0 | 0 |
| Equal-length random displacement | 0 | 0 | 0 |
| Ideal heading, four times radius | 13 | 11 | 0 |
| Heading stated in words | 64 | 40 | 0 |
| Explicit shortest-turn arithmetic | 64 | 64 | 24 |

The text policy gives stay on all eight diagonal cells and left on every other cell. A target one step clockwise takes seven counterclockwise turns. The sensor bank produced 511 left and one stay over 512 evaluated combinations of starting phase, accumulated turn and goal. Those are grid cells, not 512 independent navigation trials. Even without any edit the unknown-heading prompt prefers left. The action list always names left first. Prompt bias, the “unknown” wording and a single answer prefix limit generalization. Neither a universal motor deficit nor an intrinsic left preference follows.

The rollout is a deterministic replay of measured one-step outputs. There is no growing conversation. Each command updates the ring and selects the corresponding measured response for the next step. The sensor starts from the fixed-center robot prompt. It preserves angular error as the phase advances. In the ideal arm the simulator supplies the true heading. The arithmetic reference has the exact state and target. The warehouse uses external routing and a ring, so these results do not measure its performance.

## Does the heading reach the output?

Use the original eight named headings to fit an orthonormal compass basis at post-block 21. Replace the final-token coordinates only, leaving the perpendicular component and earlier KV states intact. The radius is the mean distance from the projected anchor centroid. A separate robot template decoded 6/8 with a fixed center and 8/8 after centering on its own balanced batch. That batch correction requires a population of examples. Six prior heading/turn pairs with the current heading explicitly given got 5/8 fixed-center, the same as shuffled history. This small check does not test long random-walk learning.

On the first blank prompt the native next token was north for every normal-strength heading. Subtracting the direction-family logits of the same prompt with its plane erased recovered 7/8 at normal radius and 8/8 at double radius. We then checked four fresh prompts with all eight bearings.

| Write | Full-vocabulary hit /32 | Compass-only hit /32 | After subtraction /32 |
|---|---:|---:|---:|
| Normal radius | 8 | 9 | 26 |
| Double radius | 8 | 10 | 22 |
| Orthogonal random plane, double radius | 0 | 3 | 0 |

Subtraction is an external decoder using a second model response. It measures the change in each candidate's logit under a controlled intervention. The four templates reuse the same eight directions and one random plane. The original prompt and extra gain sweep are in [recall.json](ring/recall.json).

## Training check

Inspired by [Todd et al.](https://arxiv.org/abs/2611.26832), fit a rank-eight additive update to the block 21 MLP down projection at the last position. Frozen features make this trainable on CPU. Only training-set coordinates enter the loss. Match eight endpoint centroids to a unit circle and penalize spread ratios away from 0.5 with weight 0.5. No token loss is used. Known endpoint labels still provide supervision. The model, plane and single-position adapter differ from the paper.

Three templates provide 48 training examples. The fourth provides 16 wording-transfer cases, reusing the same headings and turns. Native first-token accuracy was 3/16 frozen, 4, 5 and 4/16 for three geometry seeds, and 3, 3 and 4/16 for shuffled labels. Two seeds placed 48/48 training examples in the correct angular bins, yet only 4/16 on new wording. This offers little evidence for reliable behavioral transfer.

Rotating the model's projected phase by the supplied signed quarter-turn yielded 7/16 native correct versus 0/16 for the opposite sign. Writing the known endpoint directly gave 8/16. These assisted conditions use information from outside the model. They do not demonstrate that Qwen computed the turn.

## Reproduce

From the repository root with the original requirements installed, run

```sh
python compass_loop.py
python validate_ring.py
python ring_report.py
```

The last command needs only Python and the committed JSON files. The first two use the same pinned revision as run.py. The recorded run used CPU, BF16, eager attention, batch eight and PyTorch 2.8.0 with Transformers 4.57.3. Generated cache and adapter files stay local. For a separate run, pass --out my_run to both model scripts and run python ring_report.py my_run. Use --train-only on compass_loop.py to reuse that run's features. The diagnostic reads the frozen response bank directly. It does not modify the existing viewer or the warehouse.
