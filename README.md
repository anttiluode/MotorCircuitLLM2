# Motor Circuit LLM 2 · Does the compass turn?

[Closed-loop follow-up](RING.md) · Qwen stopped correctly on 64/64 text-heading trials while turning only left. The report separates heading readout, action choice and shortest paths.

Qwen3-1.7B can represent an explicitly named heading in an ordered plane. The same plane often tracks the **starting heading** when asked to turn. A simple change to the assistant prefix shifts the answer far more than reflecting the compass axis.

[Download the interactive viewer](https://raw.githubusercontent.com/anttiluode/MotorCircuitLLM2/main/index.html) and open it locally. Use Save As if your browser shows source. **Read the replies** displays the unedited and patched continuations for each object. All data are embedded. [Results table](verified/summary.txt) · [Raw replies](verified/side_generated.json) · [Edited replies](verified/follow.json) · [Earlier experiment](https://github.com/anttiluode/QwenMotorCircuit)

![The heading projection stays near north when the requested turn points west](preview.jpg)

## A mistaken interpretation of the old score

The [earlier prefix contrast](https://github.com/anttiluode/QwenMotorCircuit/blob/main/results_v5/summary.txt) replicated on its eight evaluation nouns. Comparing only the left and right token families yielded 0/16 for “to the” and 14/16 for “toward the”. For the latter, the most likely token was the noun on 14 trials. The 14/16 statistic measures a restricted preference, not whether the model ultimately gives the correct instruction.

Here is a greedy continuation for a piano on the left. The experiment supplies “To face the piano, I must turn toward the” and the model continues

> piano. Since the piano is on my left side, I need to turn **right** to face it.
>
> Final: right.

Across 32 “toward the” trials, the first direction mentioned matched the scene 32 times. Only four final answers were right. A mention can describe the premise. It need not be the commanded action.

## One vector changes the completed answer

For each of eight separate training objects and both sides, take the difference between the last-token residuals after zero-based block 18 with “toward the” and “to the”. Average the 16 vectors. Add this same shift once on the final prefill token of “to the” prompts. Decode normally from then on. No target label, per-scene donor or scene-specific sign is used at test time.

| Greedy condition | Correct final /32 | Left /16 | Right /16 | Both sides /16 objects |
|---|---:|---:|---:|---:|
| No assistant prefix | 1 | 1 | 0 | 0 |
| To the | 5 | 5 | 0 | 0 |
| Toward the | 4 | 2 | 2 | 2 |
| To the + random shift | 5 | 5 | 0 | 0 |
| **To the + mean prefix shift** | **21** | **7** | **14** | **7** |

All 160 replies had explicit parseable final lines. The edited model answered right 23 times. On the earlier evaluation nouns it scored 11/16 and on the additional nouns 10/16. The gain survives generation but is biased and incomplete. The edit changes the prompt state while leaving earlier cached keys and values in place. It need not reproduce the behavior of changing the text itself.

This is exploratory. The original prefix pair was selected in earlier work. Blocks 18 and 19 were suggested by earlier diagnostics. We chose 18 for full generation after comparing immediate-token results on this sample. The final-answer random control is one equal-norm vector. Three random shifts were tested for immediate scores. Pair counts and raw observations matter more than a nominal significance test.

## Tests against a compass explanation

* **Geometry.** Fit a north/east orthonormal basis to eight explicit compass headings by orthogonal Procrustes on cosine and sine targets. Center each balanced task separately, with no refitting of axes. Test a new robot wording and left/right 90-degree turns. All templates share the compass vocabulary. At block 21, mean cosine with the expected repeated heading is 0.980. Turn prompts align 0.978 with the start for both arms and +0.015 / −0.021 with the requested endpoint. The plane captures only a small fraction of total centered variation. A projected angle is not a full state. The separate wording is a lexical transfer check. It cannot establish a continuously rotating compass. Greedy first compass words were 8/8 on each repeat template and 3/8 for each turn.
* **Reflection.** Flip the east–west coordinate about the training centroid of the “to the” states. A separate relative-direction plane uses ahead, front-right and six other bearings. Both reflections leave the restricted score at 1/32 and the native next-token score at 0/32 on “to the” at blocks 18 and 19. A learned left/right scene axis reaches 9/32 restricted at 18. Binary side prompts alone cannot identify a complex conjugation. This rejects the proposed simple reflection in these coordinates.
* **Prefix control.** The block 18 mean shift gives 22/32 restricted and 21/32 full-vocabulary next tokens. Replacing the complete residual with a matched donor gives 24/32 and 23/32. Negative and equal-norm random controls, reverse transfer and pair counts are in the table. The full donor and donor projection use the matched alternate prefix for each scene.
* **RoPE.** For the final query in blocks 15–19, rotate cached past keys by the additional angle needed to put them at the query position on selected frequency planes. Other positions' computations remain intact. Removing relative phase on the fastest 32 of 64 planes changes the “to the” restricted score from 1 to 3/32. The slowest 32 give 1/32. All 64 give 3/32. These edits are unequal in magnitude. This limited intervention cannot rule out positional contributions elsewhere. Equal-length prefixes give identical angles but content still changes queries and keys.
* **Transfer.** On eight further nouns the block 18 shift improves the same template from 0 to 11/16 native next tokens. It also improves a copy prompt from 0 to 16/16 native while copy was already 16/16 restricted. On matched toward/away questions it gets zero native correct for both goals and 8/16 restricted for each with zero complete pairs. These are one-step tests. The shift plausibly affects formatting and copying. A reusable motor controller remains unproven.

## Reproduce

Python 3.12, PyTorch 2.8.0+cpu, Transformers 4.57.3, eager attention, BF16, pinned Qwen/Qwen3-1.7B revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e. The scripts default to CUDA when available. Use a compatible CUDA PyTorch build for GPU inference. No weights or machine-specific cache are committed.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python run.py
python behavior.py
python follow.py
python transfer.py
python report.py
python build.py
```

The first script writes results/cache.pt, needed by follow.py and transfer.py. Keep the same model and run directory throughout. Use --batch 4 on the inference scripts for less memory. To check the recorded data without a model use `python report.py verified` and `python build.py verified`. Both require only Python. The interactive page uses the recorded trials and lets you change the displayed layer, target, intervention and prompt.

The run here used a local copy of the exact checkpoint. Capture and suffix replay ran separately via --capture-only then --resume. Replay recomputes the last token from the intervention onward using the original causal prefix KV cache. Identity replay matched every recorded direction logit and top token. Left padding and BF16 kernel choices can affect borderline cases. A preliminary CPU run without forcing contiguous linear inputs hit a large temporary allocation and returned 4/32 for the “to the” final answer instead of 5/32. The reported generation and its intervention control both enforce contiguous inputs. Fill-in prefixes are forced assistant text. Free trials share the same user question and disable thinking. Greedy limits are 80 tokens for side scenes and 8 for first compass mentions. Explicit final lines are parsed only from generated text.

[Task definitions](scenes.py) · [Projection](geometry.py) · [Replay](run.py) · [Decoding](behavior.py) · [One-shot intervention](follow.py) · [Transfer controls](transfer.py)
