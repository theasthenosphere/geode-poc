# What transfers when the source task is solved?

Research snapshot · 2 January 2027 · through CAP626

There are two ways to check these results. The first takes seconds and needs only Python. The second trains 60 small models on a CPU. Both work without accounts, external data or model downloads once dependencies are installed. Run from the repository root.

## 1. Score the recorded predictions

```sh
python reproducibles_lab/transfer/verify.py
```

The script reads [evidence.json](evidence.json). Change a decision or an expected total in a local copy to inspect how failures are reported. The predictions are fixed observations. This command does not regenerate hidden states or train the native system.

| Study | What the check does | Expected result |
|---|---|---|
| CAP605 | Compare both emitted digits and STOPs to expected outputs and check exact intermediate token transfer | 1,854/1,920 primary, 1,870/1,920 alternate, 518/532 primary with both relations withheld |
| CAP606 | Run four-candidate selection again on recorded demonstration outputs, then sum saved per-episode query scores | 190/192 programs versus 172/192 with exact matching, 1,841/1,920 strict queries versus 1,675 |
| CAP625 | Recompute routing from individual predicted labels, sum cue and joint counts per cell | S2 routes 3,766/4,608 correctly, including 627/1,152 valid temporal requests |

## 2. Rebuild the CAP588 experiment

Tested on Linux x86-64, CPython 3.12, PyTorch 2.8.0+cpu and NumPy 2.3.5. Use a clean virtual environment. The PyTorch index below supplies the CPU wheel.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu
python -m pip install -r reproducibles_lab/transfer/requirements.txt
python reproducibles_lab/transfer/replicate.py
```

The runner creates a new temporary directory, prints its path and keeps generated inputs, logs, checkpoints and evaluations there. It checks SHA-256 for the two generated inputs, source logits and metrics, evaluation predictions, and summary. It also compares the complete summary with [reference.json](reference.json). A different BLAS, CPU or software stack can change floating-point results. A mismatch exits nonzero. Compare per-seed counts and inspect the logs before interpreting any difference. Timing and serialized tensor container bytes are outside this check.

### Design

The paired blocks use seeds 9700–9711. [Preparation](prepare588.py) permutes the ten elements of the symmetry group of a pentagon and independently permutes product output labels. Each block supplies the complete 100-row right-division table. The [trainer](train588.py) reads only the source file. A learned 4×4 matrix per symbol and a classifier have 1,034 trainable parameters together. All five arms in a block start with identical parameters and take 400 full-batch AdamW steps at 0.01.

The classifier receives the flattened product of A and B-transpose. CE is its cross-entropy. R is the mean squared difference between that product and the embedding of the observed division result. O penalizes deviation of A times A-transpose from the identity. Each enabled penalty receives weight 10. SO shuffles the off-diagonal relation targets within each row, retaining true CE labels and the diagonal. It is a deliberately conflicting control.

The [evaluator](evaluate588.py) freezes the matrices and computes A times B. Ridge regression with penalty 0.1 sees 20 target pairs, two per class. It predicts the other 80. The global normalization uses all unlabeled features. Support-only normalization and both fixed and refitted reversed-order controls are in the output.

| Arm | Source correct | Held products correct |
|---|---:|---:|
| CE | 1,200/1,200 | 109/960 |
| CE + O | 1,200/1,200 | 92/960 |
| CE + shuffled R + O | 1,200/1,200 | 121/960 |
| CE + R | 1,200/1,200 | 960/960 |
| CE + R + O | 1,200/1,200 | 957/960 |
| Analytical reconstruction | — | 960/960 |

This isolates transfer under a supplied mathematical prior. All operand pairs were seen in the source task. The full division table determines multiplication. R alone was sufficient in these blocks. Its diagonal equations already constrain geometry. These fits use a separate matrix model, with no GEODE transformer weights. For related work on group completion, see [Huh, 2024](https://arxiv.org/abs/2402.17002).

## How to read the saved observations

- **chains** uses twelve block IDs and two layouts crossed with four programs. Each panel stores eight aligned strings of 40 entries each, ordered as gold intermediate, gold final, first emitted digit, transferred digit, second emitted digit, both-relations-held flag, first STOP flag and second STOP flag. Digit IDs are decoded by subtracting 16. A dash denotes a non-digit. STOP flags compare the actual next token with ID 3. A wrong intermediate fails a chain even if the final answer is right. The two operations were explicitly requested and externally scheduled.
- **episodes** stores episode kind, four candidates’ generated demonstration symbols, observed symbol sequences, recorded decisions and query count triples (oracle, tolerant, exact). The selector takes a unique minimum Hamming distance of at most one, with −1 for abstention. Query triples summarize ten fresh queries per supported program. The candidate library and tree are fixed. Both ambiguity and unsupported tests cover only 48 episodes each.
- **routes** is keyed by fold, seed and arm. Fields are predicted labels in panel order, cue recall numerator, specificity numerator, correct locations, correct identities and joint route/program numerator. **scope_labels** encodes temporal as 0, ordinal as 1 and rejection as 2. **scope_groups** records case families. The same 384 instructions recur in twelve fold/seed cells per arm. Cue-positive invalid requests count toward recall. These observations are dependent.

## What remains unresolved

The positive arithmetic results and the language failures concern different tasks. CAP625 S2 recognized 2,494/2,496 explicit temporal cues and all 2,112 cue absences. It still rejected 524 valid temporal requests and sent one to the ordinal reader. The frozen specialists achieved 2,057/2,208 correct programs with oracle dispatch, compared with 1,539/2,208 through S2. No claim of unrestricted language understanding follows from the arithmetic results.

See the [research record](FINDINGS.md) for the progression and negative controls. The package includes derived predictions, synthetic experiment code and summary evidence. Full native inference, original training corpora, native checkpoints and raw logits for the later experiments are outside this public reproduction.
