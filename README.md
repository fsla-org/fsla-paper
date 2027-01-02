# Factored Sparse Linear Attention: Efficient Access to Large Recurrent States

LaTeX source for the paper *Factored Sparse Linear Attention: Efficient Access to Large Recurrent States*
(working preprint).

Factored Sparse Linear Attention (FSLA) forms memory addresses from
outer products of short vectors. With alternating sparsity, a token can
read and write independently chosen subsets of a recurrent state while
giving every earlier key positive weight in exact arithmetic. The paper
describes how B200 kernels exploit this structure for inference and
differentiation and how we test retrieval with associative recall.

## Layout

```
sections/        paper body (vanilla LaTeX, venue-portable)
generic/         preprint source, generated numbers, benchmark selections, CPU replay and checksums
references.bib   bibliography
```

Read the [working preprint](https://github.com/fsla-org/fsla-paper/blob/pdf/generic-preprint.pdf)
or build it from the repository root on Unix.

```sh
cd generic
pdflatex main.tex
BIBINPUTS=..: bibtex main
pdflatex main.tex
pdflatex main.tex
cd ..
```

If the final pass reports changed labels, run `pdflatex main.tex` again in
`generic/` to settle the cross-references.

Project by Blake Bottum, 2026.

## Verify the forward comparison table on CPU

The [selection](generic/forward-selection.json) lists the requested comparisons.
Forward timing and memory results are pending in this draft. The table
records those gaps. The numerical studies below have separate evidence.

To reproduce the table, set `BENCH` and `DEVTOOLS` to absolute paths to
checkouts of [fsla-bench](https://github.com/fsla-org/fsla-bench/tree/24b535843131fa57c0ed4bdc205dcae8b805eca4)
at `24b53584` and [fsla-devtools](https://github.com/fsla-org/fsla-devtools/tree/c020532e711cfc2af55afcd3a7c3c16dcf63d1b5)
at `c020532e`. These revisions define the reader and the experiment
registry. The following command checks the pending selection on CPU.
From this paper directory run

```sh
set -e
out="$(mktemp -d)"
checksum="$PWD/generic/forward-table.sha256"
PYTHONPATH="$BENCH:$DEVTOOLS" python3 -B -m fsla_bench.report.forward \
  --selection generic/forward-selection.json --out "$out/forward-table.json"
(cd "$out" && sha256sum -c "$checksum")
```

Under `paper-forward/v2` each configuration runs in two fresh processes
in sequence. The reported time is the median of the two process medians.
The IQR describes pooled accepted calls. Divide left time by right time
for latency ratios and right time by left time for speedups. Check
`sampling_limited` and `uncertain` before interpreting a difference.
Each method can have its own valid timing or eager peak even when the
comparison is unavailable. For peak memory use
`application_peak_allocated_bytes` when `memory_accounting` is `ok`.
This excludes storage held only to reset inputs between calls. The two
segmented FLA controls have distinct selectors from the whole-call baseline.

## Verify training and retrieval on CPU

The [study selection](generic/study-selection.json) tracks controlled
layer measurements and MQAR separately. The [reader](generic/study_export.py)
uses the same Bench and devtools checkouts as the forward command.
It reads only stored records. No GPU or model checkpoint is needed.
The current selection contains no measurements. To reproduce the
pending table, run the following from the source root.

```sh
set -e
out="$(mktemp -d)"
checksum="$PWD/generic/study-table.sha256"
PYTHONPATH="$BENCH:$DEVTOOLS" python3 -B generic/study_export.py \
  --selection generic/study-selection.json --out "$out/study-table.json"
(cd "$out" && sha256sum -c "$checksum")
```

For a selection with records, also pass `--results "$RESULTS"` with
`RESULTS` set to a local Git checkout of
[fsla-results](https://github.com/fsla-org/fsla-results) containing the
selected commit. A training step measures forward and backward together.
MQAR accuracy is the mean over three seeds on held-out queries. Both
studies use one read term per FSLA head and initialize the read and
write projections independently. The capacity study compares three
grids with a 16-epoch cosine schedule starting at 0.001. Each epoch
uses 2,048 new sequences per load, shared across the grids. Validation
and test sequences stay fixed.
The shorter reference study compares FA4 with FSLA at 16⁴ slots per
head. Both methods reuse their training data across epochs and use a
32-epoch schedule. Each method uses the better of two initial rates
(0.001 and 0.001 times the square root of ten) by mean validation
accuracy across conditions and seeds.
The position breakdown compares
the chunk of each query with that of its matching value. Empty groups
have no accuracy estimate.

For each seed, the routing diagnostic replays the trained FSLA layer on
the first held-out batch of 8,192-token sequences with 1,024 pairs.
Both workloads count active slots the same way. For each token and
head, multiply the counts of nonzero encoded entries across levels
for each write and each read term before averaging.
The stored percentiles describe individual heads and terms. Latency and
peak memory cover only the isolated layer on that batch.

## Reproduce the numerical comparisons in the appendix

The sparsemax factor encoding and prefill measurements are pending.

The [separate FSLA component test](https://github.com/fsla-org/fsla-results/blob/82c9a7570098b3b560d53f45178b3bf892dbf96d/records/fsla/tests/integration/store_state_stress/20261229T222823Z-704758-af59f314/output.json)
reports errors in the final normalizer memory and the next output in
`cases.long-seeded.errors`, under `running_keys` and `next_output`.
The [public stress test](https://github.com/fsla-org/fsla/blob/7412264e82e0b1f8dd872d2919dd32d46fdf8a33/tests/oracle/stress.py)
matches the test at the recorded revision `dea14749`.
Apply the squared-sum formula below to each. The FSLA reference starts
from stored operands, whereas the FLA reference recomputes projections in
FP64. Their errors cover different operations.

## Reproduce the repeated-update checks on CPU

The appendix summarizes the final normalizer memory check. The script
also reports the next output for segmented flash-linear-attention (FLA).
One B200 run used 64 segments of 1,024 tokens and a final probe token.
The controlled case exceeded the one percent error limit for the final normalizer memory. The projected case passed. This
diagnostic concerns the tested segmented calls only. It establishes no
performance result or accuracy ranking against FSLA.

Run the following with Python 3. It downloads the [recorded output](https://github.com/fsla-org/fsla-results/blob/82c9a7570098b3b560d53f45178b3bf892dbf96d/records/fsla_bench/fsla_bench/measure/tests/store_fla_numerics/20261230T075322Z-139235-40f0ad43/output.json)
and computes the percentages from the squared errors and reference norms.
It needs no GPU, installed packages or local checkout.

```sh
python3 - <<'PY'
import hashlib
import json
import math
from urllib.request import urlopen

revision = "82c9a7570098b3b560d53f45178b3bf892dbf96d"
run = "20261230T075322Z-139235-40f0ad43"
store = "records/fsla_bench/fsla_bench/measure/tests/store_fla_numerics"
url = f"https://raw.githubusercontent.com/fsla-org/fsla-results/{revision}/{store}/{run}/output.json"
with urlopen(url, timeout=30) as response:
    data = response.read()
if hashlib.sha256(data).hexdigest() != "57b94d1351892900cd3e3ae40bd69c05cbfa867b551af1b5dae474d35b6f24c8":
    raise SystemExit("Unexpected record contents")

cases = json.loads(data)["cases"]
print("Inputs       Normalizer memory    Next output")
for label, name in [("Controlled", "long-controlled"), ("Projected", "long-seeded")]:
    values = []
    for component in ("running_keys", "next_output"):
        error = cases[name]["errors"][f"{name}.{component}"]
        values.append(100 * math.sqrt(error["error_sq"] / error["reference_sq"]))
    print(f"{label:<12} {values[0]:15.3f}% {values[1]:13.3f}%")
PY
```

The [run record](https://github.com/fsla-org/fsla-results/blob/82c9a7570098b3b560d53f45178b3bf892dbf96d/records/fsla_bench/fsla_bench/measure/tests/store_fla_numerics/20261230T075322Z-139235-40f0ad43.json)
identifies the [test code](https://github.com/fsla-org/fsla-bench/blob/65e5a3ee2c0415efb05a44f7814d412381268b85/fsla_bench/measure/tests/test_linear_device.py#L75-L98).
Each case's `built` fields give the seeds, feature map and segment lengths.
