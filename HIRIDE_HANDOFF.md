# HI-RIDE paper-2 re-run — session handoff

> **Purpose.** Self-contained record so a new conversation on a different machine can
> resume with no prior context and **no local dataset**. Every number below was measured,
> not assumed; each is tagged with where it came from and whether it can be re-derived.
>
> **Read this first, then `HIRIDE_RERUN.md` for how to run the code.**

**Provenance tags used throughout**
- `[CLUSTER]` — measured on Nibi; re-derivable there.
- `[LOCAL]` — measured on the previous laptop from a copy of BIWI `Training/` at `G:\biwi`.
  **That machine is gone. These cannot be re-derived on the new laptop.** They can be
  re-derived on Nibi, and the code to do it is committed.
- `[AUDIT]` — derived from the committed 2023 artifacts (`paper/paper-depth/data/*.csv`,
  `toolbox/depth_alexnet.py`). Re-derivable anywhere both repos are checked out.
- `[UNVERIFIED]` — believed but **not** confirmed. Do not put in the paper as-is.

---

## 0. Where things stand

The 2023 paper (`paper/paper-depth/main.tex`, "HI-RIDE") reports ~0.99 accuracy for depth
person identification. An audit established that this measures the evaluation split, not the
modality (§2). Every experiment has now been re-run on Nibi under leak-free protocols.

### THE EXPERIMENTAL CAMPAIGN IS COMPLETE (2026-08-18; top-ups through 08-20)

**If you are picking this up after 2026-08-19, read §13 before quoting any number involving `interior_only` or the erode sweep** — a filename bug destroyed six runs and scrambled that sweep, and the repair is described there.

459 training cells across seven waves, all `COMPLETED`, 5 seeds each, plus the trivial-cue
floor, per-rung permutation nulls, subject-cluster bootstrap CIs and two pixel-level
diagnostics. Every element of the §4 design is measured or explicitly ruled out with a
stated reason. **Nothing computational is outstanding.** The next stage is the manuscript
and its figures — see §11.

**UPDATE 2026-08-31 — one final pre-manuscript batch exists (§14).** The author closed
the two open decisions (2023 paper: rejected everywhere, so fresh submission; external
validity: option 1, second corpus) and asked for the remaining B/C items as one
submission: waves 19 (feature-level fusion), 20 (RGB-derived segmentation control),
21 (second-corpus ladder), a wave-16 idempotent top-up, latency, the signal-fair re-run,
and a full analysis regeneration. `bash submit_paper2_final.sh` on a login node, then
`bash collect_final.sh` in the morning. §14 records everything, including the verified
userMap provenance (§14.2) and the paper-3 sync (§14.4).

**READ §12 FIRST if you are picking this up after 2026-08-18** — metric 3D features
and a changed CNN head beat every number in §8, and six other interventions were
refuted by measurement.

**Where the numbers live** (regenerate any table from these, do not retype numbers):
```bash
cat $SCRATCH/hiride2/results/report.md        # the three paper tables, markdown
cat $SCRATCH/hiride2/results/tables.tex       # the same, LaTeX (hiride_report.py --latex)
cat $SCRATCH/hiride2/results/stats_final.txt  # subject-cluster CIs + paired tests
```
Archived off scratch (which Alliance purges) at
`~/projects/def-czarnuch/chenzz/hiride2/` — `results/` plus a 90 MB tarball of all ~460
runs with per-frame predictions. Code: `git@github.com:bearnl/toolbox`, `master`.

### The result, in five lines

1. **The spine.** Thirteen hand-computed scalars reach **89.4 %** on 50-way ID under the
   2023 frame-random policy and **5.4 %** across a session change. Same features, same
   model, same data; only the split changes.
2. **The CNN's within-session accuracy is mostly the recording, not the person.** At R3,
   the background with the person inpainted away (`bg_plate`, 38.6 %) matches the full
   frame (34.8 %), while the person alone scores 8.7 % — on the floor (8.45 %).
3. **Across a session change both modalities collapse** to the null: depth 6.7 %, RGB
   5.6 %, null 4.3 %, majority 4.5 %. An ImageNet ConvNeXt does not rescue them (8.5 /
   10.7), so it is not a from-scratch-AlexNet artefact.
4. **What survives is the framing-normalised outline.** Removing apparent size and image
   position recovers depth to 12.5 % and RGB to 17.7 %; a normalised binary silhouette
   reaches **14.6 % [8.8, 21.0]**, beating the full metric-depth frame (+7.9 pp, CI
   [+0.16, +15.5] — the only R4 contrast whose subject-level interval excludes zero).
5. **Depth precision barely matters.** Four quantisation levels (2 bits) identify as well
   as 65,536 at R4, with the CI still clear of the majority rate.

**The deployment claim this supports.** Lowering Z-precision is not a privacy control, and
neither is masking the person out (`bg_hole` leaves a silhouette-shaped hole and scores
*above* the full frame at R3). What leaks is the outline.

**THE OPERATING POINT IS ~50 %, NOT ~15 % — corrected 2026-08-21, see §13.12/§13.17.**
The ~15 % figure assumed a single frame and required an answer on every frame, including
the 74 % of walking frames where the body is clipped and the measurement is invalid. Give
the system what a deployment actually has — the sensor's own user segmentation, and 2.5
seconds of observation — and R4 depth reaches:

| gated, 25 frames/decision, R4 | accuracy | subject-cluster CI |
|---|---|---|
| CNN alone (`stripe/aug8/tf10`) | 32.62 % | [+17.7, +48.4] |
| metric features alone | 43.30 % | [+30.3, +56.1] |
| **fusion of the two** | **49.90 %** | **[+34.4, +65.4]** |

against chance 3.57 % and majority 6.34 %, on 103 decisions. **Report all three**: the
fusion is not the CNN's number.

> **SUPERSEDED 2026-09-06 — quote §14.6, not this table.** The final batch re-ran these
> five CNN seeds and the regenerated operating point is CNN **28.16 % [14.8, 43.0]**,
> metric **43.30 % [30.3, 56.1]** (unchanged), fusion **46.99 % [32.9, 61.4]**; the
> PAIRED fusion−metric difference is **+3.7 pp [−13.8, +20.4]** — not resolvable at
> n = 28 — while fusion−CNN is +18.8 pp [+9.0, +29.4]. The paper says "~43–47 %", never
> "fusion adds 6 pp". Why the numbers moved, and the fix, is in §14.6. This strengthens the privacy conclusion rather than
weakening it — ~50 % on a 28-person enrolled cohort from two and a half seconds of depth
video refutes "depth is anonymous because humans cannot read it" far more firmly than
~15 % did. It remains far from usable open-world identification, which is the honest
limit to state.

**What must NOT be misread** (both documented in the code, restate both in the paper):
- `bg_plate` at R0/R1 scores 97–100 % and that is **structural, not a scene measurement**.
  Removing the only moving object from a fixed-camera recording makes every frame of that
  recording the same image, so a within-recording split trains and tests on near-duplicates
  whatever the guard. It is interpretable **only** at the recording-disjoint rungs R3/R4.
- The trivial-cue floor uses the dataset's **shipped ground-truth masks**, so it bounds
  "geometry given perfect segmentation" — it is not a like-for-like CNN baseline. Say so in
  the caption.

### Waves run

| wave | what | cells | array |
|---|---|---|---|
| 2 | the ladder × 2 modalities × 5 seeds + permutation nulls | 49 | `19904770` |
| 3 | mechanism part 1: `person`, `bg_hole`, `silhouette` | 100 | `19907128` |
| 4 | ConvNeXt-Tiny/ImageNet at R1/R3/R4, with per-epoch test curves | 30 | `19939466` |
| 5 | mechanism part 2: `scale_removed`, `sil_scaled` | 60 | `19939787` + array |
| 6 | `person_centred` + the Z-precision axis (8/4/3/2/1 bits) | 90 | `19939...` |
| 7 | `bg_plate`, the exact-complement scene control | 40 | `20003651` |

Plus: prep `18533754`; the trivial-cue floor; `hiride_adjacency.py`; `hiride_plates.py`;
`hiride_census.py`. **Do not re-run prep** — it is certified (`shards_ok: true`, 39,280
frames).

**Deliberately not run:** SWAP (person A on background B) — BIWI Training is one room with
a fixed camera and plates differ by a median of 55 mm (§5.3), so it is null by construction
here; say that in the limitations rather than reporting an uninformative null. The
human-rater study stays deferred: it needs ethics, not compute.

## 1. Context you cannot infer from the repo

- **Three papers.** `paper/paper1-new` (published, de-identified video), `paper/paper-depth`
  (**this one**, paper 2, closed-set classification), and an open-set siamese re-ID study
  (paper 3) whose material is `toolbox/PAPER_HANDOFF.md` + `siamese.py` + `anthro_probe.py`.
- **Hard boundary.** Paper 2 must NOT be re-cast as open-set re-ID; that cannibalises
  paper 3. Paper 2 stays closed-set classification. Paper 3 owns: identity-disjoint
  protocols, metric learning (triplet/BNNeck/re-ranking), CMC/mAP, ConvNeXt backbones,
  the slab-width dynamic-range finding, the training-free anthropometric probe, and the
  FOV-clipping diagnosis. Paper 2 may cite these; it may not claim them.
- **The author does not pursue SOTA.** Stated explicitly: the research focus is
  applications and using depth/alternative image formats for *comparable/usable* results.
  Never frame anything as beating a benchmark. The deliverable is an operating point.
- **The author wants a consistent story arc with defensible novelty**, on the grounds that
  the area is researched but the specific question is not.
- Repo: `git@github.com:bearnl/toolbox`, branch `master`. Six untracked
  `best_*.weights.h5` files (~230 MB) belong to paper 3 — **do not commit them**.

---

## 2. What the audit established `[AUDIT]`

| # | Finding | Evidence |
|---|---|---|
| 1 | **No held-out set.** Frames split at random inside continuous single-session video. | `depth_alexnet.py:129-146`; `VALIDATION_SIZE=400` of ~23,900 frames = 1.7 %. |
| 2 | **mensa and in-house validation sets were re-drawn every epoch and overlapped training.** | `load_mensa:184` and `load_inhouse:245` omit `reshuffle_each_iteration=False`, which `load_biwi:136-137` passes. The mensa 0.99 is a training-set accuracy. |
| 3 | **Classes came from directory names, merging the two sessions.** | BIWI names Testing folders `000`,`001`,… like Training's. Union = **50 classes**, so outfit A and outfit B of one person became ONE class. Confirmed independently two ways: metric quantisation (1/(K·(1−recall)) is integral only at K=50) and the archive listing `[CLUSTER]`. |
| 4 | **Quoted numbers are TensorBoard-smoothed endpoints.** | EMA(0.6, debiased) applied to each series' final point reproduces **7 of 9** published numbers exactly (e.g. biwi-rgb-alexnet raw final 0.8350 → smoothed 0.9166 → paper 0.91). |
| 5 | **The two that don't reproduce are both ViT-RGB, and each equals that dataset's AlexNet-RGB number.** The ViT row's RGB entries were copied from the AlexNet row. | `biwi-rgb-vit` is exactly **1.0000** on accuracy, precision, recall AND f1 for every step 31–41; the paper reports 0.91. |
| 6 | **Under a like-for-like estimator the headline reverses or ties.** | Best-epoch: BIWI AlexNet **RGB 1.0000 vs depth 0.9950**; mensa AlexNet **tie 1.0000/1.0000**; BIWI ViT **RGB 1.0000 vs depth 0.9150** (a 0.118 gap, not the reported 0.02). |
| 7 | **All in-house results are a degenerate one-class task.** | `load_inhouse:211` parses the label as `split(path,'_')[-2]` → the frame index; `StaticHashTable(...,0)` sends every sample to class 0. Proven algebraically: with one true class and *k* predicted, macro-P = 1/k and macro-R = acc/k. Observed ratios are exactly 10.00, 9.00, 2.00, 1.00 and macro-P exactly 1/k, to 4 dp, across all 12 epoch-0 numbers. |
| 8 | **Efficiency claims are arithmetically false.** | 1-vs-3 input channels = 23,232 of 58,524,466 AlexNet params = **0.0397 %**; MACs −6.62 %; the `Flatten→Dense(4096)` head is ~65 % of the model. End-to-end, depth is **1.7–2.7× slower** to any fixed accuracy. No latency benchmark exists anywhere. |
| 9 | **The modality comparison was unpaired and asymmetric.** | Two independent unseeded shuffles (`:136`,`:137`) → RGB and depth scored on different frames. RGB got aliased bilinear (`antialias=False`); depth got `INTER_AREA`. |
| 10 | **`depth8` is not a bit-depth ablation.** | It is a per-frame min–max stretch over the whole frame (`:64-68`), i.e. room-relative, destroying absolute scale. Worse, `decode_png(channels=1)` at `:162`/`:218` omits `dtype=tf.uint16`, so mensa/in-house depth was silently 8-bit anyway. |
| 11 | **mensa classes are annotation *tracks*, not verified people.** | `mensa_people_extractor.py` derives the class from the track filename. Also `:52-53` prints "skipping" for non-visible frames but has **no `continue`**, so occluded crops were written with identity labels. |
| 12 | **In-house room and identity are confounded.** | `kinect2png.py` `label_map`: `leo-recording`→{leo}, `mycapture`→{bear,ranyi,xiaoyu,lirunze}, `stephen-stair-dk`→{lady1,lady2,man1,man2,stephen}. Each room holds a disjoint set of people, so cross-room generalisation is untestable. True count is **10 identities**, not the 80/90 claimed. |
| 13 | Statistical resolution. | n_val=400 → one image = 0.0025 accuracy; difference SE ≈ 0.021; the old 0.99-vs-0.91 is p ≈ 0.32. One run per cell, no seed anywhere in `depth_alexnet.py`. |

---

## 3. The story arc and the novelty claim

**Thesis.** Illegible to humans ≠ anonymous to machines. Under a leak-free protocol a
standard classifier identifies members of an enrolled cohort from single-channel depth at
many times chance; and the near-ceiling numbers in the closed-set depth literature — ours
included — are a property of the evaluation split.

**Why this frame.** Depth cameras are deployed in bathrooms, care bedrooms and clinical
spaces on a stated premise that depth doesn't identify people — a claim about *human*
perception, while deployed risk is a property of *machines*. The paper asks: how much
identity is in a depth frame, which part of the frame carries it, and what does removing it
cost. It needs no SOTA (the deliverable is an operating point), it needs no new data, and
it sits in the group's own applied domain. It also converts the 0.99 retraction from an
embarrassment into Table 1.

### How to open the paper — framing decision (author's call, 2026-07-26)

**The opening step must NOT be "we had a flaw in our script."** The author asked for this
explicitly, and it is also the more accurate framing:

- **There is no bug in the BIWI split.** `depth_alexnet.py:136-145` pools all frames,
  shuffles once, and holds out a random subset — the standard image-classification
  protocol, the default in every toolkit. The implementation is *correct*, and it even
  passes `reshuffle_each_iteration=False` so the split stays fixed, which is the careful
  choice.
- **The error is an assumption, not an implementation.** Random hold-out is valid when
  samples are independent; frames from continuous video are not. That is a domain-assumption
  mistake — easy to make, invisible in the accuracy number, and it generalises beyond this
  project, which is what turns it into a contribution rather than an erratum.
- Opening line of the argument: *we adopted the standard protocol for image classification;
  frames from continuous video violate its independence assumption, and we quantify how
  badly.*

**Which 2026-audit items may NOT ride this framing** (they are genuine defects, not
assumptions): the mensa/in-house validation set re-drawn every epoch (a missing argument);
the in-house label parser collapsing every sample to class 0; the ViT row's RGB entries
duplicated from the AlexNet row; numbers read off TensorBoard-smoothed curves. **None are
load-bearing for the new paper** — mensa is dropped as a training set, in-house is
re-derived from corrected labels, and the reporting issues vanish once correct numbers are
reported. A methods sentence noting the protocol change is sufficient disclosure. Disclose;
do not narrate.

**The trivial-cue floor is the narrative device, not the retraction.** It lets the paper open
with no self-criticism at all: *both modalities saturated under the standard protocol; to
test whether that reflected identity we asked what a model with no learned features could do,
and thirteen hand-computed scalars reached 89.4 %. A number a bounding box can reproduce is
not a statement about body shape.* That reads as someone checking their own result, not
confessing.

**Three-beat opening:** (1) premise — depth should carry identity through body geometry, and
is deployed on that assumption; (2) observation — the standard protocol saturates and the
trivial-cue floor reaches 89.4 %, so it is not resolving the question; (3) question — what
protocol *does* measure identity, and where in the frame does the signal live?

**Keep R0 inside the ladder table**, labelled "random frame hold-out (standard image
protocol)". Showing it as a rung is what converts it from an embarrassment into a
measurement: the reader sees 89.4 → 5.4 and understands why protocol choice matters.

**Novelty, stated so a reviewer can check it**
1. **The exact-complement scene control.** No published depth person-ID work reports
   accuracy with the *person removed* (pixel-exact, using the dataset's own shipped masks,
   inpainted so no silhouette-shaped hole survives) alongside the person-only complement,
   at fixed protocol and model. Prior work crops or segments first — i.e. assumes the answer.
2. **A continuous Z-precision axis terminating at the 1-bit silhouette.** Accuracy vs depth
   quantisation, 16→1 bits at *fixed global range*, with the binary silhouette recovered as
   the exact 1-bit limit of the same axis. This isolates what metric depth adds over an outline.

**Claims that must NOT be made:** "depth is under-explored" (it is a mature subfield with a
benchmark, public code, a survey and a competition track); "we tweak AlexNet/ViT for depth"
as a contribution; anything about model size or inference speed (see §2.8); "depth is
privacy-preserving because humans can't read it" as a *supporting premise* — it is the
hypothesis under test, and this paper's own result is evidence against it.

**Citations — VERIFIED 2026-08-16** (each by two independent web agents reading the full
text; the earlier `[UNVERIFIED]` tag is lifted). What each actually says, and how to use it:

- **Liu, Bouazizi, Xing, Ohtsuki, "A Comparison Study of Person Identification Using IR
  Array Sensors and LiDAR", *Sensors* 25(1):271, Jan 2025, DOI 10.3390/s25010271
  (PMC11723478).** Confirmed: RGB 100.0 % / depth 99.54 % / thermal 97.93 % — but those are
  **ResNet34 at 640×480 only**; ViT depth peaks at 94.21 %. Depth and RGB from one RealSense
  L515; the "IR array" is a FLIR C5 thermal camera. **Six subjects** (2 F / 4 M), four
  scripted walking paths × 10 repetitions each. Split protocol, the paper's only sentence:
  *"split based on predefined walking scenarios to ensure consistent representation in both
  training and validation sets"* — no ratio, no held-out test set, no session/repetition
  disjointness; the reported numbers are validation accuracies. Sweep is **spatial
  resolution** (16×12 → 640×480), not bit depth. YOLO cropping succeeded on ~0 % of depth
  frames (their Table 4), so depth was effectively full-frame. **It does not close our claim
  — it is an instance of it**: near-ceiling closed-set depth ID on a handful of subjects
  under a protocol that cannot separate identity from recording. Cite it as the most recent
  example of the pattern the ladder quantifies, and note our BITS axis is orthogonal to
  their resolution axis.
- **Mucha & Kampel, "Addressing Privacy Concerns in Depth Sensors", ICCHP-AAATE 2022,
  LNCS, Part II pp. 526–533, DOI 10.1007/978-3-031-08645-8_62** and **Mucha & Kampel,
  "Beyond Privacy of Depth Sensors in Active and Assisted Living Devices", PETRA '22 pp.
  425–429, DOI 10.1145/3529190.3534764.** Same authors, same experiments (depth *face*
  recognition: 97.95 % cross-dataset on HRRFaceD; RGB vs depth 98.79 vs 80.50 on BIWI
  faces, 85.15 vs 53.23 on Pandora). Both explicitly reject the "depth is private, full
  stop" assumption in AAL and warn of identity disclosure with < 100 individuals and
  high-precision sensors — **but both also conclude depth is *more* private than RGB.**
  Cite them for the premise (depth is deployed on an anonymity assumption the literature
  itself disputes) and be precise: they are face-scale, near-range, and they do not test
  session-disjoint protocols; our contribution is whole-frame body-scale ID and the
  protocol decomposition.
- **Delécluse, Wannous, Guimas, "ICPR 2026 Competition on Privacy-Preserving Person
  Re-Identification from Top-View RGB-Depth Camera (TVRID)", arXiv:2605.04977 (author
  preprint; footnote says the authenticated version appears in the ICPR 2026 Springer
  proceedings).** 86 identities (Zenodo says 88), four overhead RealSense D455, RGB / depth /
  cross-modal *re-ID* tracks, mAP+CMC-1; average depth mAP 57.2 % vs RGB 89.7 %, top depth
  entry 99.4 % mAP. **No thermal modality** (an earlier note said "depth/thermal/video" —
  wrong). It is open-set re-ID, i.e. paper 3's territory: cite it in paper 2 only as
  evidence that depth person-ID is a mature subfield with a benchmark and a competition
  track (§3 "claims that must NOT be made").

---

### Venue: paper 2 is a JOURNAL paper (author, 2026-08-21)

Papers 1 and 3 are conference papers; paper 2 is the journal one. That is a
structural constraint, not a length one, and it changes what has to be in it.

**A conference paper carries one sharp result. A journal paper has to be a
complete treatment** — methodology, comprehensive evaluation, negative results,
limitations, and enough detail to reproduce. This campaign is unusually well
suited to that, because most of what it produced is exactly the material a
conference paper would have to cut.

**The four contributions, all clear of paper 1 and paper 3:**

- **C1 — Protocol.** A leak-free evaluation ladder for closed-set depth person
  identification, and a quantification of what each rung removes: rgb
  99.99 -> 5.59 %, depth 98.36 -> 6.70 % across R0 -> R4. The methodological
  point generalises past this dataset: random hold-out is valid for independent
  samples and video frames are not independent.
- **C2 — Attribution.** The mechanism suite: what the accuracy is *of*. At R3
  the background with the person inpainted out (38.57 %) BEATS the full frame
  (34.82 %) while the person alone scores 8.65 %. The within-session number is
  the room.
- **C3 — Measurement validity.** The sensor-geometry work of §13.12–§13.14:
  74 % of walking frames hold a clipped body; `stature_mm` drifts 89.5 mm per
  metre of range against a 105 mm between-subject SD; features anchored on a
  clipped body are placed on the wrong anatomy. And the operating point that
  follows — 19.04 % raw, 28.06 % on valid frames, ~43 % with 2.5 s of
  integration.
- **C4 — Modality.** RGB's advantage is clothing and is protocol-dependent:
  53.0 pp at R3, 5.3 pp at R4, converging to ~0.5 pp with the corrected head.

Plus a **negative-results section** that a conference paper could not afford:
gait is untestable on BIWI and why (§13.8); de-trending features against range
costs 24 pp at R1 (§13.12); score-level fusion does not realise a proven
complementarity (§13.10); the CNN is indifferent to depth precision — 4 bits
equals 16 (§8.4) — which is itself the cleanest evidence that it reads outline,
not 3D shape.

**THE JOURNAL-SPECIFIC RISK IS EXTERNAL VALIDITY.** Every headline number comes
from one 28-subject corpus. A conference reviewer accepts that; a journal
reviewer asks whether it generalises. Three honest responses, in order of
preference:

1. Add a second public depth corpus with multi-session subjects, run the ladder
   only (not the full suite), and show the R0-to-R4 collapse reproduces. This
   is the strongest answer and the only one that fully closes the objection.
2. Report the in-house corpus (wave 8, §12.6) as a limited second site — it has
   no userMap and no recording-disjoint rung, so it can support R0/R1 only, and
   the room-vs-identity confound must be stated. Weak but honest.
3. Frame BIWI explicitly as a case study and argue C1 generalises by
   construction, since the independence violation is a property of video, not of
   this dataset. Defensible for C1, NOT for C3's operating point.

Decide this before drafting: it determines whether §13.12's ~43 % is presented
as *the* operating point or as *this corpus's* operating point.

**Positioning.** Cite paper 1 for tracked-joint anthropometry and paper 3 for
the FOV-clipping diagnosis and multi-frame fusion; claim neither. Paper 2's
distinctive setting is the one both leave open: **closed-set identification
from the depth image and its shipped user map, with no joint tracking and no
open-set machinery.** The CNN's failure to recover geometry that tracked joints
make explicit is a paper-2 result that *depends* on paper 1 existing, and is
the cleanest way to cite it without borrowing from it.

## 4. Experiment design

### 4.1 The protocol ladder — the decision that drives everything

A closed-set softmax classifier **cannot** be evaluated identity-disjoint (an unseen
identity has no output unit). So disjointness must live in session/recording/time. State
this in the paper as a design fact, not an apology; a reviewer asking for subject-disjoint
evaluation is asking for paper 3.

| policy | train → test | K | chance | isolates |
|---|---|---|---|---|
| `R0_frame_random` | random 80/20 inside Training | 50 | 2.00 % | nothing — the 2023 policy |
| `R1_block` guard 0 | contiguous block per recording | 50 | 2.00 % | block baseline |
| `R1_block` guard *g* | same, guard band before val | 50 | 2.00 % | **temporal adjacency, cleanly** |
| `R3_cross_recording` | Testing/Still → Testing/Walking | 28 | 3.57 % | recording + motion regime |
| `R4_cross_session` | Training(A) → Testing/Walking(B) | 28 | 3.57 % | **different day + clothes — PRIMARY** |

`Testing/Still` is a *training resource*; `Testing/Walking` is the single universal test
set. That makes R3→R4 a one-variable contrast on byte-identical test frames.

### 4.2 Controlled modality comparison
One manifest, identical frame IDs for both modalities (enables McNemar / paired bootstrap);
one decode+resize+normalise policy (RGB gets AREA, fixing the 2023 aliasing asymmetry);
ImageNet init for both architectures as a **fixed control** (paper 3 owns init attribution);
identical optimiser settings (2023 gave `clipvalue=0.1` to ViT only).

### 4.3 Mechanism suite — this is what answers "why"
All conditions are single controlled edits at fixed protocol, run at R0 and the strictest
rung. BIWI ships per-frame `_userMap.pgm`, so person/background separation is exact and free.

| condition | edit | if geometry | if scene |
|---|---|---|---|
| FULL | unmodified | — | — |
| PERSON | background → constant | ≈ FULL | ≪ FULL |
| BG-PLATE | person removed, **inpainted** | ≈ chance | ≫ chance |
| BG-HOLE | person removed, hole kept | controls silhouette leakage via the hole | — |
| **SWAP** | person A composited into background B | prediction follows **A** | prediction follows **B** |
| SIL | binarised mask, depth discarded | < PERSON | — |
| SCALE-REMOVED | fixed centroid distance / constant apparent size | drop ⇒ it was a size detector | — |
| BITS | 16→1 bits at fixed global range | flat then knee | — |

**SWAP is the centrepiece** — it is causal, not an ablation, so it can't be dismissed with
"you damaged the input". **Prioritise SCALE-REMOVED**: §5.4 shows apparent size and image
position dominate the trivial-cue floor.

### 4.4 Measurement
Unit of analysis is the **subject**, not the frame (frames within a recording are not
independent). Cluster-bootstrap over subjects. Pre-register an MDE (~8 pp) and refuse finer
comparisons. 5 seeds standard, 10 on headline cells. Every table carries a chance column and
a chance-multiplier column — that is how "usable" is reported without a SOTA claim.

### 4.5 Phases
- **Phase 0** — forensics + gates (mostly done; §5, §7).
- **Phase 1** — harness + legacy reproduction + determinism check (~5 GPU-h).
- **Phase 2** — the ladder, ×2 modalities ×5 seeds + label permutation (~40 GPU-h) → **gate**.
- **Phase 3** — mechanism suite (~45 GPU-h) → **gate**.
- **Phase 4** — parity/scaling: INIT×MODALITY, ConvNeXt, bits axis, accuracy-vs-K (~60 GPU-h).
- **Phase 5** — confirmatory: seed top-ups, efficiency benchmark as a measured negative
  result, estimator-sensitivity appendix (~30 GPU-h).

Total ≈ 180 GPU-h, ~8 days wall at `%16` array concurrency. Defer the human-rater study —
it needs ethics, not compute, and the thesis survives without it.

---

## 5. Measured facts `[LOCAL]` — cannot be re-derived on the new laptop

Source: BIWI `Training/` only, at `G:\biwi`, via the committed `hiride_*.py`.
Re-derive on Nibi with the prep + floor jobs.

### 5.1 Census
23,904 frames, 50 subjects (`000`–`049`), 5 files per frame, **0 incomplete frame groups**.
Per-subject 305–761 frames (median 475). Inter-frame timestamp delta is a **constant 84
units** (p10 = p90 = 84), so guards can be quoted from data rather than assumed.

**Confirmed on the full staged tree `[CLUSTER]`** (prep job 18530985, both archives):

| corpus | frames | subjects |
|---|---|---|
| `Training` (outfit A) | 23,904 | 50 |
| `Testing/Still` (outfit B) | 3,931 | **28** |
| `Testing/Walking` (outfit B) | 11,446 | **28** |
| **total** | **39,281** | — |

`depth = userMap = rgb = 39,281` and **0 incomplete frame groups**. Extraction of both
archives to `$SLURM_TMPDIR` takes ~4 min; the cue pass runs at ~320 frames/s (~2 min total).
Both Testing sequences carry the **same 28 subjects**, so `R3_cross_recording` and
`R4_cross_session` are both constructible — they could only *raise* during local development,
where only `Training/` existed.

### 5.2 userMap forensics
- Values run **0–6** — **Microsoft Kinect SDK v1 *player indices*** (verified against the
  SDK docs and the dataset's own documentation, 2026-08-31 — an earlier note here said
  "OpenNI user indices", which is wrong: NITE user IDs are not capped at 6, MS SDK's are;
  and BIWI was captured with the MS SDK while OpenNI+NITE was used for the authors'
  *separate* IAS-Lab RGBD-ID dataset). Binarise `> 0`, **never `== 1`** (subject 022
  changes index mid-recording — the SDK assigns a NEW random player slot when it
  re-acquires a lost user, per its own docs; `== 1` silently deletes part of a recording).
- **22.3 %** of frames have a completely empty userMap, and in **all 50 subjects** these form
  **exactly one contiguous mid-recording run** (000: 376–468 of 596; 001: 228–320 of 421;
  002: 284–380 of 511; 003: 260–344 of 412; 004: 176–272 of 344; 005: 236–340 of 419).
  A pose regime (walk-away / tracker loss), not random dropout. Hence `eligible_mask()` is
  applied to **every** condition so ablations never compare different pose distributions.

### 5.3 Geometry
- FOV clipping from the shipped masks, eligible frames: top edge 3.6 %, bottom 13.1 %,
  **both 2.2 %, full-body 85.4 %**.
- **This contradicts paper 3's handoff** ("100 % of Training frames clip at top AND bottom;
  0 of 13,426 are full-body"). Paper 3's figure is most likely an artifact of its slab+LCC
  foreground picking up edge-touching background blobs. **Adjudicate internally before
  either paper is submitted** — both describe the same files, and a reviewer who reads both
  damages both.
- Person median depth 1819–3975 mm (median 2955); person depth extent (p99−p1) median
  419 mm; background median depth 3842 mm.
- Depth reaches **16,524 mm**, not the ~4,500 assumed in earlier planning. Redo any
  dynamic-range arithmetic accordingly.
- Background plates differ between recordings by a median of only **55 mm** (min 23, max
  408; nearest-other median 27). One room, fixed camera — so "the model read the room" is a
  *weak* hypothesis on BIWI Training. **The leak is temporal adjacency, not scene
  memorisation.** Keep BG-PLATE (any above-chance result is then pure recording nuisance),
  but do not build the story on it.

### 5.4 The trivial-cue floor — the cheapest and most load-bearing result
13 hand-computed scalars (person px count, bbox h/w, centroid x/y, person depth
median/p1/std/range, background median, valid fraction, edge-touch flags) + random forest.
Chance = 2 %. **Features use the shipped userMap, i.e. ground-truth segmentation the CNN
never had — this is a floor on "geometry given perfect segmentation", not a like-for-like
CNN baseline. Say so in the caption.**

*(a) Exploratory, stride 4, N_train **unmatched** (5 model seeds):*

| split | acc | × chance | n_train |
|---|---|---|---|
| R0 frame-random | **68.48 % ± 0.79** | 34.2× | 3,706 |
| block guard 0 | 34.26 % ± 0.29 | 17.1× | 3,706 |
| block guard 50 | 30.05 % ± 0.53 | 15.0× | 3,367 |
| block guard 150 | 25.38 % ± 0.16 | 12.7× | 2,842 |

n_train shrinks with the guard, so this sweep conflates adjacency with data starvation.
That confound is why matching was built into the library.

*(b) Committed pipeline, stride 8, N_train **matched at 867** (3 seeds) — the reference:*

| split | acc | × chance |
|---|---|---|
| R0 frame-random | 54.98 % ± 0.77 | 27.5× |
| block guard 0 | 20.70 % ± 0.29 | 10.4× |
| block guard 25 | 18.15 % ± 0.52 | 9.1× |
| block guard 50 | 16.56 % ± 0.34 | 8.3× |
| block guard 100 | 16.43 % ± 0.35 | 8.2× |
| block guard 150 | 14.98 % ± 0.26 | 7.5× |
| **label permutation** | **1.45 %** | 0.7× (chance 2.00 %) ✓ |

Absolute values are lower than (a) because stride 8 halves the data; the *pattern* is the
same. Re-run at stride 1 on Nibi for publishable numbers.

*(c) **Full data, stride 1, both archives `[CLUSTER]`** — the publishable configuration:*
eligible **27,983 of 39,281 frames (71.2 %)** — note this is lower than Training-only's
77.7 %, so `Testing/` carries proportionally more empty/degenerate masks.

| rung | acc | per-subj | n_train | n_test | 1/K | majority |
|---|---|---|---|---|---|---|
| **`R0_frame_random` (2023 policy)** | **89.38 % ± 0.13** | 89.12 % | 13,335 | 3,703 | 2.00 % | 3.70 % |
| `R0_frame_random_matched` | 79.97 % ± 0.12 | 77.91 % | 7,324 | 3,703 | 2.00 % | 3.70 % |
| `R1_block` guard 0 | 31.81 % ± 0.23 | 31.22 % | 7,324 | 3,724 | 2.00 % | 3.33 % |
| `R1_block` guard 150 | 17.73 % ± 0.09 | 16.71 % | 7,324 | 3,724 | 2.00 % | 3.33 % |
| `R3_cross_recording` | 8.55 % ± 0.19 | 9.10 % | **1,821** | 5,642 | 3.57 % | 4.47 % |
| **`R4_cross_session`** | **5.35 % ± 0.22** | 5.73 % | 7,894 | 5,642 | 3.57 % | **4.47 %** |
| null (50-class, guard 150) | 2.58 % ± 0.26 (max 3.01) | — | — | — | 2.00 % | 3.33 % |

**The fully attributed decomposition of the 2023 number.** Each step changes exactly one
thing, and the R0-vs-R1 steps now share a matched `n_train` and near-identical test sizes:

| step | Δ | what it isolates |
|---|---|---|
| 89.38 → 79.97 | −9.4 pp | training-set size (R0 holds out only 20 % per recording) |
| 79.97 → 31.81 | **−48.2 pp** | **interleaved vs contiguous split — the core leak** |
| 31.81 → 17.73 | −14.1 pp | temporal adjacency inside the block boundary (guard sweep) |
| 17.73 → 5.35 | −12.4 pp | session + clothing change |

**Read R4 against the majority-class rate, not 1/K.** Its 5.35 % sits barely above the
4.47 % obtained by always predicting the most frequent test subject. `hiride_floor.py`
computes an empirical null band per rung so this is measured rather than argued.

**Measured null bands `[CLUSTER]`** (10 permutation draws each, permuted within the rung's
own label space):

| rung | accuracy | null | Δ over null | 1/K | majority |
|---|---|---|---|---|---|
| `R1_block` guard 150 | 17.73 % ± 0.09 | 2.98 % ± 0.29 | **+14.75 pp** | 2.00 % | 3.33 % |
| `R3_cross_recording` | 8.55 % ± 0.19 | 3.67 % ± 0.31 | **+4.88 pp** | 3.57 % | 4.47 % |
| `R4_cross_session` | 5.35 % ± 0.22 | 3.92 % ± 0.16 | **+1.43 pp** | 3.57 % | 4.47 % |

**R4 is detectably above its null but the effect is tiny.** 5.35 % against a null of
3.92 ± 0.16 is ~9 null-SD and clears the null's max (4.17 %), so it is not zero — but it is
only 1.43 pp above the permutation null and 0.88 pp above simply predicting the most frequent
test subject. On 28 subjects, that is not a usable identification signal.

**The R3-vs-R4 contrast is the sharp result.** Both are scored on byte-identical test frames;
R3 trains on 4.3× *less* data. Above their own nulls: R3 **+4.88 pp**, R4 **+1.43 pp**. The
session change destroys roughly 70 % of the recoverable signal, and it does so despite R4
having far more training data. Session shift, not data quantity, is what breaks it.

⚠️ **Do not quote the first per-rung null run** (R1 2.58, R3 2.34, R4 2.66). It permuted the
**global 50-class** label vector, pitting a 50-way null against a 28-way task — which is why
R4's null came out *below* its own 1/K of 3.57 %, an impossible value that is what exposed the
bug. Fixed to permute within `tr ∪ te`. An earlier claim in this document that the 28-class
null "lands near 5 %" was also unfounded extrapolation; the measured value is 3.92 %.

**R3 earns its place after all, and is back in Wave 2.** It trains on 1,821 frames (~65 per
subject, **4.3× fewer** than R4's 7,894) yet scores 8.55 % against R4's 5.35 % **on a
byte-identical test set**. Less data, better accuracy — the only difference being whether
training came from the same session. That is a clean demonstration that the session gap
dominates the data-quantity effect. Its starvation must still be stated whenever the
absolute number is quoted; the caveat is about interpreting 8.55 %, not about the contrast.

**Full guard sweep** (all at matched `n_train = 7,324`, byte-identical test frames, so the
fall is caused by temporal adjacency alone): guard 0 → 31.81 ± 0.23, 25 → 26.18 ± 0.09,
50 → 19.44 ± 0.05, 100 → 18.70 ± 0.13, 150 → 17.73 ± 0.09.

**This is the paper's spine: 89.4 % → 5.4 %, same features, same model, same data, only the
split changes.** Thirteen hand-computed scalars reach 89.4 % on 50-way ID under the 2023
policy; the published CNN number was 0.99, so a 58.5 M-parameter network buys roughly ten
points over person-pixel-count plus bounding-box geometry.

Four things to read carefully:

1. **The guard sweep is attributable** — `N_train` is matched at 7,324 across all five rungs
   and the test frames are byte-identical, so the 31.81 → 17.73 fall (**14.1 points**) is
   caused by temporal adjacency alone.
2. **R0-vs-R1 was NOT attributable** as first run: R0 held out only 20 % per recording and so
   trained on 13,335 vs the block rungs' 7,324. `R0_frame_random_matched` now subsamples R0
   to the same per-recording counts. Locally, matching costs ~7 points (54.98 → 48.05), so
   expect the true R0→R1 gap to be ~50 points, not ~58.
3. **The null calibration passes, and it is not a leakage probe.** A *global* per-frame label
   permutation destroys the subject↔feature relationship, so a test frame's near-duplicate
   twin carries an unrelated label and matching it yields chance — it **cannot** detect
   adjacency leakage. It measures harness soundness and locates the null, which sits above
   1/K because a permutation preserves class marginals and a noise-fitted RF drifts toward
   frequent classes. Empirically (5 draws, local): mean 2.24 % ± 0.40, max 2.90 %, against a
   majority-class rate of 3.31 %. The cluster's 2.39 % is inside that band. **The real
   leakage evidence is the 1-frame nearest-neighbour gap and the guard sweep.**
4. **R3 is data-starved, not merely strict.** `Testing/Still` is 3,931 frames over 28
   subjects, ~71 % eligible → `n_train = 1,821`, about **65 training frames per subject**.
   Its 8.55 % conflates protocol strictness with starvation. Per the original design
   criterion (drop R3 if < 100 frames/subject) it is **not viable for CNN training** — report
   it as a limitation and keep the CNN sweep on R0/R1/R4.

**The headline finding at R4: hand-crafted geometry does not survive a session change.**
5.35 % against 3.57 % chance is ~8 frame-level SE above chance but the correct unit of
analysis is the **subject** (n = 28), where it is not defensibly above chance. Consistent
with attribution: at guard 150 the dominant cues are `cent_y` (importance 0.169, leave-one-out
−3.76 pp) and `bg_med` (−2.04 pp) — **vertical image position and background depth**, i.e.
framing, which is exactly what fails to transfer to a different day's capture.

**This puts us in the pre-registered fallback branch _for the floor_ — but not yet for the
paper.** The open question is whether a CNN beats 5.35 % at R4. If it does, that is the
positive contribution: it finds transferable structure that 13 scalars do not. If it does
not, the finding is that closed-set depth ID on BIWI does not transfer across sessions and
the literature's numbers are protocol artifacts. `hiride_train.py` must therefore prioritise
**R4, with R1 guard 150 as the within-session reference.**

**Performance note.** `LogisticRegression` is deterministic — the seed only reseeds the RF
bootstrap — so running it `--seeds` times cost N-fold for zero variance information, and
multinomial LBFGS over 50 classes on the full pool takes minutes per fit. That is what made
the first full-data run appear to hang. `--models` now defaults to `rf` alone; logreg is
opt-in, single-seed, and `--logreg-max-iter` defaults to 1000. Per-fit progress is printed.

**Feature attribution** (strictest guard): `cent_y` 0.154, `bbox_h` 0.140, `cent_x` 0.109,
`n_person_px` 0.105, `p_med` 0.087. Leave-one-out: removing `cent_y` costs the most
(−4.4 pp; −5.6 pp in config (a)). **The dominant cue is where the person stood and how big
they appeared — framing/position nuisance, not body geometry.** This is why SCALE-REMOVED
is the priority mechanism condition.

### 5.5 Split-library validation (full Training, stride 1)
`test_hiride_splits.py --root G:\biwi` → **ALL INVARIANTS HELD**. n_train = **9,670 at every
guard**, val 1,931, test 4,803, all byte-identical across guards; min train→test gap 77
frames; test stable across seeds while train varies.

**And the single most quotable measurement in the whole audit:** under the 2023
frame-random policy the **minimum gap from a test frame to the nearest training frame of the
same recording is 1 frame** — median 1 across all 50 recordings. That one number is the
mechanical explanation of the 0.99.

---

## 6. Code — one amended commit on `master` (`git@github.com:bearnl/toolbox`)

| file | role |
|---|---|
| `hiride_pgm.py` | numpy-only PGM reader — venv311 has **no cv2**, nothing may depend on it |
| `hiride_data.py` | manifest keyed on the **filename** + named split policies R0–R4 |
| `hiride_prep.py` | one pass → manifest, 13 cues, background plates, ~12 large shards |
| `hiride_floor.py` | trivial-cue floor across the ladder + label permutation + attribution |
| `test_hiride_splits.py` | invariant tests; run before submitting any wave |
| `hiride_train.py` | the patched trainer: one (policy, modality, arch, condition, seed) cell |
| `hiride_collate.py` | ladder table over `results_*.json` with the floor alongside |
| `hiride_stats.py` | subject-cluster bootstrap CIs + paired RGB-vs-depth McNemar from `cm_*.npz` (needs `sequence_v2` cells) |
| `hiride_adjacency.py` | pixel-level near-duplicate measurement: \|Δdepth\|, silhouette IoU, \|ΔRGB\| vs lag, against between-subject / R3 / R4 distances (CPU, minutes) |
| `make_runs.py` | emits every wave's runs file: `--wave {2,3,4,5,6,7}` → 49/100/30/60/90/40 lines |
| `hiride_census.py` | per-sequence medians of the 13 cues + the same-subject Training→Walking shift |
| `hiride_signal.py` | CPU diagnostic: why the depth-RGB margin is what it is; gates the slab wave |
| `hiride_fov_check.py` | adjudicates the paper-2 vs paper-3 FOV-clipping contradiction (§11.1) |
| `hiride_inhouse_check.py` | what the in-house dataset can support: labels, provenance, masks (§11.1) |
| `hiride_inhouse_probe.py` | follow-up: splice scan (is each index run one recording?) + why the slab fails |
| `hiride_inhouse_prep.py` | in-house → a BIWI-format prep dir (no cues, no mask); ladder only |
| `hiride_plates.py` | per-recording background plates + global hole fill, for `bg_plate` |
| `hiride_report.py` | the three paper tables from all `results_*.json`; `--latex` for `tables.tex` |
| `run_hiride_prep.slurm` | CPU-only staging job (`.rar` → `$SLURM_TMPDIR`) |
| `run_hiride.slurm` | GPU job, single cell or array mode via `RUNS_FILE` |
| `HIRIDE_RERUN.md` | operating instructions |
| `.gitattributes` | forces LF so the `.slurm` doesn't reach Linux with CRLF |

Invariants are asserted, not assumed: test+val byte-identical across guards; N_train matched
per recording; a reference guard that would starve a recording **raises**; R3/R4 **raise** if
`Testing.rar` was not staged.

Three real bugs were caught by local testing before commit: matching ran the wrong direction
(11,156 vs 9,326); guard=300 silently un-matched 15 of 50 recordings; and the matching
reference ignored the eligibility filter.

---

## 7. Cluster facts `[CLUSTER]` and what to run next

**Access.** `ssh nibi.alliancecan.ca`, user `chenzz`, auth via the 1Password SSH agent.
`$SCRATCH` = `/scratch/chenzz`.

**Data.** `$SCRATCH/datasets/Training.rar` (5.3 G, 119,571 entries = 23,904 × 5 + dirs) and
`Testing.rar` (2.9 G, 76,944 entries = 15,377 × 5 + dirs).
**Testing is complete — it ships `_rgb.jpg` AND `_userMap.pgm`**, so the cross-session
modality comparison and the mask-based mechanism conditions are all available.
Layout: `Testing/Still/<subj>` and `Testing/Walking/<subj>`, folders named `000`,`001`,… —
*identical to Training's*, which is exactly why folder-based labelling merged the sessions.
Filenames carry the session letter: `001a_000153-d_106271072_skel.txt`.

**Repo location on Nibi: `~/toolbox`** (a checkout containing `depth_alexnet.py`,
`siamese.py`). `cd ~/toolbox` before running anything — `python test_hiride_splits.py` from
`~` fails with "No such file".

**Quota.** `/home` 8,410 MiB / 50 GiB, 100 K / 500 K files. `/scratch` 48 GiB / 1024 GiB,
**1,024 / 1,000 K files**. `/project` (def-czarnuch) **457 GiB / 931 GiB, 264 K / 500 K
files**. `/nearline` (group) 20 GiB / 9537 GiB, 117 / 1025 files. Prep writes ~12 files, not
~196 K — never extract to persistent storage. Default `OUT_DIR` is `$SCRATCH/hiride2/prep`;
consider `/project` instead if Alliance's scratch purge becomes a concern (re-running prep is
only ~20–40 min, so this is a convenience, not a risk).

**`$SLURM_TMPDIR` does not exist on login nodes**, so the staged BIWI tree — and therefore
`test_hiride_splits.py` — can only run inside a job. `run_hiride_prep.slurm` now runs the
invariant test itself, right after extraction and before prep, and aborts the job if any
invariant fails.

**`find ~/projects` and `find ~/nearline` do not work.** `~/projects/def-czarnuch` and
`~/nearline/def-czarnuch` are **symlinks** (to `/project/6005175` and `/nearline/6005175`),
and `find` does not follow symlinks without `-L`. A recon sweep that missed mensa/in-house
this way proves nothing — use `find -L` or the resolved paths. `id` gives the group as
`6005175(def-czarnuch)`.

**2023 job configuration, for reference** (`~/paper-depth.sh`): `gpu:t4:2`, `mem=187G`,
`StdEnv/2020 gcc/9.3.0 cuda/11.1 opencv/4.4.0 cudnn`, `venvs/venv38`, array `18-26`,
`datadirs=('biwi' 'mensa' 'inhouse')`, `models=('alexnet' 'old' 'vit')`,
`base_data_dir=/home/chenzz/scratch/datasets/`. That directory now holds only the two
`.rar` files — the extracted datasets are gone from scratch, consistent with the 1,024-file
count. `~/depth.py` + `~/paper2.sh` belong to the *pre-segment* draft, not paper 2.

**Environment.** `module load StdEnv/2023 python/3.11 cuda cudnn opencv`; venv
`~/venvs/venv311` = Python 3.11.5, **TF 2.15.1**, numpy 1.26.4, sklearn 1.4.2, scipy 1.14.1,
**cv2 MISSING, pandas MISSING** (the opencv module's bindings are not visible inside the
venv). Static `unrar` 7.00 at `$HOME/.local/rar/unrar`; prepend
`$HOME/.local/rar:$HOME/bin/rar:$HOME/bin` to `PATH`.

**Scheduler.** Accounts `def-czarnuch_cpu` (FairShare 0.385) and **`def-czarnuch_gpu`**
(0.262) — GPU jobs must use the `_gpu` account. `MaxArraySize` 10000. GPU GRES per paper 3's
`run_biwi.slurm`: `nvidia_h100_80gb_hbm3_{1g.10gb,2g.20gb,3g.40gb}`; `gpubackfill` also
exposes `gpu:a100:8`. AlexNet at 256² needs only `1g.10gb`.

**Everything below has been run.** Kept as the recipe if prep or the floor ever needs
re-deriving (e.g. on a different cluster). Prep is certified — do NOT re-run it to "check".
```bash
sbatch --account=def-czarnuch_cpu --export=ALL,NO_SHARDS=1 run_hiride_prep.slurm  # cues only, ~20-40 min
python hiride_floor.py --prep $SCRATCH/hiride2/prep --out $SCRATCH/hiride2/results # seconds, CPU
sbatch --account=def-czarnuch_cpu run_hiride_prep.slurm                            # full shards, ~13 GB
sbatch --account=def-czarnuch_cpu --time=0:40:00 --mem=32000M --cpus-per-task=2 \
  --wrap 'cd ~/toolbox && source ~/venvs/venv311/bin/activate && python hiride_plates.py --prep $SCRATCH/hiride2/prep'
python make_runs.py --wave N > runsN.txt                                           # then the GPU array
sbatch --account=def-czarnuch_gpu --array=1-$(wc -l < runsN.txt)%8 \
       --export=ALL,RUNS_FILE=$PWD/runsN.txt run_hiride.slurm
# wave 4 (ConvNeXt) additionally needs --gres=gpu:nvidia_h100_80gb_hbm3_2g.20gb:1 and the
# ImageNet weights pre-cached on a LOGIN node (compute nodes have no internet):
#   python -c "import tensorflow as tf; tf.keras.applications.ConvNeXtTiny(include_top=False, weights='imagenet', input_shape=(256,256,3))"
```

**Three gates before any GPU time**
1. **The invariant test must pass** on the staged tree. Now automatic inside the prep job.
2. **Label permutation must return chance.** Locally 1.45 % vs 2.00 %. Anything materially
   above chance means the split still leaks — fix before submitting anything.
3. **`R4_cross_session` must not raise.** It needs `Testing.rar` staged; the archive listing
   confirms the frames exist, so a failure here is a staging bug, not a data gap.

**All datasets located `[CLUSTER]`.** The earlier sweep that appeared to show "only logs
remain" had searched `~/projects` and `~/nearline`, which are **symlinks `find` refuses to
enter without `-L`**. With `-L`:

| path | contents |
|---|---|
| `/project/6005175/chenzz/datasets/inhouse` | in-house **extracted PNGs** |
| `/project/6005175/chenzz/datasets/mensa`, `mensa_extracted`, `pre-seg/mensa` | mensa, extracted |
| `/nearline/6005175/chenzz/rawdata/biwi/{Training,Testing}.rar` | BIWI archive backup |
| `/nearline/6005175/chenzz/rawdata/{leo-recording,mycapture,stephen-stair-dk,stephen-record}` | in-house `.mkv` sources |
| `/nearline/6005175/chenzz/rawdata/myrecording` | Ottawa / Nanjing Rd clips — not a person dataset |

**The in-house dataset is recovered `[CLUSTER]`, and the `.mkv` files are not needed.**
`kinect2png.py` writes `{label}_{idx}_{depth|rgb}.png`, so the person's name is already *in
the filename* of the extracted PNGs on `/project`. The 2023 failure was purely the **parser**
— `load_inhouse` took `split('_')[-2]`, the frame index, and `StaticHashTable`'s
`default_value=0` absorbed every miss. Reconstructing labels from filenames gives:

| leo | stephen | ranyi | lirunze | man1 | bear | lady1 | lady2 | man2 | xiaoyu | total |
|---|---|---|---|---|---|---|---|---|---|---|
| 2454 | 855 | 665 | 545 | 527 | 527 | 523 | 373 | 370 | 312 | **7151** |

14,302 files = 7,151 depth + 7,151 RGB, so pairing is complete. **10 identities, 7,151
frames** — note the paper's *frame* count (7,151) was right and only its participant count
(80 / 90) was wrong.

Two properties that must be handled before in-house is used for anything:
1. **Severe class imbalance.** `leo` is 2,454 / 7,151 = **34.3 %**, so the honest baseline is
   the *majority-class rate of 34.3 %*, not uniform chance of 10 %. Report against 34.3 %.
2. **There are no `userMap` masks** — `kinect2png.py` writes only `_depth.png` and `_rgb.png`.
   All 13 cues and every mask-based mechanism condition (PERSON / BG-PLATE / SIL / SWAP)
   require a person mask, so in-house needs its own slab + largest-connected-component
   foreground first. Keep it as a **Phase 4/5 sensor-generation replication**; do not let it
   delay the BIWI spine. Also: reading its 16-bit PNGs needs `tf.io.decode_png(...,
   dtype=tf.uint16)` since the venv has no cv2 and `hiride_pgm.py` only parses PGM.

`mensa_extracted` holds 8,996 files (`mensa` itself only 62). Together with in-house that is
23,298 of `/project`'s 264 K used inodes — **leave both where they are, do not copy to
scratch**.

**Do not go down the `.mkv` route.** `/nearline` is tape-backed and, per `run_biwi.slurm:88-91`,
**not mounted on compute nodes**; and `kinect2png.py` imports `segment_k4a`, which needs the
Azure Kinect SDK that Nibi almost certainly lacks. The extracted PNGs make it unnecessary.

Two traps in the in-house naming, for whoever fixes the parser:
- `mycapture` labels come from `filename.split('-')[2]`: `mar-22-ranyi-dk-1.mkv` → `ranyi` ✓.
- `stephen-stair-dk` files are all named `record-bear-dk-<N>.mkv`, but their labels come from
  `label_map[<N>]` → {1,2,9→stephen; 3,4→lady1; 7,8→lady2; 5→man1; 6→man2}. **The "bear" in
  those filenames is misleading** — the identity is the trailing index, not the name.
- `stephen-record/` also exists, with *overlapping* basenames (`record-bear-dk-5.mkv`,
  `-11.mkv`) and was deliberately **not** in `kinect2png.py`'s directory list. Index `11` is
  absent from `label_map`, so adding that directory naively raises `KeyError`. Leave it out.

What the audit settled regardless: **mensa classes are annotation tracks, not verified
identities**, so no leak-free split exists for it — it belongs in the paper as a documented
exclusion. **In-house room is confounded with identity** (each recording directory holds a
disjoint set of people), so cross-room generalisation is untestable at 10 identities; its role
is a sensor-generation replication of the *shape* of the BIWI result, chance 10 %. BIWI carries
the spine, and its Testing archive is complete.

---

## 8. Results — the complete set `[CLUSTER]`

**Regenerate, never retype:** `python hiride_report.py --runs $SCRATCH/hiride2/runs --floor
$SCRATCH/hiride2/results` (add `--latex` for `tables.tex`), and `python hiride_stats.py
--runs $SCRATCH/hiride2/runs --boot 2000` for the subject-cluster CIs. The tables below are
that output as of 2026-08-18, kept here so a reader with no cluster access can follow the
argument. `±` is the SD over 5 seeds (`hiride_report.py` uses ddof=1; `hiride_collate.py`
uses ddof=0, which is why its ± is slightly smaller — quote the report).

### 8.1 The protocol ladder

| split | mod | arch | acc (%) | per-subj | macro-F1 | chance | maj | floor | null |
|---|---|---|---|---|---|---|---|---|---|
| R0 frame-random | depth | alexnet | 98.36 ± 2.47 | 98.42 | 0.984 | 2.00 | 3.70 | 89.38 | — |
| R0 frame-random | rgb | alexnet | 99.99 ± 0.02 | 99.99 | 1.000 | 2.00 | 3.70 | 89.38 | — |
| R1 block g150 | depth | alexnet | 62.25 ± 6.05 | 60.26 | 0.587 | 2.00 | 3.33 | 17.73 | 4.40 |
| R1 block g150 | depth | cnxt-in | 78.02 ± 3.38 | 76.43 | 0.761 | 2.00 | 3.33 | 17.73 | 4.40 |
| R1 block g150 | rgb | alexnet | 91.94 ± 1.18 | 90.44 | 0.900 | 2.00 | 3.33 | 17.73 | 4.40 |
| R1 block g150 | rgb | cnxt-in | 99.22 ± 0.40 | 98.96 | 0.990 | 2.00 | 3.33 | 17.73 | 4.40 |
| R3 cross-recording | depth | alexnet | 34.82 ± 1.68 | 35.60 | 0.384 | 3.57 | 4.47 | 8.45 | 3.79 |
| R3 cross-recording | depth | cnxt-in | 36.74 ± 3.24 | 37.52 | 0.376 | 3.57 | 4.47 | 8.45 | 3.79 |
| R3 cross-recording | rgb | alexnet | 79.51 ± 2.26 | 79.58 | 0.785 | 3.57 | 4.47 | 8.45 | 3.79 |
| R3 cross-recording | rgb | cnxt-in | 73.23 ± 1.42 | 74.10 | 0.735 | 3.57 | 4.47 | 8.45 | 3.79 |
| **R4 cross-session** | depth | alexnet | **6.70 ± 0.97** | 6.81 | 0.024 | 3.57 | 4.47 | 5.35 | 4.30 |
| R4 cross-session | depth | cnxt-in | 8.45 ± 1.65 | 8.60 | 0.050 | 3.57 | 4.47 | 5.35 | 4.30 |
| **R4 cross-session** | rgb | alexnet | **5.59 ± 2.15** | 5.96 | 0.018 | 3.57 | 4.47 | 5.35 | 4.30 |
| R4 cross-session | rgb | cnxt-in | 10.72 ± 3.46 | 10.48 | 0.058 | 3.57 | 4.47 | 5.35 | 4.30 |

**Paired modality contrast** (identical test frames, subject-cluster CI over 5 seeds):
R1 rgb−depth **+29.7 pp** (se 2.8), R3 **+44.7** (se 1.5), R4 **−1.1** (se 0.8), every R4
seed's CI straddling zero. Within a session RGB dominates (clothing colour); across a
session neither modality survives. R4 seed 2 puts RGB at 1.90 %, *below* chance — the
clothing cue actively misleads once the clothes change.

### 8.2 Mechanism suite — depth (alexnet, 5 seeds)

| condition | R0 | R1 g150 | R3 | R4 |
|---|---|---|---|---|
| full frame | 98.36 | 62.25 | 34.82 | 6.70 |
| person only | 78.72 | 23.31 | 8.65 | 7.87 |
| person, re-centred | 69.77 | 23.81 | 9.08 | **11.92** |
| person, size+position removed | 76.59 | 47.62 | 13.76 | **12.45** |
| person removed (hole kept) | 92.58 | 55.41 | **35.80** | 5.69 |
| person removed (plate, no hole) | 99.91 | 97.16 † | **38.57** | 4.92 |
| silhouette | 93.63 | 27.93 | 7.48 | 10.06 |
| silhouette, size+position removed | 88.75 | 52.73 | 13.71 | **14.59** |

† structural, not a scene measurement — see §0.

### 8.3 Mechanism suite — rgb (alexnet, 5 seeds)

| condition | R0 | R1 g150 | R3 | R4 |
|---|---|---|---|---|
| full frame | 99.99 | 91.94 | 79.51 | 5.59 |
| person only | 99.86 | 84.48 | 47.81 | **14.46** |
| person, re-centred | 99.49 | 85.01 | 48.88 | 14.45 |
| person, size+position removed | 99.34 | 96.33 | 66.77 | **17.72** |
| person removed (hole kept) | 97.09 | 58.27 | 55.31 | 5.60 |
| person removed (plate, no hole) | 99.97 | 99.95 † | 41.11 | 3.00 |

**How to read these two tables.**
- *Within a session the depth CNN reads the room.* `bg_hole` ≈ `full` at R1 (55.4 vs 62.3)
  and *exceeds* it at R3 (35.8 vs 34.8); `bg_plate` at R3 is 38.6 while the person alone is
  8.7, i.e. on the floor. R3's accuracy is a recording signature, not a person.
- *Across a session the background is actively harmful.* Deleting it nearly triples RGB
  (5.6 → 14.5) and lifts depth (6.7 → 7.9→11.9 once re-centred). The model latches onto a
  room that has moved: the census shows background depth +620 mm for **every one** of the
  28 shared subjects, people ~30 cm closer and 34 px lower in frame.
- *Position and size do different jobs at different rungs.* Re-centring is worth nothing
  within a session (R1 23.3 → 23.8) and everything across one (R4 7.9 → 11.9), because
  within a session the person stands in the same place. Rescaling is the opposite.
- *The outline beats metric depth across sessions.* `sil_scaled` 14.59 vs `full` 6.70,
  **+7.89 pp, subject CI [+0.16, +15.51]** — the only R4 condition-vs-full contrast whose
  interval excludes zero.

### 8.4 Z-precision axis (depth, `scale_removed`, fixed 0–6000 mm range)

| precision | levels | R1 g150 | R4 | R4 subject CI | clears majority |
|---|---|---|---|---|---|
| 16 bits | 65536 | 47.62 | 12.45 | [6.03, 19.85] | yes |
| 8 bits | 256 | 46.40 | 12.45 | [6.26, 19.93] | yes |
| 4 bits | 16 | 43.94 | 13.02 | [6.79, 20.15] | yes |
| 3 bits | 8 | 42.53 | 11.22 | [4.92, 18.80] | yes |
| 2 bits | 4 | 33.61 | 12.17 | [6.78, 18.38] | yes |
| 1 bit | 2 | 27.91 | 9.51 | [3.93, 16.28] | **no** |
| binary silhouette (shipped mask) | 2 | 52.73 | 14.59 | [8.82, 20.95] | yes |

R1 is flat to 3 bits then knees; R4 is flat within noise to **2 bits**. The 1-bit row is a
*thresholded depth map*, not a silhouette — a global 3 m threshold cuts through the body,
which is why it under-performs the shipped mask. Do not call it "the silhouette".

### 8.5 Subject-level uncertainty — which claims survive n = 28

`hiride_stats.py` resamples SUBJECTS, not frames. At R4 the cells whose 95 % CI lower bound
clears the majority-class rate (4.47 %) are: depth `sil_scaled` 14.59 [8.82, 20.95],
`scale_removed` 12.45 [6.03, 19.85], `person_centred` 11.92 [5.21, 20.00], `silhouette`
10.06 [5.10, 16.49], the 2–8 bit rows above, and rgb `scale_removed` 17.72 [5.99, 30.86].
**Everything unnormalised fails**: depth `full` [1.40, 13.66], rgb `full` [0.21, 13.31],
rgb `person` [3.86, 27.29], depth cnxt `full` [3.07, 15.32]. Report the interval, not the
point estimate, and state that n = 28 is the binding constraint.

### 8.6 Pixel-level diagnostics

`hiride_adjacency.py` (`adjacency_results.json`) — why the guard sweep flattens, and what
R4 actually changes. Median over pairs:

| pair | \|Δdepth\| | silhouette IoU | \|ΔRGB\| |
|---|---|---|---|
| lag 1 (adjacent frames) | 80.6 mm | 0.954 | 2.4 |
| lag 25 | 139.3 mm | 0.687 | 5.4 |
| lag 150 | 179.4 mm | 0.566 | 7.4 |
| different subject, Training | 213.5 mm | 0.544 | 10.0 |
| same subject, Still→Walking (R3) | 322.7 mm | 0.323 | 6.7 |
| **same subject, Training→Walking (R4)** | **1313.6 mm** | 0.309 | **65.4** |
| different subject, Training→Walking | 1319.5 mm | 0.314 | 65.9 |

Two things follow. Adjacent frames are near-duplicates (IoU 0.95, |ΔRGB| 2.4/255), and by
lag ~150 a frame is as far from its own recording as from a *different subject* — which is
exactly where the guard sweep flattens. And **a same-subject R4 pair is as far apart as a
between-subject pair** (1314 vs 1320 mm; 65 vs 66): the scene moved between sessions, so R4
is day + clothes + camera/room. State that as a property of BIWI, not as a design choice.

`hiride_census.py` quantifies the same shift per cue: `bg_med` +620 mm (IQR 549–709, all 28
subjects), `p_med` −302 mm, `n_person_px` +3009, `cent_y` +34 px. Also worth a methods
sentence: only **49.3 %** of `Testing/Walking` frames are eligible (the tracker loses the
person in half of them) against 97.2 % of `Testing/Still` and 77.5 % of `Training`.

## 9. Cluster gotchas already paid for `[CLUSTER]`

Each of these cost a failed job. Do not rediscover them.

- **BIWI ships at least one zero-byte `_rgb.jpg`, in `Testing/`.** It passes any
  "does the file exist" check and then kills prep with
  `InvalidArgumentError: Input is empty. [Op:DecodeJpeg]` thousands of frames later.
  `build_manifest` now stats all three files per frame and drops zero-byte members at
  manifest level, so cues, splits and trainer all see one corpus. Local `Training/` has
  none (23,904 frames unchanged), so the loss is confined to `Testing/`.
- **Changing iteration order relocates that bug rather than fixing it.** The original loop
  walked the manifest front-to-back and manifest order sorts `Testing/Still` first, so it
  died at frame ~2–4 k. The streaming rewrite walks `Training` first, so the same file
  surfaced at ~25.9 k and the job merely *looked* healthy for longer.
- **`MaxRSS` from `sacct`/`sstat` is not the process's memory.** It is the cgroup figure and
  includes page cache — `unrar` writing ~39 GB into `$SLURM_TMPDIR` plus every read and
  write since. Prep reports its own RSS (`/proc/self/statm`) in the progress line: that
  number sat **flat at 0.9 GB** while `sstat` showed 57.5 GB. Page cache is reclaimable;
  do not diagnose an OOM from it.
- **`NonZeroExitCode` in `squeue`'s reason column means the process raised**, not that it
  was killed. An OOM kill reports `OUT_OF_MEMORY` or a signal. Always read the log tail
  before theorising — inferring OOM from a memory figure cost a whole debugging cycle here.
- **Do not use `np.lib.format.open_memmap` for multi-GB shards on Lustre.** Pages stay
  resident, `flush()` msyncs without evicting, and a mid-loop death leaves silently partial
  files that load fine and train to chance. `_StreamWriter` writes an `.npy` header then
  appends buffered chunks sequentially, raises on truncation, and requires ordered appends.
- **Resize in numpy, not TensorFlow.** Three eager `tf.image.resize` calls per frame is
  ~120 k calls over the corpus and TF's CPU allocator does not return memory. TF is now used
  only for JPEG decode, which numpy cannot do.
- **`$SLURM_TMPDIR` does not exist on login nodes**, so anything needing the extracted tree
  must run inside a job. `run_hiride_prep.slurm` runs the invariant test itself.
- **`find ~/projects` and `find ~/nearline` silently return nothing** — both are symlinks and
  `find` will not traverse them without `-L`.
- The `cuInit: CUDA_ERROR_NO_DEVICE` line at the top of every prep log is harmless: TF probing
  for a GPU on a CPU node, and prep disables GPU visibility anyway.

**Two questions the author has already raised — answer them from here, don't re-derive:**

- *"Wasn't the original methodology k-fold?"* No, not for this paper. `depth_alexnet.py:10`
  imports `StratifiedKFold` **and never calls it**; the only other `fold` matches in the file
  are the words "folder name" in comments. The split is a single `shuffle → skip(400) /
  take(400)`. The k-fold recollection is `~/depth.py`, which does `from
  sklearn.model_selection import KFold` — that is the **pre-segment** paper's script, not
  paper 2's. Easy to conflate; both are the author's and both concern depth.
  **And k-fold would not have fixed it**: folding pooled frames from continuous video still
  puts each held-out frame's temporal neighbours in the training folds by construction. It
  averages over K leaky estimates instead of reporting one. The leak is a property of which
  frames may be adjacent across the boundary, not of how many times you redraw it.
- *"Why call adjacent frames near-duplicates?"* Separate what is measured from what is
  inferred. **Measured:** the minimum gap from an R0 test frame to the nearest training frame
  of the same recording is **1 frame** (median 1, all 50 recordings); and the guard sweep, at
  matched `n_train` with byte-identical test frames, falls 31.81 → 17.73 as the guard widens
  0 → 150, i.e. **14.1 points caused by temporal proximity with everything else fixed**.
  **Inferred, not yet measured:** that the frames are *visually* near-duplicates. The
  inference is well supported (if adjacent frames were dissimilar the guard could not cost 14
  points) but no pixel-level number exists yet. **Measurement scripted, not yet run:**
  `hiride_adjacency.py` gives median |Δdepth| (mm, valid pixels, clipped at 6000), silhouette
  IoU and |ΔRGB| between frames k ∈ {1,2,5,10,25,50,150,500} apart within a recording, against
  four reference distances: between-subject (Training), same-subject Still→Walking (R3's
  train→test gap), same-subject Training→Walking (R4's gap), between-subject Training→Walking.
  Cheap CPU job (§8 recipe); it belongs beside the guard sweep because it *explains* it
  rather than restating it. Expected shape: lag-1 ≪ R3 gap < R4 gap ≈ between-subject.

- **Two distinct Slurm failure codes, two distinct causes.** `0:125` = cgroup OOM kill.
  `1:0` = a Python exception (including numpy's `MemoryError`, which is *not* an OOM kill).
  Do not treat them as the same thing; read the log either way.
- **The class map must be built from the training subjects but applied only to split rows.**
  `cls_index` covers the 28 subjects R3/R4 train on while the manifest holds all 50, so
  mapping the whole manifest raised `KeyError: '004'` and killed every R3 and R4 cell.
  Rows outside the map now get `-1` and an assertion checks no split touches them.
- **Never return a scaled copy of a loaded split.** `out * 2.0 - 1.0` allocates a second
  full-size array; an RGB R0 split is 10.5 GB, so the copy doubled peak and killed 10 cells.
  Scale in place.
- **Slurm parses `#SBATCH` at submit time but reads the Python fresh at run time.** A pulled
  code fix reaches queued array tasks; a changed `--mem` does not.
- **Cells run 2–6 minutes**, so the full 46 is ≈ 2.7 GPU-h. The `sm_90` PTX JIT warning is
  harmless — CUDA caches to `~/.nv/ComputeCache` on shared `$HOME`.

**Prep job history:** `18530985` cues-only, OK. `18532680` killed mid-loop, partial shards,
undetected. `18533099` failed on the zero-byte JPEG (misdiagnosed as OOM at the time).
`18533484` cancelled — same JPEG, relocated by the new iteration order. `18533754` is the
first clean run, `shards_ok: true`.

**Wave 2 job history:** `18535526` — 46 cells, 13 completed (R0/R1 depth + R1 perm), 10
OUT_OF_MEMORY (R0 RGB, the copy bug), 20 FAILED (`KeyError` on R3/R4, plus R1 RGB memory).
`18539849` cancelled — submitted before the `KeyError` fix. `18539954` — 33 cells resubmitted:
15 COMPLETED (R3 depth+rgb, R4 depth), 18 FAILED — the GPU-OOM and permuted-label bugs
listed below. Waves 3–7 (`19907128`, `19939466`, `19939787`, wave 6, `20003651`) all
finished 100 % `COMPLETED` once those were fixed; §0 has the table.

---

**Learned during waves 2–7 — every one of these would have corrupted a reported number:**

- **`model.fit(numpy_array)` puts the WHOLE array on the GPU.** Keras 2.15 wraps a
  tensor-like input in a `tf.constant`, which lands on the device; the 10 GB MIG slice has
  an 8.47 GB pool. R0-RGB (10.5 GB) died in `fit`, R1/R4-RGB died later in `predict` when
  the test set had to sit beside the train set. Symptom: `InternalError: Failed copying
  input tensor … Dst tensor is not initialized`, exit `1:0` — a Python exception, NOT a
  Slurm OOM, and `MaxRSS` looks healthy. Depth (1 channel) never hit the ceiling, which is
  why every depth arm passed and hid it. Fixed with a `keras.utils.Sequence` (`ArrayBatches`).
- **A permuted-label null must permute INSIDE the split.** Permuting the whole manifest
  dragged the `-1` of the 22 Training-only subjects into R4's rows: sparse CE on label −1
  gives `loss: nan` from epoch 1 and `np.bincount` raises at the end. Remember the symptom:
  a permuted run whose *training* loss is `nan` is a labelling bug, not a null result.
- **tf.keras 2.15 `EarlyStopping(restore_best_weights=True)` restores ONLY if patience
  fires.** A cell that reaches `--epochs` is scored on last-epoch weights while
  `best_epoch` reports the argmax. Restore unconditionally after `fit()`; results now carry
  `hit_epoch_cap`. (Keras 3 moved this into `on_train_end`; 2.15 did not.)
- **Keras 2.15's ConvNeXt leaves its `include_top=False` tail LayerNorm unnamed**, so it is
  auto-named from a process-global counter — `layer_normalization` in the first model built,
  `layer_normalization_1` in the second. A by-name weight copy silently skips it. Pair the
  two models' layer lists POSITIONALLY and assert `copied + averaged == n_weighted`.
- **`ConvNeXtTiny` applies ImageNet mean/std to 3-channel input expecting 0–255 pixels.**
  This trainer feeds `[-1, 1]`, which that `PreStem` would squash to a near-constant −2.1.
  Pass `include_preprocessing=False` and normalise explicitly.
- **Quantisation must not collide with the invalid-depth sentinel.** A first `--bits`
  implementation rounded to `floor(x·(L−1)+0.5)/(L−1)`, sending everything nearer than half
  the range to exactly 0 = "invalid": at 1 bit the person was erased into the fill and the
  axis read the null for reasons unrelated to depth precision. Use bin centres in (0, 1).
- **A background plate needs an explicit "was this pixel ever seen?" mask, per modality.**
  0 is legitimate in both (invalid depth, black pixel), and an unfilled hole is exactly the
  person-shaped boundary `bg_plate` exists to remove. Depth and RGB masks differ: ~25 % of
  pixels have no valid depth while their RGB is fine. Fill holes from a GLOBAL plate, not a
  flat scalar — a flat fill leaves a blob where that subject stood longest, and at R3 a
  subject's two recordings share it.
- **Any key that groups result cells must include `bits`.** Omitting it made the six
  quantisation variants of one condition collide in `hiride_stats.py`, silently keeping only
  the last file read instead of erroring.
- **`sacct -j <id> -X` on a still-queued array** prints one row for the pending elements, so
  a "1 PENDING 1 RUNNING" summary does not mean the array is two cells.

## 10. Working agreements

- Single commit, **amended** as work proceeds (the user asked for this). Once it has been
  pulled on a second machine, an amend needs a force-push and `git fetch && git reset --hard
  origin/master` on the consumer side. Offer stacked commits instead if that becomes awkward.
- The agent's `git push` is blocked by a permission classifier — the user pushes.
- No compute on login nodes beyond `find`/`ls`/small text ops.
- Everything new lives under `$SCRATCH/hiride2/`; existing data, results and paper-3
  material are never modified or deleted.
- No `sbatch` of a wave without first stating run count and GPU-hours.

---

## 11. Next stage — the manuscript

The experiments are done (§0, §8). What follows is writing, and two things that must be
settled before either paper is submitted.

### 11.1 Blockers — settle these first

1. **RESOLVED 2026-08-18 — the FOV-clipping contradiction. Paper 2 is right; paper 3's
   §4.6 measures the room, not the body.** `hiride_fov_check.py --root <staged tree>
   --paper3-exact` replicates `anthro_probe.py`'s `_foreground` + `_audit_frame` exactly
   (slab `FG_CLIP_MM=1500`, `FG_PERCENTILE=1`, largest connected component,
   `MIN_FG_PIXELS=200`, edge margin 2 rows), on 4,000 eligible raw 480×640 Training frames:

   | foreground, same frames, same edge rule | top | bottom | both | full-body |
   |---|---|---|---|---|
   | paper 3 (`anthro_probe._foreground`) | 99.95 % | 99.98 % | 99.92 % | **0.00 %** |
   | shipped userMap | 3.25 % | 13.23 % | 1.98 % | **85.50 %** |

   Overlap of paper 3's foreground with the person: **recall 0.976, precision 0.204**, and
   it covers **39 % of the frame** (the person is ~8 %). So the LCC step does recover the
   body — and then merges it with the floor and the wall behind, because a standing person
   is depth-continuous with the floor at a 1500 mm slab. The merged blob necessarily runs
   to the bottom edge and up to the top, which is the entire "100 % clipped" observation.

   **This also explains the rest of §4.6 without any FOV saturation.** A "height" taken as
   the p2–p98 Y extent of that blob is mostly the ROOM's vertical extent, identical for
   everyone — hence "height std across 28 distinct people = 16 mm" and "same-person height
   correlation Training↔Testing: Pearson −0.04, Spearman −0.15". Those are what measuring
   the room looks like. **Paper 3's conclusion "cross-session failure = BIWI's tight
   Training framing (FOV clipping), not depth" is therefore unsupported by the evidence
   offered for it**, and needs either a corrected foreground (the shipped userMap is free
   and exact) or a different explanation.

   **Scope of this finding, stated precisely.** It refutes the *audit* and the diagnosis
   built on it. It does NOT touch paper 3's re-ID accuracy numbers, which come from a
   different code path (`siamese.preprocess_depth_smart`, `CLIP_RANGE=600`, **no LCC**,
   crop around the foreground centroid). But that path deserves its own check by paper 3's
   author: measured here on the same frames, the bare 600 mm slab has **IoU 0.000 and
   precision 0.000** with the person — the anchor sits at 1975 mm (±20 mm across 4,000
   frames from 50 recordings, i.e. a static scene element) while the nearest person surface
   is at 2810 mm, 835 mm behind it. If that holds inside paper 3's own loader, its models
   were trained on a background band, and its within-session numbers may be the same
   recording-fingerprint effect this paper documents as `bg_plate` (97 % at R1). **Verify
   with paper 3's own data loader before acting on it** — the trainer may crop or reload
   differently than the audit does, and the two foregrounds in that repo already disagree
   with each other (1500 mm + LCC vs 600 mm without).

   *(original blocker, kept for context)* ~~Adjudicate the FOV-clipping contradiction with paper 3.~~ §5.3 measures, from the
   shipped masks on eligible frames, top-edge clipping 3.6 %, bottom 13.1 %, both 2.2 %,
   **full-body 85.4 %**. `toolbox/PAPER_HANDOFF.md` (paper 3) states "100 % of Training
   frames clip at top AND bottom; 0 of 13,426 are full-body". Both describe the same files.
   The likely cause is paper 3's slab+LCC foreground picking up edge-touching background
   blobs, but that is a hypothesis, not a finding — check it and fix whichever document is
   wrong. **A reviewer who reads both papers damages both.**
2. **In-house STAYS — the author's call, 2026-08-18.** The question is therefore what it
   can support, not whether to keep it. `hiride_inhouse_check.py` answers that; one answer
   is already visible from the code. In `kinect2png.py:34-64` the output directory comes
   from the SOURCE directory while `idx` restarts at 0 for every `.mkv` inside it, so two
   recordings of one person overwrite each other frame by frame — every `leo-recording`
   file (all labelled `leo`), and `stephen` {1,2,9}, `lady1` {3,4}, `lady2` {7,8} in
   `stephen-stair-dk`. Where that happened an identity's index range is a MIXTURE of
   recordings with no provenance left in the filename, so **in-house can carry R0 and R1
   but no recording- or session-disjoint rung**. That is still worth having: it asks
   whether the R0→R1 collapse reproduces on a different sensor generation (Azure Kinect
   vs BIWI's Kinect). It also has no userMap, so the mechanism suite needs a slab+LCC
   foreground of our own — viability measured by the same script. Report against the
   **majority-class rate (leo = 34.3 %)**, never 1/K = 10 %.

   **MEASURED 2026-08-18** (`inhouse_check.json`). The overwrite is confirmed by
   arithmetic: 26 source `.mkv` files → 10 unbroken index runs, 7,151 frames.
   `leo-recording` 3 files all labelled `leo` (2,454 frames); `mycapture` 14 files → 4
   labels (ranyi 5 files/665 frames, lirunze 4/545, xiaoyu 3/312, bear 2/527);
   `stephen-stair-dk` 9 files → 5 labels (stephen 3/855, lady1 2/523, lady2 2/373, man1
   1/527, man2 1/370). **Only `man1` and `man2` come from a single recording.** `bear`'s
   two files are `aug-11` and `mar-22` — different days, i.e. a real cross-session pair,
   overwritten together. `stephen-record/` (13 further files, indices 1–13) was never in
   `kinect2png.py`'s directory list and remains unextracted. Images are 256×256 uint16,
   depth and RGB fully paired.

   Slab+LCC foreground is **bimodal, not merely weak**: 60/60 frames for `lirunze`,
   `ranyi`, `xiaoyu`; ~0/60 for `bear`, `lady1`, `lady2`, `man1`, `man2`, and 4–7/60 for
   `leo`, `stephen` — 31.8 % overall. Consistent with capture geometry (a stairwell puts a
   step or railing nearer than the person, so the 1st-percentile anchor lands off-body —
   the same mechanism `hiride_fov_check.py` tests on BIWI).

   **Plan.** In-house replicates the **ladder (R0 vs R1) on depth and RGB** — no masks
   needed — as a sensor-generation replication: does the frame-random → contiguous-block
   collapse reproduce on an Azure Kinect? The **mechanism suite stays BIWI-only**. Run
   `hiride_inhouse_probe.py` first: R1 is only meaningful if each index run is one
   coherent recording, which the splice scan settles.

   **PROBE RESULT 2026-08-18** (`inhouse_probe.json`). Runs ARE coherent — 0 splice
   candidates for every label, so the longest `.mkv` overwrote the rest and each index
   run is one recording. **R1 is therefore sound.** But the near-duplicate ratio
   (adjacent |Δdepth| ÷ far-apart |Δdepth|) varies enormously by capture: `leo` 0.26,
   `mycapture` 0.34–0.61, `stephen-stair-dk` 0.74–0.91, against BIWI Training's 0.38. At
   0.9 adjacent frames are nearly as different as random ones, so **little frame-random
   leak is left to demonstrate on the stairwell recordings** — which turns into a
   quantitative prediction worth testing: the R0→R1 gap should track the ratio.

   Masks are settled and the answer is no. The slab anchor sits 1.4–2.7 m in front of the
   scene median for EVERY identity (Azure Kinect near-field speckle; 590–985 connected
   components per frame), and the three identities that passed an area filter have
   cross-frame mask IoU **0.96–0.98** with centroid std < 13 px — a STATIC artefact, not a
   body. So `hiride_inhouse_prep.py` writes no mask shard, and the trainer refuses every
   mask condition on that prep rather than fabricating an all-background mask.

   **Wave 8 (`make_runs.py --wave 8`, 26 lines = 20 cells + 6 nulls, ~1–2 GPU-h):**
   ```bash
   python hiride_inhouse_prep.py --root /project/6005175/chenzz/datasets/inhouse \
       --out $SCRATCH/hiride2/prep_inhouse
   python make_runs.py --wave 8 > runs8.txt
   sbatch --account=def-czarnuch_gpu --array=1-26%8 \
     --export=ALL,RUNS_FILE=$PWD/runs8.txt,PREP=$SCRATCH/hiride2/prep_inhouse,OUT=$SCRATCH/hiride2/runs_inhouse \
     run_hiride.slurm
   ```
   **Quote the R0→R1 DROP, not the level.** Each recording directory holds a disjoint set
   of people, so identity and room are confounded and the absolute numbers are inflated —
   and unlike BIWI we cannot run `bg_plate` to decompose it. The confound is identical on
   both rungs, so the drop is still attributable.

   **WAVE 8 RESULT 2026-08-18** — array `20024361`, 26/26 `COMPLETED`,
   `$SCRATCH/hiride2/runs_inhouse`. **The collapse replicates on a second sensor
   generation.**

   | | R0 frame-random | R1 block g150 | drop | per-subj R0 → R1 | drop |
   |---|---|---|---|---|---|
   | depth | 93.69 ± 1.31 | 80.81 ± 0.25 | −12.9 pp | 89.74 → 67.44 | **−22.3 pp** |
   | rgb | 99.72 ± 0.17 | 81.77 ± 0.84 | −18.0 pp | 99.60 → 68.80 | **−30.8 pp** |
   | depth [permuted] | 35.41 ± 1.13 | 41.29 ± 1.30 | — | 10.00 / 10.00 | — |

   **Three baselines, and the third is the one to quote.** 1/K = 10 % is meaningless here;
   the majority class (`leo`) is 34.3 %; and because each of the three recording
   directories holds a disjoint set of people, an oracle that identifies only the ROOM and
   then names that room's most frequent person scores **55.6 % frame / 30.0 % per-subject**.
   R1 clears even that by +25 pp (frame) and +37 pp (per-subject), so there is real
   within-room identity signal — but the room-only oracle, not chance, is the honest
   reference and must appear in the table.

   **The permutation nulls behave exactly as they should** and are worth a sentence in the
   paper: 35.4 % / 41.3 % frame accuracy with per-subject accuracy of exactly 10.00 %, i.e.
   the model predicts the majority class for every frame. That is what a null looks like
   under severe imbalance, and it is why frame accuracy alone cannot be the headline metric
   on in-house.

   **Against the prediction.** The R0→R1 drop was predicted to track the near-duplicate
   ratio. BIWI Training (ratio 0.38) drops 36.1 pp on depth; in-house (0.26 for `leo`, but
   0.34–0.61 and 0.74–0.91 for the other two rooms, so a higher mixture) drops 12.9 pp on
   frames and 22.3 pp per-subject. Direction is right — less near-duplication, smaller leak
   — but this is two datasets and a mixture of ratios, so it is **suggestive, not
   established**. Stating it as a per-recording correlation would need the drop measured
   per identity, which is possible from `cm_*.npz` and has not been done.

   *(superseded)* ~~Decide the in-house dataset's role, or drop it explicitly.~~ It is recovered and
   usable (§7): 10 identities, 7,151 frames, labels reconstructible from the PNG filenames
   on `/project`. But it has **no userMap**, so every mask-based condition — which is now
   the entire mechanism story — needs a slab + largest-connected-component foreground
   first, and `leo` is 34.3 % of frames so the honest baseline is the majority rate, not
   10 %. Cost: a segmentation pass plus ~40 GPU-cells. Value: a sensor-generation
   replication of the *shape* of the BIWI result. **Recommendation: state it as a
   documented exclusion** unless a reviewer asks — the BIWI spine stands on its own and the
   in-house room/identity confound (§2.12) limits what it could show.

### 11.1b Why is the depth-RGB margin so wide? (author's question, 2026-08-18)

RGB beats depth by ~30 pp at R1 and ~45 pp at R3. The author's position — correct — is that
theory does not predict a gap that wide, so the pipeline is probably handicapping depth. The
suspect is our own normalisation, and it is quantified: the global 0-6000 mm scale gives the
body, whose depth extent (p99-p1) has a median of **419 mm**, about **7 % of the input
range**. Shape arrives as a near-flat plate while RGB's clothing texture uses the full range.
Paper 3 independently swept this and found it dominant (`clip 600 -> 32.8 %`,
`clip 300 -> 47.6 %`, "**No RGB analog**").

`--depth-slab-mm` now rescales a fixed window centred on the person's median depth onto the
full range (default 6000 = exact identity transform, so every completed run is unaffected).
A fixed width is deliberate: normalising by each person's OWN extent would delete body
thickness, which is itself a biometric. Measured on a synthetic body: **~15x more contrast**
at slab 400.

**This is also the paper's honest "benefit" claim.** Depth admits cheap, physically grounded
preprocessing that RGB cannot: background removal by distance threshold (no segmenter),
body-relative range normalisation (no colour analogue), illumination invariance. The claim
is not that depth beats RGB — it is that both are *usable*, and that depth gets there with
preprocessing RGB cannot perform.

**`hiride_signal.py` gates the GPU spend** by testing the chain on CPU: contrast statistics,
separability across the split gap, and a linear probe (PCA + nearest-class-mean). Two design
errors were caught by adversarial review before it ran, both worth remembering:
- **A separability ratio must have BOTH pair types crossing the gap.** The first version took
  the numerator across train->test and the denominator inside train, so a common-mode shift
  (the camera moved between BIWI sessions) inflated it alone. §8.6's own numbers show the
  damage: 1313.6 / 213.5 = 6.2 ("impossible") versus the matched 1313.6 / 1319.5 = **1.00** —
  and depth `sil_scaled` still reaches 14.59 % there. The rule would have declared the
  paper's central result impossible.
- **Un-whitened nearest-class-mean is blind to low-variance directions**, i.e. to exactly the
  compressed interior the hypothesis is about, so a flat result could not distinguish "no
  signal" from "probe cannot see it". The probe now reports raw, whitened, and
  test-centred variants; **trust the whitened one for a null**, and read
  `te_centred >> whitened` as "the cross-session failure is a fixable offset, not lost
  information".

### 11.1c Overnight batch, submitted 2026-08-19 — collect these first

Four independent jobs. **`hiride_signal.py`'s whitened probe gates the GPU arm**, so read
the CPU results before acting on wave 9's numbers.

| job | id | question | ~ |
|---|---|---|---|
| `hiride-signal2` | `20036772` | interior-only vs outline-only; `--frames` 1/5/10/25; normals; accuracy per range bin | 40 min CPU |
| `hiride-noise` | `20036773` | temporal sigma on static background, per range bin | 15 min CPU |
| **wave 9** | `20036778` | `interior_only`, `--frames 10` (depth/rgb/sil), normals+fusion, at R1 and R4 | 60 cells, ~4 GPU-h |
| `hiride-quant` | `20036786` | measured quantisation step vs range, from raw PGM | 20 min CPU |

**Collect with:**
```bash
cd ~/toolbox && for j in 20036772 20036773 20036786; do echo "=== $j"; grep -v "^2026-\|oneDNN\|cuInit\|TF-TRT\|To enable\|cpu_feature\|module" logs/*_$j.out; done
sacct -j 20036778 -X -P --format=State -n | sort | uniq -c
python hiride_collate.py --runs $SCRATCH/hiride2/runs --floor $SCRATCH/hiride2/results | grep -E "arch |interior|_f10|nrm"
```

**What each result decides.** The chain being tested is that the in-body depth signal sits at
the SENSOR floor at BIWI's 3 m standoff, not that our pipeline lost it — the dynamic-range
sweep already refuted the pipeline hypothesis (R4 flat at 13.9 → 14.3 → 11.4 % from slab
6000 → 300 despite 15x more input contrast, because BatchNorm absorbs a linear rescale, and
paper 3's clip effect was foreground SELECTION rather than contrast).

- *interior_only above chance* ⇒ the interior has signal and the earlier "~1 pp" was a
  MARGINAL result given the outline (redundancy), not absence. If it is at chance, depth ID
  here really is silhouette ID and the paper says so.
- *accuracy rising with `--frames`* ⇒ the bottleneck is noise, and sigma/sqrt(N) is the fix.
  Predicted from: quantisation ~25 mm at the person's 2955 mm median, measured sigma 40-70 mm
  (implied by the 80.6 mm frame-to-frame delta), against 20-80 mm of between-person curvature.
- *accuracy rising as people get CLOSER* (range bins) ⇒ the strongest version of the same
  claim, since quantisation grows as z^2: ~4.5 mm at 1.25 m to ~40.7 mm at 3.75 m across
  BIWI's own 1240-3885 mm span. This would give a deployment statement nobody else has:
  in-body depth shape becomes usable below ~X metres.
- *normals only working ON TOP of fusion* ⇒ expected, and the `depth normals` (no fusion) row
  exists to show it: a 1-px lateral step at 3 m spans ~5 mm against 40-70 mm of sigma.

**Two safeguards built into wave 9, do not remove them.** `temporal_windows` restricts every
fusion window to rows inside its OWN split — at R1 a test frame's temporal neighbours are
training frames, so a recording-wide window would silently restore the adjacency leak this
paper exists to measure, on the rung used as the within-session reference. And the fusion is
a MEDIAN, not a mean, because depth dropouts are stored as 0 and a mean would drag every
fused pixel toward that invalid sentinel.

**Territory, settled 2026-08-19.** Paper 1 is PUBLISHED and skeleton-only (a 20-D
bone-segment-length feature vector, 14 participants), so `_skel.txt` is off-limits to paper 2
entirely — including as a pose covariate; `Testing/Still` provides pose control instead.
Paper 3 is still a DRAFT and a natural extension of paper 2, so its material (multi-frame
fusion, the dynamic-range finding, anthropometry) is available to use here, with citation.
`_groundCoeff.txt` is unclaimed by either and still unused — paper 3 approximates gravity as
camera-Y (`anthro_probe.py:171`); height-above-ground from the shipped ground plane remains
an open lever.

### 11.2 Figures — DONE, see §13.1

`hiride_figures.py` exists and emits six figures. The list below is the original plan, kept because the reasoning about what each figure must carry still holds; §13.1 records what was actually built and the five defects that only became visible once they were rendered.

~~No plotting exists.~~ Four figures carry the argument, and all four are computable from
artifacts already on disk (`report.md`, `stats_final.json`, the prep shards):

- **Fig. 1 — the ladder.** Accuracy vs rung, depth and RGB, with the trivial-cue floor and
  the permutation null as shaded references. This is the 89.4 → 5.4 spine.
- **Fig. 2 — what each condition looks like.** One example frame rendered under `full`,
  `person`, `bg_hole`, `bg_plate`, `silhouette`, `scale_removed`, `sil_scaled`. Without
  this a reader cannot judge the mechanism suite at all. Read straight from the shards with
  `hiride_train.apply_mask_condition`; pick a subject whose mask is clean.
- **Fig. 3 — mechanism heatmap.** Conditions × rungs, one panel per modality, cells shaded
  by accuracy with the R4 column annotated by subject-cluster CI.
- **Fig. 4 — the Z-precision axis.** Accuracy vs bits at R1 and R4 with CI bands, the
  shipped-mask silhouette as a horizontal reference line, and the majority rate marked.

Suggested: `hiride_figures.py`, matplotlib only (venv311 has no seaborn), writing PDF to
`$SCRATCH/hiride2/results/figs/`. **Check matplotlib is present in venv311 first** — the
venv was built for TF and may not have it; if absent, generate figures on the laptop from
the copied JSON rather than installing on the cluster.

### 11.3 Writing — what changes in `paper/paper-depth/main.tex`

The 2023 manuscript is built around the retracted 0.99. The framing decision in §3 stands
and should be re-read before drafting: **open with the trivial-cue floor, not with a
confession.** Three-beat opening, R0 kept inside the ladder table labelled "random frame
hold-out (standard image protocol)", and a methods sentence disclosing the protocol change
— disclose, do not narrate.

Sections needing new text: Methods (the ladder, the eligibility filter, the one
normalisation policy, the fixed controls), Results (§8's four tables), Discussion (the
deployment claim in §0, bounded by n = 28), Limitations (SWAP null by construction; R3
data-starved at ~65 frames/subject; mensa excluded as annotation tracks not verified
identities; in-house room/identity confound; no human-rater study).

**Claims that must not be made** are listed in §3 and have not changed. Two additions from
this campaign: do not call the 1-bit quantisation row "the silhouette" (§8.4), and do not
quote `bg_plate` at R0/R1 as a scene result (§0).

### 11.4 Optional, only if a reviewer demands it

- Efficiency benchmark as a *measured negative result* — §2.8 shows the 2023 efficiency
  claims are arithmetically false; a latency table would replace them with something true.
- Seed top-ups on the headline R4 cells. n = 28 subjects, not seeds, is the binding
  constraint, so this buys little.
- The human-rater study (needs ethics, not compute; the thesis survives without it).

---

## 12. Session record 2026-08-18/19 — the geometry turn

Read this with §0 and §8. It supersedes the reading of §8 that treated depth as
weak: **two interventions found here beat every earlier number**, and six others
were refuted by measurement. The whole section is written so the next agent can
act without re-deriving anything.

### 12.1 The two results that changed the conclusion

**(a) METRIC 3D FEATURES BEAT EVERY CNN WE HAVE TRAINED.** `hiride_metric.py`
unprojects each frame with the Kinect intrinsics (fx=fy=575.816, cx=320, cy=240)
and measures the body in MILLIMETRES: stature, a width profile at six fixed
fractions of stature, depth extent, surface area, volume proxy.
`hiride_metric_floor.py` runs the ladder on them (`metric_floor.json`):

| rung | metric (12 scalars, RF) | image floor | best CNN depth | best CNN rgb |
|---|---|---|---|---|
| R0 frame-random | 92.11 % | 89.38 % | 98.36 | 99.99 |
| R1 block g150 | **67.97 %** | 17.73 % | 69.67 (flatten/stripe) | 96.15 |
| R3 cross-recording | **15.56 %** | 8.45 % | 36.74 | 79.51 |
| **R4 cross-session** | **19.04 %** (per-subj 20.06) | **5.35 %** | 18.01 | 18.53 |

Null 3.58 %, chance 3.57 %, majority 4.47 %. Top cues: `stature_mm`,
`height_p50`, `w_75`, `w_45`, `surface_area_m2`.

The point is not the model, it is the UNITS. The image floor uses pixel counts
and pixel bounding boxes and collapses across a session because pixels are not
camera-invariant; the census measured that collapse (background +620 mm for all
28 shared subjects, people ~30 cm closer, 34 px lower). Millimetres in a
gravity-aligned frame cancel camera pose by construction. `metric+nuisance`
confirms the mechanism from the other side: adding `stand_dist_mm` back DROPS R1
67.97 -> 57.59 and R3 15.56 -> 10.76.

**(b) THE CNN HEAD WAS THE BOTTLENECK FOR DEPTH, AND ONLY FOR DEPTH.**
Wave 10 (`make_runs.py --wave 10`, `--head {gap,flatten,stripe}`, default `gap`
unchanged):

| R1 depth | gap | flatten/stripe | gain |
|---|---|---|---|
| interior_only | 40.92 | **69.59** | +28.7 |
| scale_removed | 47.62 | 66.90 | +19.3 |
| sil_scaled | 52.73 | **69.67** | +16.9 |
| **rgb** scale_removed | 96.33 | 96.15 | **-0.2** |

At R4 the same change takes depth from 12.5-14.6 to 16.5-18.0. The asymmetry is
the evidence: after `scale_removed`, pixel (i,j) is the same body location for
everyone, so spatial ARRANGEMENT is the identity signal -- and global average
pooling answers "is this feature present?" but never "where?". Fine for clothing
texture, fatal for body geometry. The 2023 `Flatten->Dense` head we removed for
parameter-count reasons may have been accidentally right for depth.

**Consequence for the paper's thesis.** At R4, depth 18.01 vs rgb 18.53 --
indistinguishable -- and metric features 19.04 beat both. "RGB is usable, depth
is similarly usable" now holds AT THE CROSS-SESSION RUNG with measurements
behind it. Within a session RGB still wins by ~26 pp, from clothing colour, the
cue that then fails across sessions.

### 12.2 Refuted by measurement — do not re-try these without new reasoning

| lever | result | why it failed |
|---|---|---|
| body-relative depth range (`--depth-slab-mm`, 15x more contrast) | flat: R4 13.9 -> 14.3 -> 11.4 across slab 6000->300 | BatchNorm absorbs a linear input rescale. Paper 3's clip effect was foreground SELECTION, a different operation |
| multi-frame fusion (`--frames 5/10/25`) | monotonically harmful, both modalities | measured sensor sigma is only 6-12 mm (`noise_floor.json`), so there is little noise to remove and the median blurs pose |
| surface normals (`--depth-encoding normals`) | neutral at R1, harmful at R4 (6.4 vs 13.7) | derivatives amplify noise; a 1-px lateral step at 3 m spans ~5 mm |
| closer standing range | R4 interior_only 4.2 % at 0-2000 mm vs 20.9 % at 2500-3000 | FOV clips partial bodies below ~2 m; geometry, not quantisation, dominates |
| rim erosion alone (`interior_only`, gap head) | probe up, CNN down | the CNN was using the boundary GAP left it |
| ImageNet ConvNeXt | +2-5 pp | real but inside the ~6 pp MDE |

**My disparity-quantisation prediction was wrong and was corrected by direct
measurement**: predicted sigma 40-70 mm at 3 m, measured 6-12 mm. BIWI depth is
evidently post-processed, not raw disparity. Measure before building on physics.

### 12.3 Dataset facts learned (cost real time — do not rediscover)

- **`_groundCoeff.txt` and `_skel.txt` are effectively EMPTY** in this
  distribution: parsed on 130/28,037 and 168/28,037 frames respectively, raw
  content `''`, despite 39,281 of each file existing. The metric result above
  therefore used the CAMERA-Y FALLBACK, not the shipped ground plane, and still
  produced a plausible stature (median 1744 mm, p5 1520, p95 1897). Skeleton
  features contributed nothing. Anyone planning to use either file should verify
  emptiness first.
- Paper 1 is PUBLISHED and skeleton-only (20-D bone-segment lengths, 14
  participants). Paper 3 is a DRAFT and a natural extension of paper 2, so its
  material is available to paper 2 with citation (author's call, 2026-08-19).

### 12.4 Bugs fixed this session (each would have corrupted a number)

- `hiride_collate.py` / `hiride_stats.py` grouped cells WITHOUT `frames`,
  `encoding` or `head`, silently merging different experiments into one mean
  (wave 9's `interior_only` first read as n=10 mixing f1 and f10).
- The separability ratio in `hiride_signal.py` crossed the session gap in the
  numerator only, so a common-mode shift inflated it; §8.6's own numbers show
  the rule would have declared the paper's central result impossible. Both pair
  types now cross the gap, and d-prime is reported.
- Its probe was un-whitened nearest-class-mean, blind to low-variance
  directions -- exactly the signal being hunted. Now reports raw / whitened /
  test-centred; **trust `whitened` for a null**.
- `contrast()` selected the whole frame for rgb (background is (-1,-1,-1), so
  `abs().sum() > 0` is always true).
- `np.linalg.svd` on (n x 65,536) made `--pool 1` look hung; replaced with
  Gram-side PCA, verified identical to the dense path.

### 12.5 The paper-2 vs paper-3 FOV contradiction is RESOLVED

Paper 2 is right. Replicating `anthro_probe.py`'s `_foreground` + `_audit_frame`
EXACTLY (slab 1500 mm, LCC, 2-row margin) on 4,000 raw Training frames gives top
99.95 % / bottom 99.98 % / full-body 0.00 %, against the shipped userMap's
3.25 / 13.23 / **85.50 %** on the same frames with the same rule. Overlap with
the person: recall 0.976 but **precision 0.204**, covering 39 % of the frame --
the LCC merges the body with the floor and the wall behind, so the blob
necessarily touches both edges. That also explains paper 3's "height std 16 mm
across 28 people" and "Training<->Testing height correlation -0.04": those are
what measuring the ROOM looks like. **Paper 3's conclusion "cross-session
failure = FOV clipping, not depth" is unsupported by the evidence offered for
it.** Separately, its TRAINING path (600 mm slab, no LCC) has IoU 0.000 with the
person on these frames -- worth checking inside paper 3's own loader.

### 12.6 In-house: scoped and delivered (wave 8, 26/26)

Kept, per the author. `kinect2png.py` restarted `idx` per `.mkv` inside one
output directory, so 26 recordings were overwritten into 10 unbroken index runs
(7,151 frames); only `man1` and `man2` come from a single recording, and `bear`'s
aug-11/mar-22 pair -- a real cross-session contrast -- was destroyed at
extraction. Splice scan found runs coherent, so R0/R1 are sound; no
recording-disjoint rung is possible. No userMap, and slab+LCC finds no person
for ANY identity (the three that passed an area filter have cross-frame mask IoU
0.96-0.98, i.e. a static artefact), so the mechanism suite stays BIWI-only.
Result: depth 93.69 -> 80.81 (per-subj 89.74 -> 67.44), rgb 99.72 -> 81.77
(99.60 -> 68.80). **Quote against the ROOM-ONLY oracle, 55.6 % frame / 30.0 %
per-subject**, not chance -- each directory holds a disjoint set of people.

### 12.7 New code (all additive; every new switch defaults to prior behaviour)

`hiride_metric.py`, `hiride_metric_floor.py`, `hiride_signal.py`,
`hiride_noise.py`, `hiride_fov_check.py`, `hiride_inhouse_{check,probe,prep}.py`,
`hiride_census.py`, `hiride_plates.py`, `run_hiride_night.slurm` (+
`collect_night.sh`). Trainer gained `--head`, `--frames`, `--depth-encoding`,
`--erode`, `--depth-slab-mm`, `--bits`, `--eligibility`, `--track-test`,
`--init`, and the `interior_only` condition. **Waves 2-9 emit byte-identical
runs files**, verified, so concurrent work is unaffected.

### 12.8 Open items, in priority order

1. **Re-run `hiride_metric_floor.py` with subject-cluster CIs** — 19.04 % at R4
   has no interval yet, and n = 28 subjects is the binding constraint.
2. **`n=8` cells in the wave-10 collate** — some keys collected more runs than
   the 5 seeds submitted. Resolve before quoting wave-10 numbers.
3. **`hiride-signal-fair` hit its 2 h wall** partway through R4; R1 completed.
   Re-run with a longer wall for the unbalanced probe-vs-CNN comparison.
4. **Combine the two wins**: metric features are not yet fed to a network, and
   the `flatten`/`stripe` head has not been tried on top of them.
5. ~~**Figures** (§11.2)~~ — done, §13.1.

---

## 13. Session record 2026-08-19/20 — figures, and a filename bug that ate runs

Two things happened: the figure pipeline was built, and building it surfaced a
data-loss bug that had been running since the `--erode` flag was added. Read
13.2 before 13.1 if you are short of time — it is the one that changes numbers.

### 13.1 `hiride_figures.py` — six figures, and what rendering them found

Read-only over `stats_final.json` and `range_profile.json`. Nothing is
recomputed, so a number in a figure and the same number in a table cannot
disagree; that is the whole design constraint. matplotlib **is** present in
venv311 (3.11.1, from the Compute Canada wheelhouse), so §11.2's fallback plan
is moot.

```bash
python hiride_figures.py --stats $SCRATCH/hiride2/results/stats_final.json \
    --range $SCRATCH/hiride2/results/range_profile.json \
    --prep $SCRATCH/hiride2/prep --out $SCRATCH/hiride2/results/figs
```

| fig | what |
|---|---|
| 1 | `rgb − depth` per (arch, condition) cell at each rung — the collapse, as spread |
| 2 | the ladder, both modalities, subject-cluster CI bands |
| 3 | mechanism heatmap, conditions × rungs, one panel per modality |
| 4 | Z-precision axis at R1 and R4 |
| 5 | range profile: linear-probe accuracy and frame-edge clipping on shared axes |
| 6 | one frame under every condition, via the trainer's own `apply_mask_condition` |

**Figure 1 is the centrepiece.** One point per (architecture, condition) cell,
paired by seed on identical test frames, so the visible spread within a rung IS
the robustness argument: **+19.5 / +39.9 / +32.4 pp, then +1.2 at R4**, across
both architectures, every head, augmented and not. (Numbers as of the 08-19
collate; wave 16b will move them slightly.)

**Five defects were found by LOOKING at the rendered output, not by reading the
code.** All five had passed a clean compile and a synthetic smoke test:

1. **Fig 6 was inverted.** It passed `fill=1.0`; `hiride_train.py` passes `0.0`.
   The `sil_scaled` panel came out completely blank — silhouette interior and
   background both land on 1.0 — and every other panel had an inverted
   background. Calling the trainer's real function was supposed to stop the
   panel drifting from what the network sees; the wrong argument gave that up.
   The constant is now `TRAINER_FILL`, with the call site named in a comment.
2. **Fig 2 substituted architectures.** A `fallback_arch` meant R0 and R3 came
   from the gap-head baseline while R1 and R4 came from `stripe/aug8/tf10`,
   under a title naming only the latter — inflating the R1→R3 drop by the head
   effect (~13 pp at R1). Substitution removed; a rung an arm was not run at is
   left empty and reported on stdout.
3. **Fig 2 then interpolated across the gap it had just admitted to**, drawing
   one straight segment R1→R4 through R3's x-position at a value nothing
   measured. Only adjacent rungs are connected now.
4. **Fig 4 stacked two points at 16 bits.** The filter listed `head`,
   `augment`, `frames`, `encoding` — but not `test_fuse`, so
   `alexnet/tf10 scale_removed` (48.20 %) was drawn on the plain gap cell
   (55.40 %). It now matches on the **composed `arch` string**, which cannot
   omit an axis. The duplicate-detection that found this stays in.
5. **Fig 1 weighted saturated cells equally.** `bg_plate` at R0 is 99.97 % vs
   99.91 % — 0.06 pp between two ceilinged cells, carrying the same weight as a
   61 pp one. It pulled the R0 mean to 13.3 and made the collapse look like it
   began a rung early. Cells where both modalities clear 95 % are now drawn open
   and excluded from the mean (R0 mean 13.3 → 19.5).

The lesson worth carrying: **render the figure and look at it.** Every one of
these survived the checks that do not involve eyes.

### 13.2 `--erode` was missing from the run filename, and it destroyed runs

`results_<tag>.json` is the only thing keeping two training cells apart on disk.
`tag` did not encode `--erode`. Every `--erode N` run therefore landed on the
filename of the plain run with the same (policy, modality, arch, condition,
seed) and **overwrote it**. Slurm reported `COMPLETED` for all of it.

The only visible symptom was the total cell count *falling* from 130 to 127
after a wave that added 38 runs. Six cells were destroyed:
`{R1_block,R4_cross_session}_depth_alexnet_interior_only_s{0,1,2}`.

Worse than the loss: array tasks run concurrently, so **the survivor for each
seed was whichever erode value happened to finish last**. At R1 that left `e4`
seed 0 next to `e6` seeds 1–2. The erode sweep as collated before 2026-08-20 was
a random mixture wearing correct-looking labels — which is why `e1` appeared to
be "never run". **Any statement about erosion made before this date rests on
`e6` alone, and not even cleanly.**

`--guard` and `--ref-eligibility` were missing from the tag for the same reason.
Nothing has varied them within one policy yet, so no data was lost there.

Three fixes, all in place:

- **`run_tag(m)`** is one function keyed on the result dict, used both when
  writing a run and when auditing the runs directory, so writer and auditor
  cannot disagree about what makes a cell distinct. Default-valued axes stay out
  of the tag, so every already-correct filename is unchanged.
- **A pre-write check** compares `CELL_FIELDS` against whatever occupies the
  target path and raises rather than overwrites. Re-running an *identical* cell
  stays allowed — that is how a wave tops up seeds without knowing which exist.
  A future missing axis now fails loudly at the first colliding run.
- **`hiride_retag.py`** renames each file to the name its own metadata implies.
  The overwritten runs are gone, but survivors carry correct metadata, so this
  recovered the erode runs under honest names and freed the plain names for
  regeneration. Its report doubles as the re-run list. Run it read-only first.

```bash
python hiride_retag.py --runs $SCRATCH/hiride2/runs           # report
python hiride_retag.py --runs $SCRATCH/hiride2/runs --apply   # rename
```

This is the **seventh** instance in this campaign of an axis not reaching a key
— see §12.8 item 2 for the `n=8` version — and the first that destroyed data
rather than mislabelling it. The pattern is always the same: a hand-maintained
list of fields somewhere that has to be updated when a flag is added, and is
not. Both fixes here replace a hand-maintained list with something derived.

### 13.3 The R1 full-body arm is infeasible, not broken

All 15 tasks of the wave-15 R1 arm (`20144984`) failed with:

> `error: 3 test subjects absent from training (['036', '037', '045']...). A
> closed-set classifier has no output unit for them; this policy is
> identity-disjoint and belongs to paper 3.`

At guard 150 the `--eligibility full_body` filter leaves those three subjects
with **no training frames at all**. The `--ref-eligibility cues` switch added
for this wave fixed the *reference* construction but not the training set.

This is a dataset fact, not a bug — the guard is doing exactly its job.
**Report the full-body arm at R4 only** and state the R1 infeasibility in
Methods. The control exists where it matters: `interior_only stripe full_body`
at R4 has 5 seeds. Lowering the guard would make the arm non-comparable to
every other R1 cell; do not do it to fill the table.

### 13.4 Wave 16 — top-ups

38 cells, both policies, all `alexnet` gap-head depth: `scale_removed` and
`interior_only` at seeds 0–4 (they were sitting at n=2 while printing like any
other row, and they are the baselines the paired condition contrast subtracts
against), plus the erode sweep at `e1`/`e4`/`e6` × 3 seeds. Idempotent by
design — re-running an existing seed rewrites its own file — so it does not need
to know which seeds are missing. First submission `20145586` predates the
filename fix and its erode arm was lost to it; `20165081` is the good one.

### 13.5 A packaging near-miss worth knowing about

`pip install matplot` (an unrelated pyloco wrapper, not `matplotlib`) upgraded
`packaging` from `24.1+computecanada` to PyPI's `26.3` inside venv311 **while 15
training jobs were live**. TensorFlow 2.15.1 was verified to import and fit
after the fact, so nothing broke. The venv rule to follow: **`pip install
--no-deps`** for anything added after the TF install, and if a CC-patched wheel
does get replaced, `pip install --force-reinstall "packaging==24.1+computecanada"`.

### 13.7 Bootstrap intervals depended on processing order

`hiride_stats.py` seeded one generator (`default_rng(--seed)`) and consumed it
sequentially across every cell, so an interval depended on how many OTHER cells
happened to be bootstrapped first. Landing wave 16 — which touched
`scale_removed` and `interior_only`, not `sil_scaled` — moved the `sil_scaled`
bound from +0.19 to +0.10 pp with its own data untouched. Every other row
shifted too.

Fixed: `boot_rng(base_seed, key)` derives an independent stream from the
quantity's own key (blake2b of the cell key), so an interval is a function of
that cell's data and `--seed` and nothing else. Verified: identical interval for
the same key after 40 unrelated cells are bootstrapped in between.

`cluster_boot` is also vectorised — the mean over a resampled subject set is
`sum(correct counts) / sum(frame counts)`, two gathers and two row-sums instead
of concatenating frame arrays per draw. Byte-identical to the loop it replaces
(verified draw-for-draw), and fast enough that `--boot` default went 2000 →
20000, halving the Monte-Carlo spread of the 2.5 % bound from 0.064 to 0.031 pp.

**Every interval in the paper must be regenerated with this version.** Earlier
`stats_final.json` files carry order-dependent intervals.

### 13.8 GAIT IS NOT TESTABLE ON BIWI — measured, not assumed

The R3→R4 decomposition (§13.9) leaves gait as the one untried lever with a
real chance of raising cross-session depth. `hiride_motion.py` was written to
check feasibility BEFORE building a temporal model, and it says no.

Motion is ground-plane displacement in millimetres: the person's median depth
for the radial component, and their mask centroid column unprojected at that
depth (`(cent_x - 320) * z / 575.816`) for the lateral one. Radial distance
alone would misread someone walking across the field of view as stationary —
and `Training`'s 1347 mm span next to a 0.0 mm median radial step is exactly
that ambiguity, so it had to be resolved before concluding anything. Adding the
lateral component moved `Training` from 29.2 % to 32.3 % of frame pairs moving
and changed no verdict.

**Frame rate is 10 fps** (median inter-frame ts delta 100), so a ~1.1 s stride
cycle is ~11 frames.

| sequence | moving | longest unbroken run (p50) | recordings holding a stride |
|---|---|---|---|
| `Training` (R4 trains here) | 32.3 % | 7 frames | **2 / 50** |
| `Testing/Still` (R3 trains here) | 12.9 % | 3 frames | **0 / 28** |
| `Testing/Walking` (test side only) | 81.7 % | 15 frames | 21 / 28 |

`Training` subjects shuffle and are repositioned — a third of frame pairs move —
but never sustain a walk long enough for one stride cycle. **Both training pools
are therefore gait-free, so no gait feature can be LEARNED at either
recording-disjoint rung**, whatever `Testing/Walking` contains. The only split
that could fit gait is train-and-test within `Walking`, which is not
session-disjoint and answers nothing this paper asks.

Three independent blockers, any one of which would be sufficient:

1. no training pool contains sustained locomotion (2/50, 0/28);
2. 10 fps gives ~11 samples per stride — marginal for cadence, useless for limb
   dynamics;
3. ~203 usable walking frames per subject, and only 21/28 subjects have even one
   clean stride cycle.

**This retroactively explains the `--frames 10` null.** At R4, `scale_removed/f10`
scored 13.01 against 12.45 for a single frame, and `sil_scaled/f10` 11.70 against
14.59 — no gain, and it had no mechanism. It has one now: if the training pool
holds no locomotion, stacking ten consecutive frames supplies ten near-duplicate
static views, not motion. The null was a prediction, not a disappointment.

**For the paper.** Write this in Limitations as a measurement, not an omission:
BIWI cannot test whether gait carries clothing-invariant identity, and here is
the census showing why. That is a far stronger sentence than silence, and it
hands paper 3 a concrete corpus specification: **sustained walking in at least
two sessions per subject, at 25 fps or better.** Do not fit gait inside
`Walking` to have a number — it would measure the recording, which is the exact
error this whole re-run exists to correct.

### 13.9 Depth IS clothing-invariant — the R3→R4 decomposition

Author's question, 2026-08-21: *if depth is colour/clothing invariant, R1–R3
should not differ so much from R4.* The inference is right, and the mechanism
suite already answers it. Split the conditions by whether they contain the
person or the room:

| depth condition | R3 | R4 | Δ | | rgb R3 | rgb R4 | Δ |
|---|---|---|---|---|---|---|---|
| **background-carrying** | | | | | | | |
| full frame | 34.82 | 6.70 | −28.1 | | 79.51 | 5.59 | −73.9 |
| person removed (plate) | 38.57 | 4.92 | −33.7 | | 41.11 | 3.00 | −38.1 |
| person removed (hole) | 35.80 | 5.69 | −30.1 | | 55.31 | 5.60 | −49.7 |
| **person-only** | | | | | | | |
| person only | 8.65 | 7.87 | **−0.8** | | 47.81 | 14.46 | −33.4 |
| person, re-centred | 9.08 | 11.92 | **+2.8** | | 48.88 | 14.45 | −34.4 |
| size+position removed | 13.76 | 12.45 | **−1.3** | | 66.77 | 17.72 | −49.1 |
| silhouette | 7.48 | 10.06 | **+2.6** | | — | — | |
| silhouette, size+pos removed | 13.71 | 14.59 | **+0.9** | | — | — | |
| metric 3D scalars (mm) | 15.56 | 19.04 | **+3.5** | | — | — | |

**Every person-based depth representation is flat or RISING across the session
change. Every background-carrying one loses ~30 pp.** Exactly what a
clothing-invariant signal must do. RGB does the opposite: its person-only rows
fall 33–49 pp, because what they encode is clothing.

Three consequences the paper should state directly:

1. **Depth's 34.82 % at R3 is not a person-identification result.** Deleting the
   person entirely (`bg_plate`) scores HIGHER, 38.57 %. The full-frame depth
   model at R3 is reading the room, which is why it lands BELOW the person-only
   conditions once the room changes.
2. **The honest depth curve is not 62 → 35 → 6.7.** It is `sil_scaled`
   52.7 → 13.7 → 14.6, or metric 67.97 → 15.56 → 19.04 where R4 actually beats
   R3 (R3 is data-starved at ~65 frames/subject).
3. **RGB's whole advantage over depth is clothing.** On `scale_removed` the gap
   is **53.0 pp at R3** (66.77 vs 13.76) and **5.3 pp at R4** (17.72 vs 12.45);
   with the corrected head it closes to 18.53 vs 18.01.

The remaining real drop is **R1→R3**, and it is not clothing either — same
outfit throughout. It is recording identity: within one recording a subject
holds a near-constant standing distance and stance, so even millimetre
measurements carry a per-recording bias the classifier memorises. Adding
`stand_dist_mm` back drops R1 67.97 → 57.59, confirming it from the other side.
R1 measures "is this the same recording of this person"; R3/R4 measure "is this
this person".

### 13.10 Metric features and the CNN are COMPLEMENTARY — but score fusion does not capture it

`hiride_fuse.py` joins the CNN's stored per-frame posteriors (`cm_*.npz`) to a
RandomForest on the 12 metric scalars over the same split, on the shared frame
set. Nothing is retrained on the CNN side. Sanity check passes: the `cnn`
column reproduces every published R4 number to the decimal (14.60/12.45/11.92).

| R4 condition | cnn | metric | fused (w=½) | geo (log) | oracle | rescued |
|---|---|---|---|---|---|---|
| `sil_scaled` | 14.60 | 18.83 | 19.21 | 22.13 | **27.62** | 15.2 % |
| `scale_removed` | 12.45 | 18.83 | 17.08 | 19.54 | **26.18** | 15.7 % |
| `person_centred` | 11.92 | 18.83 | 15.48 | 17.39 | **27.04** | 17.2 % |

**What is established.** `oracle − metric` is **+8.79 [+5.11, +13.08]**,
**+7.35 [+3.67, +11.76]**, **+8.22 [+3.09, +14.64]** — every interval clear of
zero. The metric model correctly identifies ~1 frame in 6 that the CNN gets
wrong. So **~19 % is the ceiling of each representation separately, NOT the
information content of a Kinect v1 frame of a person.** There is roughly 8 pp
more identity in the frame than either method extracts.

**What is NOT established.** No fixed-weight score-level rule captures it.
`geo − metric` is **+3.31 [−2.00, +8.72]**, **+0.71 [−5.49, +7.00]**,
**−1.44 [−8.75, +6.33]**; `fused − metric` is negative in two of three. **Do not
quote 22.13 % as an improvement on 19.04 %** — the interval says
[−2.00, +8.72], and n = 28 subjects is the binding constraint as always. Both
fusion rules were fixed in advance, so nothing here is tuned; the failure is of
the rule, not of the protocol.

**The honest sentence for the paper:** the two representations fail on
different frames, and the gap between what either achieves alone (~19 %) and
what one of them achieves per frame (~27 %) is real and significant — but a
simple posterior combination does not realise it.

**Next test, and what it can show.** Feature-level fusion: retrain the CNN with
the 12 metric scalars concatenated at the head, so the network can learn a
frame-dependent combination rather than a global weight. The oracle bound says
~8 pp of headroom exists; whether a joint model reaches it is open. A cheaper
alternative that would license honest weight TUNING is to have the trainer save
posteriors for validation rows as well — currently only test rows are stored,
which is why no mixing weight could be selected without touching the test set.

**A note on process.** The first run of this experiment was garbage and said so
in its own output — 15 "seeds" in a 5-seed condition, one row with 2,933 test
frames beside rows with 5,642. `cnn_cells()` compared `m["condition"]`, the RAW
string, so `scale_removed@1b`, `/f10` and `/dsil` all matched `scale_removed`.
That is the **eighth** instance of this campaign's signature bug, and the second
this session — and `hiride_keys.py` had existed for weeks specifically to
prevent it. **Import `cond_key`/`arch_key`. Never re-derive cell identity.**

### 13.12 THE R4 NUMBER IS ~43 %, NOT 19 % — measurement validity and observation budget

The largest result of this session, and it changes §0. Nothing here is a better
model; it is two measurement decisions the campaign had not made.

**(a) `stature_mm` is not range-invariant, and it is the top-ranked feature.**
`hiride_metric_bias.py` fits one global fixed-effects slope per feature against
standing distance (per-subject fits are not deployable and are ill-conditioned
for subjects who barely move):

| feature | between-subject SD | slope per metre | drift over the walk |
|---|---|---|---|
| `stature_mm` | 105.2 mm | **89.5 mm/m** | ~197 mm — **1.9× the identity signal** |
| `height_p50` | 67.4 mm | 64.6 mm/m | ~142 mm — 2.1× |
| `w_15` | 49.9 mm | **−0.9 mm/m** | ~0 |
| `w_30` | 38.5 mm | **−4.5 mm/m** | ~0 |

**TEN OF THE TWELVE FEATURES DRIFT MORE ACROSS THE WALK THAN THEY VARY BETWEEN
PEOPLE.** Ranked by `drift/sig` = |slope| x 2.2 m (the span of
`Testing/Walking`) / between-subject SD — below ~0.5 is usable, above 1 means
the range moves it further than people differ:

| feature | drift/sig | | feature | drift/sig |
|---|---|---|---|---|
| `w_15` | **0.04** | | `volume_proxy_l` | 1.78 |
| `w_30` | **0.25** | | `stature_mm` | 1.87 |
| `w_90` | 0.93 | | `height_p05` | 1.92 |
| `w_45` | 1.26 | | `w_60` | 2.07 |
| `depth_extent_mm` | 1.54 | | `height_p50` | 2.11 |
| `surface_area_m2` | 1.55 | | `w_75` | **2.34** |

The ordering explains itself. With bands anchored at the bottom of the visible
body and scaled by stature, a band's position error is `stature_error x f`, and
the resulting width error is that times the width GRADIENT at that height. So
`w_75` (shoulders, where width changes fastest with height) is worst at 2.34;
`w_15`/`w_30` sit next to the anchor and barely move; `w_90` is at the neck
where width changes slowly, so it drifts less than the bands below it despite a
larger position error. This is a positional artefact, not a sensor limit.

**Which features drift names the mechanism.** Widths near the anchor need no
vertical extent and do not drift at all. Every HEIGHT-derived feature does, because at close range
the vertical FOV clips the body and a clipped body is a shorter body. This is
the frame-truncation confound `hiride_range_profile.py` was built to test,
appearing as a bias inside the features rather than as a probe-accuracy effect.

**(b) Only 25.6 % of `Testing/Walking` frames contain a whole body**, and 36.3 %
of R4 test frames sit outside the training corpus's p05–p95 distance band.

Splitting the R4 test set on that gate (`--test-eligibility full_body`):

| R4 test frames | accuracy |
|---|---|
| unclipped (2,933) | **28.06 %** |
| clipped (2,709, back-solved) | **9.3 %** |
| all (5,642) — the published number | 19.04 % |

Training on unclipped frames as well adds only **+0.83 pp** (28.06 → 28.89), so
this is not about learning better; it is that a clipped body yields a wrong
measurement and no training regime repairs it. Rejecting frames the sensor
cannot measure is quality-gated frame selection — ordinary in biometrics, and a
real option for a system watching someone walk.

**(c) Composed with an observation budget** (`hiride_sequence.py --full-body`,
posterior aggregation over consecutive in-recording windows):

| frames per decision | decisions | cnn | metric | geo |
|---|---|---|---|---|
| 1 | 2933 | 18.40 | 28.86 | 30.81 |
| 10 | 281 | 21.42 | 39.72 | 38.43 |
| **25 (2.5 s)** | **103** | 21.36 | **43.30** | 42.72 |
| 50 | 45 | 19.11 | 49.33 | 47.11 |
| whole tracklet | 28 | 20.71 | 50.71 | 50.00 |

Whole-tracklet subject-cluster CI: metric **50.71 % [32.9, 68.6]**, against
chance 3.57 % and majority 6.34 %.

**QUOTE 43.30 %, NOT 50.71 %.** The whole-tracklet row is one decision per
subject — 28 of them — and its interval is 36 pp wide. W=25 rests on 103
decisions and is where the curve is still trustworthy. Always state the gate's
retained fraction (52.0 % of test frames) beside it: this answers "how well does
this work where the measurement is valid", which is a different and more useful
question than "how well does it work when forced to answer regardless", but the
two must never be quoted as though they were the same.

**The CNN barely benefits** (18.40 → 20.71 across the entire sweep) while the
metric features nearly double. Systematic error does not average away; noise
does. Same signature as 13.10's `rescued` column.

**What this does to the paper.** §0 is now rewritten. FINAL NUMBERS use the best
recipe (`alexnet/stripe/aug8/tf10`, `scale_removed`), not the gap-head cell this
section was first written from: at 25 frames/decision, CNN 32.62 % [+17.7, +48.4],
metric 43.30 % [+30.3, +56.1], fusion 49.90 % [+34.4, +65.4].

**And the best recipe changed the CNN's character, which is a result in itself.** The
gap-head CNN gained nothing from integration (16.39 -> 19.61 -> 20.00 across the
window sweep); the augmented one gains steadily (23.40 -> 32.62 -> 37.78). Augmentation
makes the model invariant to framing, which converts SYSTEMATIC error into noise -- and
noise is the only kind integration can remove. That is the mechanism behind §13.10's
`rescued` column and §13.17's finding that the plain CNN's errors do not average away. The privacy conclusion gets STRONGER,
not weaker: "depth is anonymous because humans cannot read it" is refuted much
more firmly by 43 % than by 15 %. The deployment sentence should now distinguish
a single frame (~19 %, and ~9 % if the body is clipped) from a short observation
under frame selection (~43 %).

**What did NOT work, recorded so it is not retried.** De-trending each feature
against distance with a global slope COSTS accuracy within a session — R1
67.97 → 44.30, R3 15.56 → 9.23 — and is neutral at R4 (19.04 → 19.28).
Distance-correlated variance is a legitimate shared cue when train and test come
from one session; removing it only helps where the distributions differ, and
there only marginally. Averaging the FEATURES over a window instead of the
posteriors also fails, badly and worse with window length (18.83 → 5.37 % at 100
frames), because a test window spans standing distances a training window never
does — posterior averaging survives that since each frame still votes separately.

### 13.13 Feature work: what it bought, and where 28 subjects stop resolving

**Crown-anchored shape features** (35 columns: eight bands below the crown x
width/thickness/circumference/aspect, plus three ratios). Frame-level at R4 on
full-body frames: `metric` 28.06 %, `shape` 18.70 %, **`metric+shape` 32.06 %**;
at R3, 21.91 % -> **33.62 %**. So they add real information, but only in
combination — `shape` alone is worse than the 12 it was meant to replace.

**The gain inverts under aggregation.** Against `metric` alone: 25-frame
windows 43.30 -> 42.33, whole tracklet 50.71 -> 48.57. Within a tracklet the
subject's range sweeps systematically, so a distance-driven error is correlated
across the whole window and integration cannot remove it. **Frame-level accuracy
is the wrong objective when the deployment integrates** — a drifting feature is
worse than useless there, however much it helps one frame.

**Thickness is the one real physical find.** `ht_300` has the second-lowest
drift of all 47 columns (0.10) and every `ht_*` lands between 0.10 and 0.91,
while crown-anchored WIDTHS beyond 200 mm still drift ~2.0. Thickness varies
slowly with height, so it survives band misplacement; width does not. (Drift
rising with band offset also says the residual defect is a SCALE error in the
height axis, not the offset error crown-anchoring fixed — probably the ground
plane. Third distinct defect; same tool would diagnose it.)

**LABEL-FREE DRIFT SELECTION CANNOT WORK ON THIS DATASET.** `select_columns`
estimates drift from training rows and reports `stature_mm` at **0.02**; the
pooled diagnostic measures **1.87** for the same column. Not a bug —
`Training` spans 2187–3565 mm, and the drift is produced by frame clipping
below ~2200 mm, which `Training` barely contains. The bias is out-of-
distribution by construction, so no criterion fitted on the training pool can
detect it. The full-body gate works precisely because it is a per-frame
VALIDITY check rather than anything learned.

**DO NOT QUOTE THE THRESHOLD SWEEP.** Four (drift, snr) pairs were tried and
the best read 46.02 % at 25 frames and 57.86 % whole-tracklet. That is the
maximum of four attempts scored on the test set — the exact failure the
criterion was meant to prevent.

**And nothing in the sweep is resolvable anyway.** At 25 frames there are 103
decisions, so the binomial SE near 45 % is **4.9 pp**; whole-tracklet has 28
decisions and SE **9.4 pp**. Every selection variant (43.11–46.02) sits inside
one SE of plain `metric` (43.30). **The aggregated operating point cannot
distinguish any of this feature work.** The frame-level gain (28.86 -> 31.41 on
2,933 frames) is the only part with enough decisions to be worth a claim, and
it needs a subject-clustered interval before it gets one.

**Where this leaves the feature question.** What survives is the gate and the
observation budget — both measurement discipline, neither a feature. Better
features are plausibly worth a few points frame-level and demonstrably nothing
after integration. Settling it needs more SUBJECTS, not more columns: n = 28 is
the binding constraint here exactly as it has been for every other claim in this
campaign.

### 13.14 Feature reference — all 53 columns in `metric_features.npz`

Computed by `hiride_metric.py` from the RAW tree: each frame's person pixels are
unprojected with the Kinect intrinsics (fx = fy = 575.816, cx = 320, cy = 240)
into a GRAVITY-ALIGNED frame using the per-frame ground plane, giving three
body axes — `h` (height above ground), `lat` (across), `dep` (front-to-back).
Every length below is millimetres in that frame, so it is comparable between
people and cameras by construction. `drift` is the range-stability figure from
§13.12/§13.13: |slope per metre| x 2.2 m over between-subject SD. Below ~0.5 is
usable; above 1 the feature moves more with standing distance than it varies
between people.

**A. Nuisance and validity — 6 columns, excluded from `metric` by default**

| column | meaning |
|---|---|
| `stand_dist_mm` | median depth of person pixels. THE range covariate. Adding it as a feature costs 10 pp at R1 (67.97 -> 57.59) because it is a recording shortcut |
| `ground` | 1 if a real ground plane was used, 0 if the camera -Y fallback |
| `n_points`, `valid_frac` | person pixel count; fraction of frame with valid depth |
| `top_clip`, `bot_clip` | mask touches the top / bottom frame row. **`bot_clip` is the one that matters** — it drives the full-body gate that lifts R4 from 19.04 % to 28.06 % |

**B. `BASE_METRIC` — the 12 published columns (19.04 % at R4, PINNED)**

| column | meaning | drift |
|---|---|---|
| `stature_mm` | p99.5 - p0.5 of `h`. Standing height | 1.87 |
| `height_p50`, `height_p05` | median / 5th pct of `h` above the base. Mass distribution | 2.11 / 1.92 |
| `depth_extent_mm` | p99 - p1 of `dep`. ONE whole-body thickness number | 1.54 |
| `w_15` ... `w_90` | lateral width (p97.5 - p2.5 of `lat`) in a band at that FRACTION OF STATURE above the base, half-width 4 % of stature | 0.04 – 2.34 |
| `surface_area_m2` | sum of per-pixel areas (z/fx)(z/fy). Build proxy | 1.55 |
| `volume_proxy_l` | surface area x depth extent | 1.78 |

**The defect in this block:** the `w_XX` bands are anchored at `base` (the
bottom of the VISIBLE body) and scaled by `stature`. Both break when the feet
leave frame — 98 % of close-range frames — so the band lands on different
anatomy depending only on how much was clipped. Band position error is
`stature_error x f`, and the width error is that times the width GRADIENT, so
`w_75` (shoulders, steepest gradient) is worst at 2.34 while `w_15`/`w_30` sit
beside the anchor and barely move.

**C. Crown-anchored shape block — 35 columns (`shape`)**

Eight bands at absolute offsets d ∈ {100 ... 800} mm BELOW THE CROWN
(p99.5 of `h`), half-width 40 mm. Absolute offsets from the top, because the
crown is visible far more often than the feet (top-touch 0.43 vs bottom-touch
0.98 at close range) and a millimetre offset is anatomically stable however
much of the legs is missing. On a ~1750 mm adult: 100 = mid-head, 200 =
chin/neck, 300 = shoulders, 400 = chest, 500 = lower chest, 600 = waist,
700 = hip, 800 = thigh.

| family | count | meaning | drift range |
|---|---|---|---|
| `hw_ddd` | 8 | lateral width in the band | 0.33 (hw_200) – 2.20 (hw_400) |
| `ht_ddd` | 8 | **thickness** front-to-back in the band. A NEW AXIS — the old set had one global `depth_extent_mm` for the whole body, where chest-vs-waist depth is a standard anthropometric discriminator | **0.10 – 0.91, the most range-stable family in the set** |
| `hc_ddd` | 8 | Ramanujan elliptical circumference from semi-axes w/2, t/2 — the circumference a tailor would tape, from the two axes the sensor can see | 1.12 – 2.21 |
| `ha_ddd` | 8 | aspect ratio t/w. Scale-free, so it cancels whatever the crown anchor still gets wrong | 0.32 (ha_200) – 3.91 |
| `r_a_b` | 3 | width ratios `hw_a / hw_b` for (200,700), (200,400), (400,700). Shoulder-over-hip and neighbours; scale-free | 0.53 – 0.86 |

**What the block bought.** Frame-level at R4 on full-body frames:
`metric` 28.06 % -> `metric+shape` **32.06 %**; at R3, 21.91 % -> **33.62 %**.
`shape` ALONE is worse (18.70 %) — the value is in combination. And the gain
INVERTS under aggregation (§13.13), because drifting features produce errors
correlated across a tracklet.

**NO SKELETON COLUMNS EXIST.** 53 = 6 + 12 + 35 exactly, so the `bone_` path in
`hiride_metric.py` produced nothing and `hiride_metric_floor.py`'s `skeleton`
and `both` sets never appear. Limb proportions — leg length against torso, the
most obviously identity-bearing geometry a body has — are therefore NOT
measured anywhere in this campaign, because they need joint landmarks that
neither the silhouette nor these features provide. If BIWI ships `*_skel.txt`,
this is the single largest gap in the feature set.

### 13.15 METHODOLOGY: what the userMap does to every masked number

Author's challenge, 2026-08-21: *depth is cheated by using the human map while
colour was not; extracting the human is done with a ground-truth map.* Half
right, and the half that is wrong matters more than the half that is right.

**The mask is applied to BOTH modalities.** Every rgb mechanism row uses the
same shipped `userMap` — `person` 14.46 %, `scale_removed` 17.72 % at R4. RGB
is not handicapped relative to depth anywhere in the suite.

**But the mask is DERIVED FROM DEPTH**, by the OpenNI/NITE user tracker running
on the depth stream. So the assistance is not symmetric:

- a DEPTH system obtains that mask from its own sensor at runtime, so
  masked-depth rows describe a deployable depth-only system;
- an RGB-ONLY system cannot obtain it at all. Masked-rgb rows therefore
  describe an RGB-**D** system, not an RGB camera.

**The oracle step advantages RGB, not depth.** `rgb scale_removed` 17.72 % at
R4 is not an RGB-camera result. Depth's 12.45 % is the closer of the two to
honest. This must be stated, because a reader will otherwise reach for exactly
the opposite conclusion, as the author did.

**Call it what it is: not ground truth.** §0 currently says "the dataset's
shipped ground-truth masks". The userMap is sensor-stack OUTPUT, not human
annotation — which is what makes it available at deployment for a depth system.
~~CONFIRM AGAINST THE BIWI DOCUMENTATION BEFORE PUBLISHING, because the whole
deployability argument above turns on it.~~ **CONFIRMED 2026-08-31 (§14.2): the
maps are the live Microsoft Kinect SDK v1 player-index segmentation, per the
dataset page, the Munaro 2014 chapter and the SDK format docs. The
deployability argument stands; use §14.2's caption sentence.**

**And it is not free even for depth.** §12.5: naive depth segmentation (1500 mm
slab + largest connected component) reaches recall 0.976 but precision 0.204,
covering 39 % of the frame. The shipped map is the SDK's learned body-part
classifier, so every masked number is bounded by "given segmentation at least
this good".

**HOW TO FRAME IT IN THE PAPER.** Two clearly separated classes of result:

1. **Systems results — no oracle input.** The full-frame ladder. R4 depth
   6.70 %, rgb 5.59 %. This is what a camera of each kind achieves.
2. **Mechanism results — given the sensor's own user segmentation.** The whole
   condition suite, the metric features, the trivial-cue floor, the full-body
   gate (`bot_clip` comes from the mask), and therefore the ~43 % headline of
   §13.12. These answer "what information is present and what does the model
   use", NOT "what would a deployed system achieve".

Every table in class 2 needs one caption sentence: *"person segmentation is
taken from the sensor's shipped user map; for depth this is available at
runtime, for RGB it is not, so the RGB rows describe an RGB-D system."* §0's
existing sentence about the trivial-cue floor already says this for one table
— extend it to all of them rather than leaving it as a footnote on the floor.

**The experiment that would close the gap**, if a reviewer presses: run the rgb
mechanism conditions with an RGB-DERIVED segmentation (a pretrained person
segmenter, or GrabCut) and report the difference. That converts a caveat into a
measurement. Not run; scoped and honest to omit with the caveat stated.

### 13.16 Skeletons: NOT paper 2's material — and the earlier entry was wrong twice

An earlier version of this section said skeleton tracking had failed and urged
fixing it. **Both halves were wrong.**

**Wrong on territory, which is what matters.** §11.1 settled it on 2026-08-19:
paper 1 is PUBLISHED and skeleton-only, a 20-D bone-segment-length feature
vector on 14 participants. `_skel.txt` is off-limits to paper 2 **entirely**,
including as a pose covariate — `Testing/Still` provides pose control instead.
Bone-segment lengths and limb-proportion ratios ARE paper 1's contribution, so
building them here would have cannibalised a published paper of the author's
own. This was checked only after the features were written; the code is
reverted and `hiride_metric.py` now declines to read `_skel.txt` deliberately,
with the reason in a comment at the call site, rather than leaving the boundary
to be enforced by accident.

**Wrong on the facts, recorded for whoever DOES own this material.** The
skeletons track fine. Every frame ships one (23,904 in `Training.rar`, 15,377
in `Testing.rar`, 39,281 total), and the files hold a fully-populated
20-joint Microsoft Kinect SDK v1 skeleton — 14 columns per joint: a leading
constant, XYZ in metres, the 2D projection, confidence, a spare, PARENT and
JOINT indices, then a quaternion. The parent links confirm the layout
(0->1->2->3 hip-centre/spine/shoulder-centre/head, 2->4..7 and 2->8..11 arms,
0->12..15 and 0->16..19 legs), and one inspected frame gives head Y +0.733 m
against feet -0.968 m: a 1.70 m stature.

The "168 of 28,037 frames" figure came from two bugs, both now documented and
both worth knowing before anyone tries again:

1. `sibling()` reused the DEPTH stream's timestamp to name the skel file. Each
   BIWI stream carries its own, so the derived name usually does not exist —
   the 168 were frames where two streams happened to be stamped identically.
   Glob the frame prefix instead.
2. `read_skel()` tried strides 3/4/9/12 and took the first that divided the
   float count. 20 joints x 14 columns = 280 floats, which 4 divides, so where
   it ran at all it returned 70 misaligned "joints" from a 20-joint file. Parse
   by column and index by the file's own joint id.

**For paper 2 this changes nothing.** The relevant consequence is the opposite
of what the earlier entry claimed: limb proportions are not a gap in paper 2's
feature set, they are another paper's result. What paper 2 can say is that a
CNN on raw depth does not recover geometry that tracked joints make explicit —
citing paper 1 for the joints, claiming nothing from them.

### 13.17 The CNN does NOT fail for want of metric scale — pre-registered, refuted

Wave 17 handed the network the one quantity it cannot compute: the subject's
standing distance, appended to the pooled image features (`--aux dist`,
z-scored on train rows, frame set unchanged so each cell pairs exactly against
its `--aux none` partner). The prediction was fixed in `make_runs.py` before
the run and restated in `hiride_aux.py`, so the verdict could not be
reverse-engineered.

| policy | condition | size | none | +dist | delta | subject-cluster CI |
|---|---|---|---|---|---|---|
| R3 | `person` | kept | 8.61 | 8.86 | +0.25 | [−1.98, +2.42] |
| R3 | `person_centred` | kept | 9.41 | 9.89 | +0.48 | [−1.39, +2.43] |
| R3 | `scale_removed` | removed | 14.89 | 14.05 | −0.84 | [−4.64, +3.04] |
| R3 | `sil_scaled` | removed | 14.05 | 13.74 | −0.31 | [−3.23, +2.51] |
| R4 | `person` | kept | 10.66 | 7.67 | −2.98 | [−9.48, +3.08] |
| R4 | `person_centred` | kept | 11.17 | 11.10 | −0.07 | [−9.57, +9.57] |
| R4 | `scale_removed` | removed | 13.54 | 10.03 | −3.51 | [−11.22, +4.26] |
| R4 | `sil_scaled` | removed | 13.15 | 16.02 | +2.88 | [−3.54, +9.30] |

Mean delta: size-kept **−0.58 pp**, size-removed **−0.45 pp**. The two groups
were predicted to SEPARATE and do not. Every interval straddles zero.

**Where the test has power, the hypothesis is excluded, not merely unproven.**
At R4 the intervals are ±9 pp on 3 seeds, so only a very large effect would
have shown — read R4 as uninformative. At R3 they are ±2.4 pp, so distance
buys **at most +2.4 pp** on the size-preserving conditions. The gap this was
meant to explain is the CNN's 18.40 % against the metric features' 28.86 % at
R4. A ceiling of 2.4 pp does not close 10 pp.

**So the "convnets discard metric scale" story is wrong as a SUFFICIENT
explanation.** The network cannot compute millimetres, that much is true — but
handing it the missing term changes nothing, so not computing them was not
what was holding it back.

**What survives as the explanation of the CNN's weakness**, all measured:

1. **It reads outline, not 3D shape.** Quantising depth to 4 bits — 375 mm per
   level, the whole body inside one level — costs nothing at R4 (13.02 vs
   12.45 at 16 bits, §8.4), and its best R4 input is `sil_scaled`, a binary
   silhouette. Interior relief is not being used, and at 2–4 m the sensor
   cannot resolve it anyway (26 mm quantisation step at 3 m against ~15 mm of
   facial relief).
2. **Its errors are systematic, not noisy.** Aggregating a tracklet lifts the
   metric model 28.86 -> 50.71 % and the CNN only 18.40 -> 20.71 % (§13.12).
   It makes the same wrong call frame after frame — recording memorisation,
   which no extra input fixes.
3. **Sample size.** ~7,894 training frames for 28 classes at R4, but
   consecutive frames are near-duplicates, so independent samples per class
   number in the tens against ~23M parameters. ImageNet ConvNeXt does not
   rescue it (8.45 % at R4), so this is a data limit and not an AlexNet one.

**For the journal this is a better result than a confirmation would have been.**
It is a pre-registered test with a stated falsifier, run and refuted, and it
closes a question a reviewer would otherwise raise: *did you try giving the
network the calibration it lacks?* Yes, and it did not help. Report it in the
negative-results section with the R3 power bound, which is what makes it an
exclusion rather than a shrug.

### 13.18 Cohort-size curve — external validity, axis 1 of 2

49.90 % at R4 is on 28 enrolled people where chance is 3.57 %, and that number
is bound to its gallery. `hiride_cohort.py` measures the curve: 12 draws per
cohort size, the RandomForest RETRAINED on exactly the K enrolled subjects
(the CNN arm is approximated — see below), full-body gated, 25 frames/decision,
best recipe.

| K | chance | cnn @W | metric @W | fusion @W | x chance | spread across draws |
|---|---|---|---|---|---|---|
| 4 | 25.00 % | 67.51 | **83.85** | 75.24 | 3.0x | **60.0 pp** |
| 7 | 14.29 % | 58.70 | 70.31 | 73.13 | 5.1x | 31.3 pp |
| 10 | 10.00 % | 58.64 | 63.00 | 73.15 | 7.3x | 36.2 pp |
| 14 | 7.14 % | 43.16 | 56.86 | 60.39 | 8.5x | 25.8 pp |
| 18 | 5.56 % | 42.15 | 52.47 | 59.34 | 10.7x | 16.6 pp |
| 21 | 4.76 % | 38.17 | 50.08 | 55.42 | 11.6x | 14.4 pp |
| 24 | 4.17 % | 35.04 | 47.20 | 52.90 | 12.7x | 10.4 pp |
| 28 | 3.57 % | 32.62 | 43.30 | 50.29 | 14.1x | 0.0 pp |

**Three findings, and the third is the one to lead with.**

1. **Accuracy falls, margin over chance RISES** — 3.0x to 14.1x, monotone. The
   system becomes less accurate and more informative as the cohort grows. State
   both; the raw curve alone reads as degradation and the ratio alone hides the
   operating point.
2. **Fusion is not always better.** At K=4 it is WORSE than metric features
   alone (75.24 vs 83.85): folding a weak CNN into a strong geometric model
   costs accuracy when the gallery is small. Do not present fusion as
   uniformly best.
3. **AT SMALL COHORTS, IDENTIFIABILITY DEPENDS ON WHO ELSE IS ENROLLED.** The
   spread across 12 draws at K=4 is **60 pp** — some four-person cohorts are
   near-perfectly separable, others near chance — and it falls monotonically to
   0 pp at K=28, where only one cohort exists. A designer cannot choose their
   residents, so for a household or care-bedroom deployment the RANGE is the
   honest quantity and the mean is close to meaningless. This is the most
   deployment-relevant result in the campaign and it has no analogue in the
   frame-level tables.

**THE CNN ARM IS OPTIMISTIC — THE VALIDATION FAILED.** The curve's CNN column
is approximated: trained once on 28 classes with only the decision restricted
to K columns. Wave 18 (`20239791`, 36/36 COMPLETED) retrained it per cohort on
the SAME draws, evaluated on the SAME gated frames, both trained ungated — so
the only difference is whether the network saw K classes or 28:

| K | approximated | RETRAINED | gap |
|---|---|---|---|
| 7 | 47.66 % | **36.71 %** | **−10.95 pp** |
| 14 | 33.15 % | **31.94 %** | −1.21 pp |
| 21 | 28.09 % | **24.86 %** | −3.23 pp |

Restricting a 28-class model's decision **overstates** what a K-class model
achieves, by ~11 pp at K=7, and the gap narrows as K approaches 28 (where the
two coincide by construction). The direction is sensible after the fact: a
model trained on 28 identities sees ~4x the training frames of one trained on
7, and the harder task regularises it.

**Consequences, and they are not cosmetic:**

- **The metric arm stands** — it is genuinely retrained per cohort.
- **The CNN column must NOT be quoted as-is.** Either substitute wave 18's
  retrained points (K = 7/14/21 only) or label the column explicitly as an
  upper bound.
- **The FUSION column inherits the optimism**, because it fuses the
  approximated CNN posteriors. Its small-K values are overstated by an unknown
  amount — smaller than the CNN's own gap, since the metric arm carries most
  of the fusion, but not zero. Re-running fusion against the retrained
  posteriors at K = 7/14/21 would bound it; not yet done.
- The 60 pp draw-spread at K=4 and the monotone x-chance trend are unaffected:
  both are dominated by the metric arm.

**A real finding hides inside the failure.** Training on MORE identities than
you enrol improves accuracy on the enrolled ones — the 28-class model beats the
7-class model on the same 7 people. For paper 2 that is a closed-set statement
about training data, not open-set re-ID, so it stays inside the boundary; but
say it carefully, because the natural next step (train on a population, enrol a
subset) is squarely paper 3's territory.

**Axis 2 — a second corpus — is BLOCKED.** `$SCRATCH/datasets` holds only
BIWI (`Training.rar`, `Testing.rar`). A second corpus needs a download and a
prep path, so it cannot be an overnight job. The cohort curve strengthens the
COHORT axis only; room, camera pose and protocol remain single-sourced, and
§3's three options still stand.

### 13.11 Open items

1. **Wave 16b (`20165081`) must land before any `interior_only` or erode number
   is quoted.** Then `bash collect_all.sh` and re-render figures.
2. **`sil_scaled` vs `full` at R4: reproducibly positive, but quote the
   interval.** `+7.89 pp`, and the 95 % subject-cluster lower bound across five
   independent bootstrap seeds (0–4, `--boot 20000`) is
   **+0.21, +0.21, +0.15, +0.12, +0.18** — positive every time, spread 0.09 pp.
   It is the only R4 contrast whose interval clears zero, and that statement is
   now stable rather than an artefact of processing order (§13.7 — the earlier
   `+0.10` that suggested otherwise came from the buggy shared RNG).

   So it may be reported as significant. What it must not be is *oversold*: the
   lower bound is ~0.2 pp on a 7.89 pp effect, which is "barely clears zero at
   n = 28 subjects", not a robust margin. Always print the interval next to the
   point estimate, state `--boot` and `--seed` in Methods, and do not let the
   paper's central argument rest on this one row. It does not need to: the
   collapse (+39.9 → +1.2 pp, Fig. 1) and the finding that what survives is
   framing-normalised outline rather than metric depth both follow from the
   ORDERING of conditions across many cells, which no single interval controls.

3. Figures 1–5 are final in form; only their inputs change.
3b. **Wave 17 is closed (§13.17).** No further architecture work is warranted
   at n = 28: the two candidate representational fixes are now both tested
   (score fusion §13.10, metric scale §13.17) and neither moved the number.
4. §12.8 items 1, 3 and 4 are untouched by this session and still stand.
5. **Gait is closed — negative, §13.8.**
6. **Score-level metric+CNN fusion is closed — complementarity confirmed, the
   fusion itself not significant (§13.10).** The open follow-up is
   FEATURE-level fusion: concatenate the 12 metric scalars at the CNN head and
   retrain. ~8 pp of headroom is proven to exist by the oracle bound; whether a
   joint model reaches it is the question. Cheap: one wave, R4 + R3, three
   conditions, 5 seeds.
7. ~~**Re-run 13.12's composition with the best CNN recipe**~~ DONE — numbers
   in §13.12. Remaining: regenerate every figure and table quoting an R4 number,
   and settle the external-validity question in §3 before drafting. Old item: (`stripe/aug8/tf10`,
   18.01 % at R4 rather than the 14.59 % gap-head cell used there) and with more
   seeds, then regenerate every figure and table that quotes an R4 number.
8. ~~Have the trainer save posteriors for VALIDATION rows, not just test rows.~~
   DONE 2026-08-31 (§14.1): every cell trained from now on stores
   `val_rows/val_subject/val_truth/val_prob` in its `cm_*.npz`. Cells from
   earlier waves do not have them — a val-tuned fusion weight is only possible
   on wave-19+ cells or after re-runs.

---

## 14. Session record 2026-08-31 — decisions closed, the final batch, and the sync

Everything here was prepared on the laptop and lands on the cluster via ONE
login-node command:

```bash
cd ~/toolbox && git pull && bash submit_paper2_final.sh   # then, next morning:
bash collect_final.sh
```

The script states its own GPU budget before submitting (~170 cells + two short
single jobs ≈ 10–14 GPU-h at %8 concurrency, overnight at FairShare 0.262) and
ends with a CPU `hiride-analysis` job, dependent `afterany` on everything else,
that regenerates every statistic, figure and table from artifacts — so the
morning readout is one file even if individual cells failed.

### 14.0 Two decisions closed by the author (2026-08-31)

- **The 2023 manuscript was submitted several times and rejected every time; it
  was never published.** So the new paper is a FRESH submission — no formal
  erratum/retraction mechanics, no correction letter. §3's framing stands
  unchanged; the word "retraction" in this document means the internal
  withdrawal of the 0.99 claim, and the paper itself should simply supersede.
- **External validity = option 1** (second public corpus, ladder only). See
  §14.3 for the corpus and what its rungs mean.

### 14.1 Code added this session (all additive; every default reproduces prior behaviour)

| what | where | why |
|---|---|---|
| `--aux metric` (12 BASE_METRIC scalars at the head, z-scored on train) | `hiride_train.py` | feature-level fusion, the one experiment with proven ~8 pp headroom (§13.10); wave 19 |
| `--mask-source rgbseg` + `hiride_rgbseg.py` (DeepLabV3 person masks from RGB alone) | trainer + new script | closes §13.15's oracle-mask asymmetry as a measurement; wave 20 |
| val-row posteriors in `cm_*.npz` | trainer | §12.8 item 8 / §13.11 item 8 — enables honest fusion-weight tuning later |
| `mask_source` axis | `hiride_keys.AXES`, `CELL_FIELDS`, `run_tag` | the ninth-bug pattern, pre-empted: new axis, added to the key in the same commit |
| subject-cluster CIs in `hiride_metric_floor.py` | `--boot`, printed + JSON | §12.8 item 1 — 19.04 / 28.06 / 32.06 finally get intervals |
| paired contrasts at the CI window (`geo−metric`, `cnn−metric`, `geo−cnn`) | `hiride_sequence.py` | THE missing headline statistic: whether "fusion 49.90 vs metric 43.30" is a real difference is decided by this paired CI, not by two overlapping marginals |
| top-k, per-subject identifiability, answer-when-sure coverage | `hiride_sequence.py` | deployment-relevant closed-set reporting from stored posteriors; per-subject spread is the privacy finding at the individual level |
| `geo_rt_w` retrained-fusion column | `hiride_cohort.py` | §13.18's "fusion inherits the optimism" — fused against wave 18's retrained posteriors at K=7/14/21 |
| `hiride_dropcorr.py` | new | §11.1's untested prediction: per-identity R0→R1 drop vs near-duplicate ratio, Spearman over the 10 in-house identities |
| `hiride_latency.py` | new | §11.4's measured efficiency negative result: exact params + throughput, 1ch vs 3ch, incl. a 2023-style Flatten→Dense head for the "where the size actually lived" sentence |
| `hiride_iaslab_prep.py` + wave 21 | new | the second corpus (§14.3) |
| waves 19 (60 cells) / 20 (30) / 21 / 16 top-up (38, idempotent) | `make_runs.py` | §14.0; wave 16 re-included as cheap insurance in case array `20165081` did not fully land |
| `submit_paper2_final.sh` + `collect_final.sh` | new | the single submission; also re-runs `hiride_signal.py --per-class 400` at a 6 h wall (§12.8 item 3) and regenerates stats (`--boot 20000`, order-independent §13.7), metric floor (headline + full-body-test variants), sequence (gated + ungated), cohort, fusion, figures, `tables.tex` |

Waves 2–18 still emit byte-identical runs files (verified), and legacy result
filenames are unchanged by the new axes (verified — a file with no
`mask_source` key resolves to the default through `AXES`, so the pre-write
clash check cannot refuse old cells).

### 14.2 userMap provenance — VERIFIED, the deployability argument stands

Two independent web agents, full-text sources. Verdict: the `_userMap.pgm` is
the **live Microsoft Kinect SDK v1 player-index segmentation**, produced by the
tracker during acquisition — sensor-stack output, not manual annotation, not
offline computation.

- Dataset page (Munaro, 2013; via Wayback — the live site 404s): "synchronized
  RGB images …, depth images, **persons' segmentation maps and skeletal data
  (as provided by Microsoft Kinect SDK)**, in addition to the ground plane
  coordinates."
- Munaro et al. 2014 (the *Person Re-Identification* chapter): "For each
  subject we provide … **a segmentation mask and the skeleton as provided by
  the Kinect SDK**."
- Format corroboration from the SDK docs: player indices are 0–6 by
  specification (index 0 = no player, 1–6 = players) — which also retro-explains
  §5.2's observations: subject 022's mid-recording index change is the SDK
  assigning a fresh random slot on re-acquisition, and the 22.3 % contiguous
  empty-map runs are tracker loss (SDK range ~0.8–4 m).
- **Correction absorbed into §5.2**: the indices are Microsoft SDK player
  slots, NOT OpenNI user IDs. OpenNI+NITE is what the same group used for the
  *IAS-Lab* RGBD-ID dataset, per their ICRA 2014 paper — a fact §14.3 uses.
- **Also now citable rather than merely measured**: the Testing session was
  captured "on a different day", "in different locations", with "most subjects
  … dressed differently" (chapter + dataset page). This is the documentation
  backing for §8.6's finding that R4 = day + clothes + camera/room; note
  "MOST subjects", not all — keep §8.6's measured +620 mm as the quantitative
  statement.

**Caption sentence for every mechanism-class table (use verbatim):**
> "Masks are the BIWI RGBD-ID user maps — per-pixel player indices produced
> online by the Microsoft Kinect SDK v1 tracker at acquisition time (Munaro et
> al., 2014), not manual annotations — so masked-depth inputs correspond to
> what the sensor middleware provides at runtime; for RGB no such runtime mask
> exists, so masked-RGB rows describe an RGB-D system (see the rgbseg control)."

Evidence PDFs/text are archived in the session scratchpad and the Wayback URLs
are in the agent report quoted in the paper-writing notes; the chapter PDF and
ICRA 2014 PDFs are the citable artifacts.

### 14.3 The second corpus (external validity, axis 2) — TVRID, with the IAS-Lab caveat

**The scientifically ideal corpus is gone from the public web.** IAS-Lab
RGBD-ID (same group as BIWI; 11 people; Training + TestingA *different
clothes* + TestingB *different room, same clothes*; BIWI-family per-frame
files with a NiTE user map) would have supplied a true second clothing rung —
but the origin (`robotics.dei.unipd.it/reid/...`) 404s everywhere, the Wayback
Machine never captured the `.rar` payloads (CDX-verified), and no mirror
exists on Kaggle / HF / Zenodo / Academic Torrents / GitHub / Baidu. Recovered
dead links, for the record and for an author request:
`https://robotics.dei.unipd.it/reid/dataset/iaslab_rgbd-id/{Training,TestingA,TestingB}.rar`.
**ACTION FOR THE AUTHOR: e-mail Stefano Ghidoni / Emanuele Menegatti (still
listed at IAS-Lab, robotics.dei.unipd.it/team) and ask for the three rar
files** (license CC BY-NC-SA 3.0, © Munaro 2014). Two honesty notes if it
arrives: no source says TestingA was a different DAY (only different clothes —
do not claim "day"); and its frames were pre-filtered to all-joints-tracked,
which changes the pose distribution relative to BIWI. Every other classic
fallback is dead or gated: TUM-GAID officially withdrawn, DPI-T unrecoverable
(host is a domain-parking page; payloads never archived), RobotPKU behind a
Google-Drive sign-in, KinectREID/PAVIS pages 404, NTU RGB+D 120 needs a
signed agreement and has undocumented subject×setup day semantics. **Also
record for the paper's data-availability statement: BIWI RGBD-ID's own
official source is equally dead** — our copy cannot currently be re-downloaded
publicly.

**Nearline inventory, checked 2026-08-31 — no rescue there either.** The author
swept `~/nearline/def-czarnuch/chenzz/rawdata/` for candidates:
`ntu_rgbd/` is an EMPTY directory (created 2024-04-14 — an aborted/never-run
download; if a ROSE Lab agreement from that attempt still exists, NTU RGB+D
masked depth remains the strongest later addition for a true cross-day rung);
`HOWS/` is HOWS-CL-25, a household-OBJECTS continual-learning set, unrelated;
`leo-data/` (236 MB) is a two-set raw Kinect v2 per-stream export of the
in-house identity `leo` — color/depth/time for both sets plus `bodyIndex` (the
sensor user map) and `body` (skeletons) for set 1 only. So a sensor user map
DID exist for at least one in-house capture, but at a single identity it
cannot support any ladder rung, and the in-house corpus stays mask-less and
R0/R1-only as documented in §11.1. `rgbd_people_unihall` is the mensa-family
RGB-D People data, already excluded (§2.11: annotation tracks, not verified
identities). Everything else in rawdata was already inventoried in §7.

**The corpus that is actually obtainable — and now in wave 21 — is TVRID**
(ICPR 2026 top-view RGB-D re-ID competition data; Zenodo
DOI 10.5281/zenodo.20070280, CC-BY-4.0, open, no registration; ~15 GiB
`original.zip` + a 9 KB labels zip, md5s in `submit_paper2_final.sh`).
Verified by remote inspection of the zip central directory and the full labels
file (2026-08-31), correcting two gaps in the public docs:

- `original.zip` holds **raw 640×480 frames for ALL 88 identities** — 62 under
  `train/<person>/<cam>/<passage>/` (de-anonymised paths) and 26 under
  `test_public/<hash>/`, with `TVRID_labels/test_secret_map.csv` mapping every
  hash to (person, camera, passage). The competition's own README documents
  only the cropped "extracted" set; the raw tree above is measured, not
  documented.
- Depth is **16-bit grayscale PNG** (verified by decoding a member's header
  remotely); 4 RealSense D455 cameras (`flat/upward/downward/upsideDown`),
  2 passages per (person, camera), tracklets of ~25–65 frames at 15 fps,
  captured 2024-10-22 (train) / 2024-10-24 (test-public).

**What the ladder means on TVRID — the semantics travel with every number:**
`hiride_tvrid_prep.py` maps passage1 → `Training` and passage2 →
`Testing/Walking`, one tracklet = one recording (`group = seq|person|cam`), 88
classes, chance 1.14 %. Then:

| rung (BIWI name) | TVRID semantics |
|---|---|
| R0 | frame-random over passage1 — the leaky policy, as everywhere |
| R1 g0 / g5 | contiguous block within a ~40-frame tracklet; guard 5 ≈ 0.33 s (tracklets cannot hold BIWI's guard 150), `--ref-guard 5` |
| "R4" | **CROSS-PASSAGE**: passage1 → passage2, same day, same clothes, same cameras, minutes apart — an R3-analogue, NOT a session/clothing change |

So TVRID replicates **C1** (the protocol collapse) on a third sensor
technology (D455 stereo-IR, after Kinect v1 structured light and Azure Kinect
ToF) and a third viewpoint family (top/oblique), and adds a recording-disjoint
rung the in-house corpus could not support. **It does NOT test the clothing
axis** — that remains BIWI-only unless the IAS-Lab e-mail succeeds, and the
paper must say so (the §3 option-1/option-3 hybrid: C1 replicated on three
corpora; C3's operating point stays BIWI's). Boundary note: TVRID is paper 3's
*kind* of dataset (a re-ID competition); paper 2 uses it strictly as
closed-set classification for the ladder — no CMC/mAP, no open-set protocol,
and the competition itself is cited under §3's "mature subfield" point as
before. Trainer detail: the cross rung needs `--cross-val-guard 5` (a
construction detail like `--ref-guard`, constant per runs dir, deliberately
not a cell axis), and everything runs `--eligibility all --condition full`
(no masks, no cues — ladder only, mechanism suite stays BIWI-only).

### 14.4 Paper-3 handoff synced

`PAPER_HANDOFF.md` now opens with a dated correction block and carries inline
corrections at §0, §2, §4.7, §4.8, §5, §7, §8 and a new blocking item in §10:
the FOV-clipping diagnosis is withdrawn (with the replacement framing), the
§4.7 anthropometry is flagged for re-derivation (its "heights" are 2.0–2.2 m —
the room), and the 600 mm-slab training-path check is spelled out with the
cheap verification recipe (dump 20 preprocessed crops from `siamese.py`'s own
loader, overlay the userMap). Original text is kept struck through as record.
Paper 3 is unsubmitted, so nothing public needs correcting.

### 14.5 Open after this batch

1. Read `collect_final.sh`'s output; the analysis job prints every number the
   manuscript needs, regenerated. Anything still `PENDING` at read time will be
   in the job-state table it prints first.
2. The external-validity decision is now an EXECUTION, not a decision: if the
   second corpus's ladder reproduces the R0→R1(→R4) collapse, §3's option 1 is
   closed and the paper says so; if the corpus fails to prep (format surprises),
   fall back to §3 option 3 wording — the submit script's prep job fails loudly
   and everything else still lands.
3. Draft the manuscript per §11.3 and the venue section, with §14.2's caption
   sentence on every mechanism table.
4. Wave 19's verdict decides one sentence: feature fusion either reaches toward
   the ~27 % oracle or completes the negative arc (§13.10 → §13.17 → wave 19).
5. Paper 3's author must run the §14.4 verification before that paper is
   drafted.

### 14.6 RESULTS of the final batch — collected 2026-09-06 (ran 2026-08-31)

Every job completed (wave 19: 60/60, wave 20: 30/30, wave 21: 46/46, wave 16:
38/38, rgbseg, latency, signal-fair through R4, analysis). Retag audit clean:
744 run files, nothing to rename. Artifacts: `$SCRATCH/hiride2/results/`
(regenerated `stats_final.json`, `report.md`, `tables.tex`, figs 1–6 on the
cluster; figs 7–8 rendered on the laptop from the same JSONs); a laptop copy
sits in `/Volumes/Workspace/study/hiride2-results/` with `collect_final_out.txt`.
Every number below is copied from those artifacts; where it differs from an
earlier section, THIS section wins.

**Verdict 1 — feature-level fusion does not move the number (wave 19), and
that closes the arc.** Paired on seed, best recipe, `--aux metric` vs `none`:
R4 person_centred +0.18, scale_removed +1.39, sil_scaled +2.65 pp; R3 +0.24,
−0.89, +0.66 (seed sd 1–4 pp) — every difference inside seed variance. Three
ways of handing the network the metric information it lacks — score-level
fusion (§13.10), the distance term (§13.17), the 12 scalars at the head (wave
19) — and none realises the oracle headroom, which the regenerated fusion table
still measures at either−metric +7.7 / +9.0 / +8.3 pp with intervals clear of
zero. Paper sentence: the complementarity is real, the headroom is real, and no
learned or fixed combination tried here captures it at n = 28.

**Verdict 2 — at the operating point, fusion vs metric is NOT resolvable;
fusion vs the CNN is.** Gated (52.0 % of test frames retained), W = 25, 103
decisions: CNN 28.16 % [14.8, 43.0], metric 43.30 % [30.3, 56.1], fusion
46.99 % [32.9, 61.4]. Paired, subject-clustered: **geo−metric +3.69 pp
[−13.78, +20.39]**; cnn−metric −15.15 [−31.48, +1.34]; **geo−cnn +18.83
[+9.01, +29.39]**. Ungated (211 decisions): 24.08 / 30.14 / 37.25; geo−metric
+7.11 [−4.68, +18.53]; geo−cnn +13.18 [+6.08, +21.25]. Top-k at W = 25, gated:
fusion **47.0 / 81.4 / 87.8 %** (top-1/3/5), metric 43.3 / 66.8 / 77.5 — "the
right person is in a three-person shortlist four times in five". Per-subject
decision accuracy (fusion, gated): 3 of 28 never identified, 3 of 28 always,
median 40 %, sorted `0 0 0 5 7 8 24 30 33 33 33 35 37 40 40 47 55 60 69 73 80
88 93 93 93 100 100 100` — identifiability is a property of the individual.
Answer-when-sure (fusion): threshold 0.80 keeps 51 % of decisions at 61.5 %;
0.90 keeps 36 % at 65.8 %.

**THE OPERATING POINT MOVED, AND WHY — a process finding with a fix.** §0 and
§13.12 quoted CNN 32.62 / fusion 49.90 at W = 25. Wave 19's `--aux none`
partners RE-TRAINED the five `R4 scale_removed stripe/aug8/tf10` seeds, and
"idempotent by filename" is not idempotent by VALUE: fresh GPU draws replaced
them (CNN@W25 32.62 → 28.16, fusion 49.90 → 46.99; metric unchanged — the RF
is deterministic). Same cell definition; seed nondeterminism on 103 decisions
(binomial SE ≈ 4.9 pp). The same thing had already happened silently on
08-21: wave 17's `--aux none` partners replaced seeds 0–2 of the gap-head
`person / person_centred / scale_removed / sil_scaled` cells, and wave 16
replaced gap `scale_removed` / `interior_only`. Consequences, all regenerated:
- §8.2's R4 gap row now reads person 9.22, person_centred 11.29, scale_removed
  13.62, sil_scaled 12.97 (was 7.87 / 11.92 / 12.45 / 14.59); R1 g150
  scale_removed 43.06 (was 47.62), interior_only 38.22 (was 40.92).
- **No R4 condition-vs-full contrast now clears zero**: sil_scaled +6.27 pp
  [−1.04, +13.59], scale_removed +6.92 [−0.88, +14.80], interior_only +4.97
  [−2.20, +12.35]. §8.3 / §13.11's "the only R4 contrast whose interval
  excludes zero" is **WITHDRAWN**. The paper's claim that framing-normalised
  outline is what survives rests on the ORDERING across many cells and rungs —
  which is exactly what §13.11 item 2 said it must rest on.
- The Z-precision axis is unchanged in substance (its 16-bit anchor is the gap
  scale_removed cell, now 13.62; 8/4/3/2 bits 12.45 / 13.02 / 11.22 / 12.17;
  1 bit 9.51): 2 bits ≈ 16 bits still holds.
- FIX: `hiride_train.py --skip-existing` (exit 0 when the exact cell already
  has a result). Every future top-up passes it; only a deliberate replacement
  omits it. The paper quotes ONLY the 2026-08-31 regenerated artifacts.

**Verdict 3 — RGB loses nothing when it segments for itself (wave 20; §13.15
closed as a measurement).** DeepLabV3-ResNet50 person masks from the RGB shards
alone: median IoU against the userMap 0.757 (Training), 0.716 (Still), 0.744
(Walking), empty on 1.1 % of frames. Paired on seed, userMap minus rgbseg: R4
person −1.66, person_centred −4.01, scale_removed −2.87 pp; R3 +2.37, −1.21,
−0.71 (sd 2–6) — the RGB-derived mask scores the same or slightly HIGHER (R4
scale_removed 20.60 % [7.85, 34.92] vs 17.72). So the masked-RGB rows describe
an RGB-only system as well as an RGB-D one. Caption sentence: "segmenting the
person from RGB alone with a standard pretrained segmenter (median IoU 0.74
against the sensor map) changes the masked-RGB numbers by −1.7 to +4.0 pp,
within seed variance."

**Verdict 4 — the collapse replicates on TVRID (wave 21): 88 identities,
chance 1.14 %, majority ~2 %.** Depth: R0 62.56 % [57.1, 67.9] → R1 g0 13.51
[9.3, 18.0] → R1 g5 8.42 [5.3, 11.9] → cross-passage 6.83 [4.5, 9.6]; RGB
92.92 → 29.46 → 21.57 → 32.08 [26.7, 37.6]; permutation nulls 1.98 / 1.69.
Three corpora, three sensor technologies (Kinect v1 structured light, Azure
Kinect ToF, RealSense D455 stereo-IR), three viewpoint regimes: frame-random
hold-out overstates block-held-out accuracy by 5–9× in every one — C1
generalises. RGB's advantage: +30.4 pp at R0, +13–16 at R1, **+25.2 at
cross-passage** — clothes did not change between passages, so the clothing cue
survives, consistent with §13.9. Depth at cross-passage is 6× chance on ~40-
frame top-view tracklets — weak recording-disjoint transfer, as at BIWI R3.
The semantics caveat travels with every TVRID number: its "R4" is
cross-passage, not cross-session.

**Verdict 5 — table fill-ins.** Metric-floor subject-cluster CIs (n = 3
seeds, --boot 20000): R4 19.04 % [14.00, 24.40]; full-body-test 28.06
[21.29, 34.66]; metric+shape full-body-test 32.06 [24.38, 39.58]; R3 15.56
[9.97, 22.42]; R1 67.97 [59.31, 76.13]; R0 92.11 [90.44, 93.63] — every metric
cell's lower bound clears the majority rate. Cohort curve with the retrained
fusion column, **12 draws (re-run 2026-09-06, final)**: metric@W 83.85 / 70.31 /
63.00 / 56.86 / 50.08 / 43.30 at K = 4 / 7 / 10 / 14 / 21 / 28 (×chance 3.1 →
13.0); draw spread at K = 4 **58.2 pp** (§13.18's finding reproduced), 26.8 at
K = 7, 20.6 at K = 21. The approximated fusion overstated K = 7 by **18.6 pp**
(72.64 vs retrained 54.03), K = 14 by 0.3 (59.88 vs 59.57), K = 21 by 4.0
(53.90 vs 49.93); the honest fusion curve is **54.0 / 59.6 / 49.9 / 46.4** at
K = 7 / 14 / 21 / 28, and at K = 7 retrained fusion (54.0) sits BELOW metric
alone (70.3) — "fusion is not always better" stands, more strongly than before.
Label the K = 4 and K = 10 fusion points as approximated upper bounds (no
retrained cells there). Latency (H100 MIG 1g.10gb, mixed fp16): AlexNet-gap
3,735,292 params at 1 channel vs 3,758,524 at 3 (0.62 %), 691 vs 562 fps at
batch 32; a 2023-style Flatten→Dense(4096)×2 head is 72.0 M params at EITHER
channel count — the input format is irrelevant to model size, the head was the
size. Signal-fair (`--per-class 400`) completed through R4 at the 6 h wall.
Dropcorr: the archived `inhouse_probe.json` stores
`far_ddepth_median = None` for every label, so `hiride_dropcorr.py` now measures
the near-duplicate ratio straight from the in-house shard (`--prep-inhouse`).
Measured 2026-09-06 (adjacent / random-pair median |Δdepth|, mm → ratio): leo
45.1/163.0 → **0.277**; bear 53.6/155.9 → 0.344; stephen 187.1/393.6 → 0.475;
ranyi 0.565; lirunze 0.569; xiaoyu 0.641; man2 0.757; lady2 0.835; man1 0.849;
lady1 **0.892**. BIWI aggregate reference: ratio 0.38, mean per-subject R0→R1
drop +38.2 pp over 50 subjects. **The per-identity prediction is REFUTED, for a legible reason
(2026-09-06).** Predicted: NEGATIVE correlation (less duplication → smaller
R0→R1 drop). Measured over the 10 in-house identities, per-subject accuracy
from the stored predictions (5 seeds/cell): **Spearman ρ = +0.64 (depth),
+0.78 (RGB)** — the wrong sign, and strongly so. The rows say why:

| identity (room) | ratio | depth R0 → R1 | rgb R0 → R1 |
|---|---|---|---|
| leo (alone in leo-recording) | 0.28 | 100 → 100 | 100 → 100 |
| bear / ranyi / lirunze (mycapture) | 0.34–0.57 | 97–100 → 100 | 100 → 100 |
| xiaoyu (mycapture) | 0.64 | 91.8 → **0.0** | 100 → 77.8 |
| stephen (stair-dk) | 0.48 | 92.5 → 89.9 | 99.2 → 99.6 |
| man2 / lady2 / man1 / lady1 (stair-dk) | 0.76–0.89 | 93/43/81/99 → 80/13/20/72 | 100/98/99/100 → 9/0/6/96 |

The drop is governed by the ROOM–IDENTITY CONFOUND (§2.12, §11.1), not by
duplication: an identity the room alone identifies never drops (leo, and the
mycapture group at these block boundaries), the five-person stairwell room
drops by 13–98 pp because within-room discrimination is required and its
recordings are short, and the near-duplicate ratio is itself a room property
(Azure Kinect speckle in the stairwell). Ratio and drop are both proxies for
"which room", so ten points in three rooms cannot test the leak mechanism.
Write it as tested-and-unsupported in the negative-results section — and
as a quantitative confirmation of the room-oracle finding (§11.1, 55.6 %
frame / 30.0 % per-subject): identification on this corpus is largely
identification of the room. The cross-corpus AGGREGATE remains what it was —
suggestive, three points now (BIWI ratio 0.38 / drop 38.2 pp; in-house
mixture / 12.9–22.3 pp; TVRID depth R0→R1 g0 49.1 pp, ratio not measured —
`shard_ratios()` runs on the TVRID prep unchanged if a third point is ever
wanted). Do not present a correlation from it.

**Follow-ups (one short CPU session, minutes):**
```bash
python hiride_cohort.py --prep $SCRATCH/hiride2/prep --runs $SCRATCH/hiride2/runs \
    --arch alexnet/stripe/aug8/tf10 --condition scale_removed --full-body --draws 12 \
    --out $SCRATCH/hiride2/results
python hiride_dropcorr.py --runs $SCRATCH/hiride2/runs_inhouse \
    --prep-inhouse $SCRATCH/hiride2/prep_inhouse --biwi-runs $SCRATCH/hiride2/runs \
    --out $SCRATCH/hiride2/results
```
then re-render fig 8 from the 12-draw `cohort.json` and archive off scratch
(`results/` + a runs tarball + the commit SHA into `ARCHIVE_MANIFEST.txt`).
**DONE 2026-09-06**: cohort at 12 draws written; ratios measured; archive at
`~/projects/def-czarnuch/chenzz/hiride2/` now holds `results/`,
`runs_20260906.tar.gz` (240 MB: runs + runs_inhouse + runs_tvrid) and
`datasets/tvrid/` (the 15 GiB Zenodo zip + labels, kept because public corpora
disappear — §14.3), with the SHA line in `ARCHIVE_MANIFEST.txt`. Remaining:
the dropcorr correlation re-run (seconds) and fig 8 from the 12-draw JSON.
After that the campaign is closed; what remains is the manuscript (§11.3).

### 14.7 Literature audit — state saved 2026-09-06 (session handed to Opus 5)

Before the rewrite the author asked for a full online audit that the contributions are
journal-level. Five adversarial audits were launched; the session had to be stopped
mid-way. **Everything is saved in `paper2_lit_audit/` (this repo: briefs, the two
COMPLETE reports, partial notes with every source visited, README_HANDOFF.md with
resume instructions) and, for the bulky raw material, in
`/Volumes/Workspace/study/hiride2-results/lit-audit/` (transcripts/, extracts/ with the
fetched PDFs).** Completed: C2 attribution audit (survives, narrowed — background
ablations and "depth is clothing-invariant" are prior art; the inpainted exact
complement in depth along the ladder, the 16→1-bit Z-precision axis, and the
person-borne RGB loss remain ours; "outline not 3D shape" must be scoped, LidarGait
2023 contradicts it at fixed encoder) and the venue-fit audit (PoPETs best fit; T-BIOM
second; TOPS excludes biometrics; IEEE T-Privacy not yet assessed). Newest instance
of the rebutted claim: Delécluse et al. arXiv:2606.23230 (June 2026), depth-only
transformer 60.7 % rank-1 on BIWI, "inherently preserves privacy". Next: relaunch
audits 01/03/04/05, then write the ESSENCE for the author's approval, then rewrite.

### 14.8 Session 2026-09-09 — audit complete, essence, decisions, the standard-protocol rung, a table bug

Resumed under Fable 5.1 from the app conversation "Experiment review and paper revisions"
(its last message was the switch to Opus 5). Everything the 09-06 session saved was
relaunched as self-contained agents (no sub-delegation; ~60 tool calls each; extracts
reused) plus a primary-text deep-read of MultiGait and Delécluse, then one adversarial
"refute every surviving claim" pass per contribution. All reports are in
`paper2_lit_audit/` (README_HANDOFF.md carries the status table); the bulk extracts and
agent transcripts stay in `hiride2-results/lit-audit/`.

**Facts that change the paper (each verified in a primary text):**
- MultiGait (arXiv:2609.01036): its "depth" result is a size-normalised binary silhouette
  from empty-room subtraction — it never evaluates depth values; its single-session split
  is per whole walk (≈ our R3), so it has no frame-random rung; numbers are 100 → 65–77 %
  (GaitBase) with probes ≤ 64 people against a 199-identity gallery; it calls cross-session
  generalisation an open gap; it says sensing technology "has little impact" once
  silhouettes exist (our thesis, corroborated). Nothing in it touches the ladder, the
  attribution suite, the bit-depth axis, the operating point or the negative results.
- TUM-GAID (Hofmann et al., JVCIR 2014, Table 6) published depth same-session vs
  three-months-later numbers in 2014 (depth-GEI 96.8 → 28 %, DGHEI 99.0 → 50 %); Patruno
  et al. (PR 2019) published a frame-level 97.84 % on BIWI. So: "MultiGait supplies the
  only endpoints" and "the depth field never saw its inflated number" are FALSE — say the
  R0 number was never placed beside the cross-day number on one pipeline.
- Prior depth-only cross-session numbers on the SAME 28 BIWI probe people: Munaro 2014
  21–32 % single / 42.9 % multi; Wu 2017 24.47 % Walking / 30.52 % Still; Karianakis 2018
  25.4 % single / 50.0 % multi; Haque 2016 30.1 % single / 45.3 % multi (50-class softmax,
  chance 2 %). Our single-frame CNN (6.7 %) and metric features (19 %) sit BELOW that band;
  the gated 2.5-s operating point (43–47 %) sits INSIDE it. The paper must show this itself
  and explain the gap mechanistically (full frame carrying the room; matched n_train; one
  training recording; a 2.5-s budget instead of whole sequences) — hence wave 22.
- RealGait (Zhang et al., arXiv:2201.04806 §V-E3) swept pixel-intensity precision from the
  binary silhouette to 8-bit grey at fixed model for RGB gait → our axis is "depth-VALUE
  precision", cite it. Rueda-Toicen et al. 2026 use inpainted background-only as a leakage
  ratio for wildlife re-ID → "inpaint the subject out" is not new in any modality; the
  own-plate exact complement, depth, and ladder resolution remain ours.
- Metric anthropometry from consumer depth is 2012–2018 practice (Barbosa 2012 cross-day,
  height most informative; Munaro 2014; Andersson & Araujo 2015; Paolanti 2018 skeleton-free
  top-view; John 2013 height beats colour) — REFUTED as a mechanism discovery. What
  survives: unprojected frontal depth through the sensor mask, no skeleton, in mm, with a
  drift model, beating THE CNNs WE TRAIN (never "every CNN").
- Karianakis 2018 ablated learned per-frame weighting on BIWI cross-session (RTA 50.0 vs
  uniform 45.7) → our gate is "the first explicit, mechanism-derived full-body gate with
  quantified clipping prevalence (74 %) and metric drift (89.5 mm/m)", not the first sign
  that frame selection matters. Rao et al. TPAMI 2022 sweep skeleton sequence length on
  BIWI → "no BIWI work reports DEPTH-IMAGE accuracy against a wall-clock budget".
- "Gait is untestable on BIWI" contradicts Haque 2016 Table 3 (GEI 21.4 %, GEV 25.7 %
  multi-shot on whole sequences). Write: gait cycles could not be segmented under OUR
  protocol (single 2.5-s probes, 74 % of frames clipped).
- Mucha & Kampel 2022 already ran a depth-specific spatial-resolution degradation test
  (faces: FR survives to 40 % scale, fails below 10 %) and catalogued contradictory
  depth-privacy publications; the processing-based reading of GDPR Art. 4(14) is settled
  scholarship (Jasserand 2016; Kindt 2018; Bygrave & Tosoni 2020). Cite all; our additions
  are the value-precision and masking controls, the 16-deployment catalogue with two
  same-institution contradictions, and the application of the instruments to depth body
  sensing. "No regulator text mentions thermal/3-D" is false (CNIL 2020 thermal-camera
  guidance; WP193 3-D anti-spoofing) — the survivable sentence is "none addresses depth or
  3-D BODY sensing as a modality, and none declares any sensor non-identifying".
- Delécluse et al. is IEEE FG 2025 (DOI 10.1109/FG61629.2025.11099215), arXiv June 2026;
  its BIWI query/gallery pairing is unspecified and 60.7 % = 17/28. Georgiev 2022 has 470
  users (audit 06 said 515). TVRID: the competition paper says 86 identities, Zenodo 88 —
  check the labels before quoting a count. Mucha & Kampel's "BIWI" is Fanelli's head-pose
  set, not BIWI RGBD-ID.

**Venue (04c):** PoPETs first — the only venue with the exact methodological precedent
(Hanisch 2024), an audit genre, a 12-page cap on the body only, an artifact track, no fee;
Issue 3 deadline 30 Nov 2026 (notification 1 Feb 2027), Issue 4 28 Feb 2027. T-BIOM
fallback. IEEE Transactions on Privacy fifth: zero biometric/vision/sensing papers among
its 24 research articles, DP/FL/crypto reviewer pool, not in DOAJ. Move out of
`submissions-IEEE-on-Privacy/`, drop `ieeetj.cls`, build on acmart sigconf.

**Author's decisions (2026-09-09):** (1) IEEE Transactions on Privacy REJECTED the 2023
paper → PoPETs. (2) Commensurability cell approved: "fix the code and we can easily run
it" → wave 22. (3) Keep the HI-RIDE name where it fits. (4) In-house corpus: all
participants consented. (5) IAS-Lab: no response → TVRID closes external validity; the
clothing axis stays BIWI-only.

**Code (commit 2ffce28):**
- `hiride_data.py`: policies `R4_standard_walking` / `R4_standard_still` — `_policy_cross(...,
  train_all_subjects=True)`: EVERY Training recording trains (50 classes, chance 2.00 %),
  the 28 shared subjects' Walking / Still frames test. Walking test frames are
  byte-identical to R4_cross_session's; R4's training rows are a subset. Verified on a
  synthetic manifest; `test_hiride_splits.py` §8 checks it on the real tree.
- `hiride_train.py`: `tracklet_scores()` — one decision per test recording from the mean
  posterior (the field's "multi-shot" number), recorded on EVERY cell as `tracklet_acc`,
  `tracklet_n`, `tracklet_per_subject`.
- `make_runs.py --wave 22`: 2 policies × {full, person, scale_removed gap, scale_removed
  stripe/aug8/tf10, rgb scale_removed stripe/aug8/tf10} × 5 seeds = 50 cells, every line
  `--skip-existing`. `submit_wave22.sh` submits the array at %8 and an afterany CPU
  analysis job (floors under the new rungs, stats_final.json, tables.tex/report.md);
  `collect_wave22.sh` reads it back. Budget stated: ~4–10 min per cell (training pool 1.8×
  R4's), ~4–8 GPU-hours.
- `hiride_metric_floor.py` LADDER and `hiride_floor.py` loops include the new rungs.
- **`hiride_report.py` BUG, fixed:** it keyed cells on (policy, modality, arch, condition,
  bits) only, so stripe-head, augmented, tracklet-fused and flatten-head runs were averaged
  into the gap-head rows of Tables 2–4. The 2026-08-31 `tables.tex` shows R4 depth
  scale_removed 18.12 ± 7.45 (all recipes) where the gap cell is 13.62 (5 seeds),
  person_centred 16.07 vs 11.29, and the Z-axis 16-bit anchor 18.12 vs 13.62. §14.6's
  numbers (from stats_final.json, which keys correctly) were right; the LaTeX tables were
  not. Now keyed through `hiride_keys`; tables A–C take the default recipe; new table D =
  the standard protocol beside R4, single- and multi-shot, recipe named per row. **Quote
  no mechanism or bit-depth number from the 08-31 tables.tex; regenerate.**

**Next:** author pushes and runs `bash submit_wave22.sh` on Nibi; then the manuscript on
the PoPETs template per ESSENCE.md and §11.3, with the `08_refute_*` safe wordings as the
ceiling for every novelty sentence.

### 14.9 Session 2026-09-09 (cont.) — the twelve features documented; "why the CNN failed" put to the record

Author's questions after the reframe ("what carries discriminative information", two sides
converging): (1) what are the metric features and why those; (2) why did the CNN — good at
RGB — not find them. One features report, three independent theory lenses and one hostile
check per lens, all in `paper2_lit_audit/09_*.md`. Read the three `09_cnn_failure_refute_*`
before quoting any mechanism: the skeptics overturned the comfortable story.

**Features (`09_metric_features.md`).** The 12 `BASE_METRIC` columns, definitions, units,
error model and lineage are documented there. Two disclosures it forces:
- **The published features were NOT computed in a gravity-aligned frame.** §12.3 already
  recorded it and §13.14 then contradicted it: `_groundCoeff.txt` parsed on 130/28,037
  frames (same `sibling()` timestamp bug as `_skel.txt`, §13.16), so `h` is the camera's
  −Y. Unprojection still cancels translation and standing distance; camera PITCH does not
  cancel — a height-axis scale error, consistent with §13.13's suspected "third defect".
  Write "camera-frame millimetres" unless the plane is recovered and every metric number
  re-run. One-line check of the `ground` column mean on Nibi (≈0.005 expected).
- `w_XX` bands with ≤30 pixels are written as 0.0 and read by the RF as a measurement;
  disclose, fix only with a full recompute. Parameter count: `latency.json` gives
  alexnet/gap 3,735,292, stripe 3,778,300, convnext_tiny 27,838,588, 2023 head 72,008,444;
  §13.17's "~23M" matches none — derive for the quoted recipe before print.

**THE FINDING THAT REFRAMES "WHY THE CNN FAILED" (all three skeptics, from stored JSONs).**
For the quoted recipe (`alexnet/stripe/aug8/tf10`, `scale_removed`) the CNN and the
12-feature RF are at **single-frame parity on the same 5,642 R4 frames: 18.36 vs 18.83 %**
(`sequence_ungated_best.json`), and at ungated whole tracklet 25.00 vs 26.43. The CNN is
MORE robust on clipped frames (≈14.9 vs 8–9 %, back-solved) and 7 pp behind on whole
bodies (21.6 vs 28.9). The whole headline gap (28.2 vs 43.3 at gated W=25) is therefore
produced by (i) the gate — which removes exactly the frames where a MEASUREMENT is invalid
and where the CNN happened to be the more robust system — and (ii) integration under the
gate (+21.9 pp RF vs +7.7 CNN at whole tracklet). There is no single-frame
representational ceiling to explain; the gap-head deficit (13.62 vs 19.04) was closed by
the stripe head + ±8 px augmentation under the SAME data, split, loss and stopping rule.
Also: the R3 > R4 contrast holds only for room-carrying inputs; on every person-only
condition R3 ≈ R4 (person 8.65/9.22, centred 9.08/11.29, scale_removed 13.76/13.62, RF
15.56/19.04) — "session shift beats data quantity" is a ROOM statement. Consequence for
the reframed paper: the two sides literally converge at the frame level (outline ≈
millimetres in accuracy); the measurements pull ahead only under measurement discipline
— refusing invalid frames and integrating — which is the operational content of
"explainable".

**Verdicts on the proposed mechanisms (SUPPORTED / CONTRADICTED / UNTESTED as an
EXPLANATION of the deficit, not as a description of the code):**
- "The conv stack cannot form (u−cx)·z/f and gets no gradient to" — CONTRADICTED: §13.17
  (`--aux dist`) and wave 19 (`--aux metric`) handed it the factor and the product; nothing
  moved. The network does not USE size; that is different from cannot compute it.
- "`scale_removed` deletes size; clipping remaps rows" — CONTRADICTED as explanation: the
  CNN is the LESS clipping-sensitive system; the full_body-trained cell (0.20) shows
  removing the framing shift from training does not help.
- "GAP discards arrangement" — SUPPORTED only as an R1 description and CONFOUNDED: aug8 with
  the GAP head kept lifts R1 scale_removed 0.43 → 0.64, matching the head change.
- "2 bits ≈ 16 bits ⇒ reads the outline" — SUPPORTED, bounded: the axis limits the
  interior's contribution to ≲3–4 pp (2-bit sd 0.05; 3-bit dips 2.4 pp), not zero.
- "Shortcut learning / gradient starvation" — CONTRADICTED in strong form: at R1 the
  normalised CNN equals the RF (66.9–69.7 vs 67.97); at R4 single-frame parity.
- "Within-session early stopping selects the wrong epoch" — UNTESTED (never measured;
  wave-4 ConvNeXt cells carry `test_curve` → bound it: max(test_curve) − test_curve[best_epoch]).
- "Aux branch starved" — UNTESTED; cheapest test: 12-input MLP under the CNN's own regime
  on the laptop (CPU minutes). Near 19 % ⇒ input is the regime; far below ⇒ the regime hurts.
- "Memorisation; sessions not frames" — CONTRADICTED as stated (wave 18 cohort effect; the
  frames clause is what wave 22 tests directly).
- "Metric errors decorrelate, CNN's are systematic" — SUPPORTED for the gap head (18.40 →
  20.71); only PARTLY for the best recipe (+9.8 vs +25.4 pp); "same wrong identity per
  clip" UNTESTED; **veto artefact UNTESTED**: posteriors stored float16, product-rule
  aggregation (`agg="geo"`, log(1e-12) floor) — a zeroed true-class frame can veto a
  window; applies to the RF too. Re-aggregate with the arithmetic mean BEFORE writing
  "systematic". Ungated "peak and fall" is inside decision-count noise (211/41 decisions).
- "Both fail together on corrupted frames ⇒ small oracle" — CONTRADICTED as causal: mild
  positive dependence is measured (either 1.5–3 pp below a+b−ab), but oracle − metric is
  bounded by P(CNN right); the clipped-frame attribution is UNTESTED (add `--full-body` to
  `hiride_fuse.py` and stratify).
- Menagerie (6 metric goats / 4 sheep; fusion 3/3; five goats move under fusion) —
  SUPPORTED as description; labels rest on 3–7 windows per subject; causes in mm UNTESTED.
- Explainability, operationally defined (inputs re-measurable lengths; refusals stated
  geometric conditions; failures assignable in the same units) — SUPPORTED with the
  camera-frame correction; per-decision attribution not yet computed ("can be given").
- Field's networks differ in representation/data (Haque 4-D voxels; Karianakis crop +
  transfer + RTA; LidarGait 1,050 ids) — SUPPORTED; wave 22 is the only planned run that
  touches it.

**Checks, ranked by cost (all but the last two need only stored arrays):** `ground` mean;
arithmetic-mean re-aggregation of stored posteriors (veto); within-window vote
consistency / entropy / persistence CNN vs RF; `best_epoch` table + wave-4 `test_curve`
oracle bound; both-wrong enrichment for `bot_clip` / distance band; 12-input MLP under the
CNN regime; per-goat cause in mm + nearest-neighbour explanations for the 103 decisions;
Adler relative-entropy per frame / per 2.5 s; RF on 13 floor + 12 metric; ConvNeXt on
`scale_removed` at R4 (5 GPU cells); HHA-style mm channels with a bit-depth control on the
height channel (5–10 GPU cells) — the decisive representation test.

**Manuscript ceiling sentences:** "With the best recipe the network and the twelve
measurements extract the same identity from a single frame (18.4 vs 18.8 %); the network
carries it in the outline (accuracy flat from 16 to 2 bits), the measurements in
millimetres. The measurements pull ahead only under measurement discipline: refusing
frames in which the body is clipped (+10 pp against +3 for the network, which is the more
robust of the two on clipped frames) and integrating over 2.5 s (+14 against +7), because
a measurement's error can be gated and averaged and a learned outline's cannot be shown
to." Do not write "the CNN failed", "cannot compute millimetres", "gradient starvation" or
"systematic errors" without the checks above.

### 14.10 Wave 22 collected 2026-09-11 — the field's protocol on our pipeline; ground plane settled

**Ground plane: `ground` column mean = 0.0046.** The published metric features used the
camera −Y axis as vertical on 99.5 % of frames (§12.3 was right, §13.14 wrong). Methods
must say "camera-frame millimetres: unprojection cancels translation and standing
distance; camera pitch is a residual". Recovering the plane means fixing `sibling()`
(§13.16) and re-running every metric number — not planned.

**Wave 22: 50/50 cells, analysis job clean, `tables.tex`/`report.md`/`stats_final.json`
regenerated through the corrected keying (Table D exists).** Standard protocol = train on
ALL 50 Training recordings (chance 2.00 %), test the 28 re-recorded subjects.

| single frame | Walking probe | Still probe | R4 (28-way) | published, same probe set |
|---|---|---|---|---|
| CNN gap head, scale_removed | 7.56 (3.8×) | 13.72 (6.9×) | 13.62 (3.8×) | — |
| CNN stripe/aug8/tf10, scale_removed | 14.34 ±2.9 (7.2×) | 23.92 ±2.3 (12×) | 18.36 (5.1×) | Karianakis CNN 25.4; Haque 3D-RAM 30.1 (gated frames) |
| CNN full frame | 3.80 | 2.42 | 6.70 | — (room at chance) |
| RGB stripe/aug8/tf10, scale_removed | 15.68 | 19.91 | 17.29 | Wu LOMO ~9 |
| 12 metric, RF | 14.58 [10.1, 19.4] (7.3×) | **35.48 [22.5, 49.0] (17.7×)** | 19.04 | Wu ED+SKL Walking 24.47, Still 30.52; Munaro PCM Still 32.5 |
| 12 metric, full-body frames | 22.16 [16.1, 28.3] | 35.57 | 28.06 | — |
| 13-scalar floor | 2.99 (null 2.43) | 5.15 (null 2.27) | 5.35 | — |

**Multi-shot (mean posterior over the whole recording, 28 decisions, `tracklet_acc`):** CNN
best recipe Walking **27.14 %**, Still 27.86; gap head 11.43 / 15.00; RGB 17.86 / 20.00.
Published multi-shot on the same probe set: Haque **plain 3D-CNN + average pooling 27.8 %**;
4D-RAM (recurrent attention over the sequence) 45.3; Karianakis CNN-LSTM + avg 45.7, RTA
50.0; Munaro PCM+skeleton 42.9. **Reading:** a per-frame CNN averaged over the recording
gives 27–28 % in both Haque 2016 and here; the 45–50 % figures come from sequence models
with ImageNet transfer and frame weighting/attention (and gated training frames). Our
explicit validity gate + twelve millimetre features do that job with a physical rule: gated
2.5-s metric 43.3 % (R4), gated whole-recording 50.7 % (R4, 28 decisions). The like-for-like
number under the 50-way protocol (gated metric multi-shot on Walking/Still) is the one
column still missing — `hiride_sequence.py --policy R4_standard_*` produces it (submitted
2026-09-11 as `.seq22.sh` → `sequence_R4_standard_{walking,still}_{gated,ungated}.json`).

**What the table settles.**
1. **Still vs Walking is the clipping mechanism in one row.** Same model, same day-and-
   clothes change: standing whole bodies (gate keeps 98 %) → CNN 23.9 / metric 35.5;
   walking (49 % of frames eligible, 52 % of those whole) → 14.3 / 14.6. On Still the twelve
   features EXCEED every hand-crafted number in the lineage.
2. **Our single-frame numbers are below the field's on the field's protocol (14 vs 25–30),
   and the gated metric single frame (22.2 [16.1, 28.3]) reaches their band** — their
   single-shot numbers were on gated frames (Karianakis removed boundary/far frames).
   Say this plainly; the mechanistic explanation is (i) no ImageNet transfer, (ii) ungated
   test frames, (iii) a 2-D crop rather than point clouds/body-index geometry.
3. **22 extra training identities did not lift the CNN's single-frame accuracy on the 28**
   (14.34 at 1/50 vs 18.36 at 1/28, ~1 seed-sd; in ×chance terms 7.2 vs 5.1). Consistent
   with "one recording per identity binds" (09_cnn_failure_refute_LEARNING D), not proof.
   Lens-3 P-B4: CNN tracklet − single-frame gain under the standard protocol = +12.8 pp
   (28 decisions, SE ≈ 8) vs +7.7 gated at R4.
4. **Depth > RGB on Still by 4.0 pp with seed sd 1.8** — rgb−depth negative in all five
   seeds; the first R4-type modality contrast in the campaign that is consistent seed by
   seed (Walking +1.3 ±4.6, inconsistent).
5. **The 13-scalar floor is at its null under the standard protocol** (2.99 vs null 2.43;
   5.15 vs 2.27): nothing in the box geometry transfers across a session even with 50
   training identities.

**Table D `x chance` compares 1/50 rows with 1/28 rows — that is the fair axis, not raw
accuracy.** The report's R4 rows carry no multi-shot value because the R4 cells predate
`tracklet_scores`; `sequence_gated_best.json` holds the R4 whole-tracklet numbers instead.

### 14.11 The field's protocol, aggregated — `sequence_R4_standard_*.json` (2026-09-11)

`hiride_sequence.py --policy R4_standard_{walking,still}`, best recipe, `scale_removed`,
12 metric columns, 50-way classifier, 28 probe people; gated = full-body frames only.

| Walking, gated | decisions | CNN | metric | fusion |
|---|---|---|---|---|
| 1 frame | 2,933 | 16.87 | 22.28 | 26.91 |
| 25 frames (2.5 s) | 103 | 22.14 [9.9, 36.2] | 33.79 [21.3, 47.0] | 42.33 [28.2, 57.6] |
| whole recording | 28 | 25.00 | **41.43** | **47.14** |

Paired at W = 25: fusion − metric +8.54 [−5.50, +23.30] (not resolvable); fusion − CNN
+20.19 [+10.17, +31.05]. Top-1/3/5 at W = 25: metric 33.8/54.6/71.5, fusion 42.3/71.5/80.6.
Per-subject (fusion): 3 of 28 never, 2 always.

| Walking, ungated | decisions | CNN | metric | fusion |
|---|---|---|---|---|
| 1 frame | 5,642 | 14.34 | 14.60 | 20.63 |
| 25 frames | 211 | 20.28 | 22.18 | 30.05 |
| whole recording | 28 | **23.57** | **23.57** | 34.29 |

| Still, gated (98 % of frames whole-body) | decisions | CNN | metric | fusion |
|---|---|---|---|---|
| 1 frame | 3,753 | 23.90 | 36.77 | 35.33 |
| 25 frames | 137 | 25.55 | 41.46 [25.1, 58.1] | 38.98 |
| whole recording | 28 | 25.71 | **43.57** | 39.29 |

Still, fusion − metric −2.48 [−17.89, +12.37]; CNN − metric −15.91 [−33.28, +0.57].
Ungated Still is within 2 pp of gated everywhere (the gate removes 2 % of frames).

**What this settles — the commensurability sentence the C3 audit demanded.**
1. **Published multi-shot on this probe set: Munaro 42.9, Haque 4D-RAM 45.3, Karianakis
   CNN-LSTM 45.7 / RTA 50.0 — and Haque's plain 3D-CNN + averaging 27.8.** Ours, same
   protocol, whole recording: per-frame CNN averaged **25.0** (≈ Haque's plain CNN);
   gate + twelve millimetre measurements averaged **41.4**; fusion **47.1** — inside the
   band that recurrent attention and LSTM frame-weighting reach. The published numbers
   also rest on 28 decisions (binomial SE ≈ 9 pp): no 5-pp difference in that literature
   is resolvable, and neither is ours; say so.
2. **Without the gate the CNN and the measurements are tied at every window (14.3/14.6 →
   23.6/23.6).** The twelve measurements' entire advantage over the network on Walking is
   the advantage of knowing which frames are invalid. With the gate: 41.4 vs 25.0.
3. **On whole standing bodies (Still) the measurements lead from the first frame (36.8 vs
   23.9) and the CNN gains nothing from integration (23.9 → 25.7):** standing frames are
   near-identical, so there is nothing to average; the measurements still gain 7 pp
   (segmentation jitter). Millimetres beat the outline by 13 pp per frame when the body
   is whole; when it is clipped they are tied — the outline's proportions partly survive
   clipping, an absolute stature does not (consistent with 09_cnn_failure_refute_
   REPRESENTATION: the CNN is the more clipping-robust system).
4. **Fusion's contribution lives on walking frames and is never resolvable at n = 28**
   (+8.5 gated, +7.9 ungated at W = 25, intervals straddle zero); on Still it is −2.5. The
   useful combination is frame VALIDITY, not a mixing weight (Lens 3, P-C1 in spirit).
5. Metric on Still, single frame **36.8 %**, whole recording **43.6 %**: above Wu 2017's
   ED+SKL Still (30.52 single / 39.38 five-shot) and Munaro's PCM Still (32.5).
6. The 22 distractor classes cost the gated metric operating point ~9.5 pp against the
   28-way R4 (43.30 → 33.79 at W = 25; 50.71 → 41.43 whole) — quote both, labelled by K.

**For the paper:** Table D (single/multi-shot per cell) + these four JSONs compose the
commensurability table; `hiride_report.py` does not yet read the sequence JSONs, so the
metric/fusion multi-shot columns are hand-composed from `sequence_R4_standard_*_gated.json`
(`acc.metric.0`, `acc.geo.0`) and the R4 counterparts from `sequence_gated_best.json`.

### 14.12 2026-09-11 — venue T-BIOM, wave 23 (modern encoder), the manuscript started

**Author's decisions.** Reframe confirmed ("what carries discriminative information in depth
video", two sides converging; depth opaque to human eyes is the PREMISE, cited). Venue:
**IEEE T-BIOM** primary (evaluation-study genre: Hou 2023, Rosberg 2026; reproducibility
policy; reviewers speak ISO 19795); fallbacks CVIU → Pattern Recognition → IEEE Access.
`paper2_lit_audit/ESSENCE.md` rev 3 is the approved statement.

**Wave 23 (`make_runs.py --wave 23`, `submit_wave23.sh`, commit 82172a8).** ConvNeXt-Tiny/
ImageNet on `scale_removed`, depth, at R4_cross_session, R4_standard_walking and
R4_standard_still, gap head and stripe/aug8/tf10, 5 seeds, `--track-test` (per-epoch test
curve → bound on the within-session early-stopping cost), `--skip-existing`. 30 cells at %6,
~15–30 min each, ~8–15 GPU-hours; afterany analysis = retag, collate, stats_final.json,
tables.tex. Purpose: the "add a modern encoder" review comment, answered before it is
made. Reading rule: if ConvNeXt lands in the AlexNet cluster (R4 13–20 %; standard Walking
~14 %) the architecture objection closes; if it clears it, the paper reports that and the
"reads the outline" scope narrows to the from-scratch network.

**Manuscript.** `papers/paper-depth/submissions-TBIOM-2026/{main.tex, refs.bib, figs/}` on
IEEEtran (journal). Drafted for the author's voice check: title, abstract, I Introduction
(three beats; four audit-bounded contributions; three organising findings), II Related
work (depth ID on BIWI; anthropometric soft biometrics; splits and attribution), III Data,
protocol and measurement model (corpora; ladder incl. the field's rung; network and
single-edit conditions; the twelve measurements — camera-frame, ground plane disclosed;
gate, budget, decisions; statistics per ISO 19795). Sections IV–IX are structured stubs
with the numbers to be prosed; Tables 1 (ladder) and 2 (commensurability) are filled.
`refs.bib` holds 38 entries with the DOIs the audits verified; author lists marked
"and others" and the ISO/Kwolek entries need completing from the DOI records before
submission. The old `submissions-IEEE-on-Privacy/` is an archive of the rejected 2023
paper; `ieeetj.cls` is not used. The `papers` repo is NOT committed by the agent — the
author reviews and commits.

**Next.** Author: push toolbox, `bash submit_wave23.sh` on Nibi, `bash collect_wave23.sh`
next morning; read the PDF for voice. Agent: prose Sections IV–IX from §14.6/§14.10/§14.11
once the voice is approved; the veto check (arithmetic-mean re-aggregation) before the word
"systematic" enters Section VI; per-goat causes in mm for Section VIII.

### 14.13 Wave 23 collected 2026-09-13 — the pretrained encoder clears the band; the "convergence" moves

**24 of 30 cells landed** (Walking gap head 1/5; Still gap head 4/5; Walking stripe 4/5 —
the standard rungs train on 1.8× the frames and ConvNeXt with `--track-test` exceeded the
2 h wall on some tasks; `collect_wave23.sh`'s `sacct -S now-24hours` missed jobs older than
a day — later scripts use a 7-day window). Resubmitting the whole array with `--time=4:00:00`
is safe: `--skip-existing` makes the 24 finished cells exit at once.

**ConvNeXt-Tiny/ImageNet on `scale_removed` (single frame; whole-recording `tracklet_acc`,
28 decisions, ungated):**

| rung | gap head | stripe/aug8/tf10 | AlexNet stripe/aug8/tf10 (same cells) |
|---|---|---|---|
| R4 cross-session (28-way) | 24.89 ±0.81 [18.1, 32.0] → 41.43 | **25.92 ±0.99 [19.2, 33.0] → 49.29** | 18.36 ±3.52 [12.2, 25.2] → 25.00 |
| standard Walking (50-way) | 18.20 (n=1) → 28.57 | 20.76 ±1.35 (n=4) → **47.32** | 14.34 → 27.14 |
| standard Still (50-way) | 31.39 ±1.95 (n=4) → 38.39 | 28.10 ±0.75 → 37.86 | 23.92 → 27.86 |

**The reading rule (§14.12) fires on its second branch.** The pretrained encoder does NOT land
in the AlexNet cluster: +7.6 pp single-frame at R4 with a fifth of the seed variance, and it
roughly doubles the whole-recording number (49.3 vs 25.0) — reaching, with no temporal model
and no gate, the 45–50 % that 4D-RAM / CNN-LSTM / RTA report and the gated whole-recording
measurements (50.7 %). Under the field's protocol: 47.3 % whole-walk, inside the published
band, vs the from-scratch network's 27.1. So the architecture objection is closed in the
other direction: **the from-scratch AlexNet's deficit was a representation-learning deficit
that ImageNet pretraining removes** (Karianakis's split-rate transfer said as much in 2018).
The full frame stays at the room's level for ConvNeXt too (8.45 %): pretraining does not
rescue an input whose signal is the room.

**What this does to the argument.**
1. Single-frame "parity" (18.4 vs 18.8) was parity between the from-scratch network and the
   measurements. Against the pretrained network the measurements are BEHIND on all frames
   (18.8 vs 25.9 ungated) and level only after gating (28.1 gated single vs 25.9 ungated;
   ConvNeXt gated unknown — `submit_sequence.sh convnext_tiny/stripe/aug8/tf10 cnxt`). On
   standing whole bodies (Still) the measurements still lead per frame (36.8 vs 31.4) and per
   recording (43.6 vs 38.4); on walking, clipped frames the pretrained network is far more
   robust (single 20.8 vs 14.6; whole 47.3 vs 23.6 ungated, 41.4 gated). **Pattern: the
   network's advantage is robustness to clipping; the measurements' advantage is precision on
   whole bodies and explainability.** The gate remains the measurements' lever; it is no
   longer their unique route to the band.
2. "Reads the outline, not the depth values" is MEASURED for AlexNet only (bits axis,
   silhouette ≈ depth). Whether the pretrained encoder uses interior depth is the open
   question Section VI now hinges on → **wave 24** (`make_runs.py --wave 24`,
   `submit_wave24.sh`): ConvNeXt best recipe at R4 on `sil_scaled`, `scale_removed --bits 2`,
   `interior_only`, `person_centred`, 5 seeds, 20 cells, 4 h wall. Reading rule: silhouette
   ≈ 2-bit ≈ 16-bit → outline for both encoders; depth > silhouette by more than seed sd →
   the pretrained encoder reads interior depth (LidarGait's regime) and the paper says so.
3. Manuscript: the abstract's "the network and the measurements extract the same identity
   from a single frame" and "the measurements pull ahead only because a measurement can be
   refused" are true of the from-scratch network and must be rewritten once the ConvNeXt
   gated/fusion numbers land. The two-sided frame survives — Side A now ends at the
   pretrained network's 26 % / 49 %, Side B at the measurements' 28 % gated / 51 % gated —
   and the honest closing is: usable is reached by both; explainable is the measurements'
   property; the pretrained network is the more clipping-robust reader, the measurements
   the more precise one on whole bodies; fusion of the two is the next number to read.
4. Every `--track-test` cell stores `test_curve`: max(test_curve) − test_curve[best_epoch]
   bounds what within-session early stopping cost (09_cnn_failure_refute_REPRESENTATION G)
   — compute from `results_*.json` when the missing seeds land.

**Next (author):** push; on Nibi pull, resubmit wave 23 at 4 h, `bash submit_sequence.sh
convnext_tiny/stripe/aug8/tf10 cnxt`, `bash submit_wave24.sh`; rsync. **Next (agent):**
essence rev 4 and the abstract/intro/Section VI rewrite from the ConvNeXt gated, fusion and
wave-24 numbers; `hiride_report.py` Table D already carries the ConvNeXt rows.

### 14.14 2026-09-13 — while waves 23/24 run: Sections IV, V, VII drafted; the error-structure script

`papers/paper-depth/submissions-TBIOM-2026/main.tex` now carries prose for IV (ladder with the
matched-size decomposition of the floor — 89.4 → 80.0 → 31.8 → 17.7 → 5.4 — and the adjacency
table; TVRID and in-house replication; attribution; precision axis), V (twelve lengths on the
ladder; clipping/drift/gate; observation budget with the two controls — ungated peak, feature
averaging; per-person and cohort; the field's protocol incl. ConvNeXt rows; modality with the
segmenter control) and VII (negative-results table, ten rows). Tables 3–4 are built
programmatically from the regenerated `tables.tex`; 10 pages on IEEEtran, all references
resolved. NOT drafted: VI (convergence — waits for `submit_sequence.sh cnxt` and wave 24),
VIII Discussion, IX Conclusion, and the abstract's third finding, which is true of the
from-scratch network only (§14.13). The "5–9× inflation everywhere" phrase from the essence
was NOT carried into the paper: the record gives 4.6–7.4× (TVRID), 5.0× (floor) and 1.6×
(full-frame network); the paper states each corpus's own numbers.

`hiride_errors.py` + `submit_errors.sh` (commit 2f62a27): the stored-posterior checks that
license "systematic" — product rule vs arithmetic mean (float16 veto), vote consistency of
wrong windows, lag-k agreement, i.i.d. plurality ceiling, confuser stability across seeds,
both-wrong enrichment on clipped / out-of-band frames, early-stopping cost from
`--track-test` curves — for the AlexNet and ConvNeXt best recipes at R4, gated and ungated.
Outputs `errors_<arch>_R4_cross_session_<gate>.json` in results/.

Cluster state 2026-09-13: wave-23 top-up 21822177 (+ analysis 21822178), `seq_cnxt`
21822179, wave 24 21822181 (+ analysis 21822182); errors job not yet submitted.

### 14.15 2026-09-13 — waves 23/24 complete, ConvNeXt operating point, error structure: two corrections

**Wave 23 top-up:** all 30 cells at 5 seeds (six had hit the 2 h wall at epoch 45–47).
Standard Walking ConvNeXt gap 19.19 ±0.70, stripe 20.64 ±1.23 → whole-recording 37.9 / 44.3.

**Wave 24 — what the pretrained encoder reads (ConvNeXt stripe/aug8/tf10, R4, 5 seeds):**
normalised depth 25.92 ±0.99 [19.2, 33.0]; size kept 25.72 ±1.41; **2-bit depth 23.30 ±1.33;
normalised silhouette 23.37 ±1.36; interior only 23.84 ±1.86.** Reading: the outline is the
dominant carrier for the pretrained encoder too (silhouette = 2-bit, 23.3–23.4), and the
depth VALUES add ~2.5 pp on top — consistent across seeds (sd ~1–1.4) but far inside the
subject-cluster intervals, so "the pretrained encoder makes a small additional use of the
interior" is the ceiling wording; interior-only at 23.8 says the interior alone carries
nearly as much as the outline alone for ConvNeXt (for AlexNet best recipe: interior 17.9,
silhouette 19.5, depth 18.4 — all level). Size normalisation is neutral for both encoders.

**ConvNeXt operating point (`sequence_cnxt_*`):**
| R4 gated | W=1 (2,933) | W=25 (103) | whole (28) |
|---|---|---|---|
| ConvNeXt | 29.55 | **48.16 [33.2, 63.2]** | 55.71 |
| 12 measurements | 28.86 | 43.30 [30.3, 56.1] | 50.71 |
| fusion | 39.28 | **58.64 [43.5, 73.2]** | 62.14 |
Paired W=25: fusion−metric +15.34 [−0.84, +31.41]; CNN−metric +4.85 [−12.6, +22.6];
fusion−CNN +10.49 [+3.0, +18.4]. Top-1/3/5: CNN 48.2/74.0/82.3; metric 43.3/66.8/77.5;
fusion **58.6/84.1/89.7**. Per-subject (fusion): median 71 %, 2 never, 4 always.
Answer-when-sure 0.80: 58 % coverage at 73.7 %. Ungated: CNN 25.9 → 42.4 [29.0, 56.2] → 47.1;
metric 18.8 → 30.1 → 26.4; fusion 30.8 → 45.0 → 46.4; fusion−metric +14.9 [+3.6, +25.9]
RESOLVABLE. Standard Walking gated: CNN 22.6 → 35.7 → 43.8; metric 22.2 → 33.7 → 42.0;
fusion 32.5 → **51.0 [35.0, 67.8] → 59.8**; fusion−metric +17.2 [+0.6, +34.0] resolvable;
ungated CNN whole 45.5. Standard Still gated: CNN 27.8 → 31.2 → 35.0; metric 36.8 → 41.5 →
43.6; fusion 40.6 → 45.3 → 47.1 (CNN−metric −10.2 [−26.6, +5.3]). **Pattern confirmed:** on
whole standing bodies the measurements lead the pretrained network; on walking frames the
network is the more robust reader; gated single-frame parity (29.6 vs 28.9) reappears for
the pretrained encoder on whole bodies; fusion is now a real, mostly resolvable gain
(+15 pp), unlike the AlexNet fusion (+3.7, unresolvable).

**Error structure (`hiride_errors.py`, `errors_*.json`) — two corrections to the record:**
1. **The float16 product-rule veto is REAL, and it hit the MEASUREMENTS, not the network.**
   RF vote fractions are exactly zero for the true class whenever no tree votes it; the
   product rule (mean log posterior, floor 1e-12) then vetoes the window. Wrong metric
   windows carry 2.2 (gated) / 5.9 (ungated) vetoing frames on average; CNN windows 0.03–0.9.
   Arithmetic-mean aggregation on the SAME decisions: metric gated W=25 **43.30 → 48.16**,
   whole 50.71 → 54.29; ungated W=25 30.14 → 34.98, **whole 26.43 → 42.86**; fusion (ConvNeXt)
   gated whole 62.1 → 72.1. The CNN is unchanged (28.16 → 27.57). CONSEQUENCES: (a) every
   quoted aggregated measurement number (43.3, 50.7, the cohort curve, fig 7/8) is
   conservative by the rule, not by the data; (b) **the "ungated curve peaks at 30 % and
   falls" sentence (V.C draft, §13.12) is an artefact of the veto** — under the sum rule the
   ungated metric rises to 35 % at W=25 and 43 % whole; the gate still adds +13 / +11 pp.
   Kittler et al. 1998's sum-rule robustness is the citation. DECISION for the author:
   switch all aggregation to the arithmetic mean (`--agg mean`) and regenerate
   sequence/cohort JSONs + figs 7–8, or keep the product rule and report the sum rule beside
   it. Recommendation: switch — it is the standard rule, `tracklet_scores` already uses it,
   and the floor is an implementation artefact.
2. **"Systematic errors" in the strong sense is NOT supported.** Wrong CNN windows are no
   more internally consistent than wrong metric windows (modal share 0.41 vs 0.36, persist
   0.38 vs 0.26, lag-1 agreement 0.48 vs 0.45; ConvNeXt 0.36/0.34/0.40 — LESS persistent than
   the measurements). What differs: (i) the from-scratch CNN's i.i.d. plurality ceiling is
   low (30.9 % at W=25) and its measured curve sits AT the ceiling (28.2) — its confusions are
   concentrated at the CLASS level (A → B consistently), which is systematicity in the
   confusion matrix, not frame-to-frame persistence; the measurements' ceiling is high (51.5)
   and the measured curve sits 8 pp BELOW it — their errors ARE within-window correlated (the
   distance bias); (ii) confuser stability across seeds: CNN 29–36 % of recordings (AlexNet),
   57–61 % (ConvNeXt); measurements 86–89 % — the measurements' confusions are properties of
   the data (nearest neighbours in mm), the network's of the fit. Wording ceiling: "the
   network's confusions are concentrated on a few identities and change with initialisation;
   the measurements' are stable nearest-neighbour confusions whose errors are correlated
   within a walk by the distance bias". Do NOT write "the same wrong identity frame after
   frame".
3. Both-wrong enrichment (ungated): 54 % of both-wrong frames have the body clipped vs 32 %
   of either-right; 56 % vs 40 % outside the training distance band — the shared hard core IS
   enriched for clipped and out-of-range frames (Lens 3 P-C1 supported at the frame level).
   Either-right sits 4–5 pp below independence (mild positive dependence).
4. Early stopping cost (ConvNeXt `--track-test`, 5 seeds): mean 1.70 pp (0.4–4.1) between
   the within-session-selected epoch and the best test epoch — small; Lens 2 mechanism A is
   bounded, not important.

**Manuscript consequences:** rewrite V.C (drop "peaks and falls"; report both rules or switch);
write VI from the above; abstract's third finding → the pretrained encoder; Table 2 gets the
gated ConvNeXt/fusion rows (59.8 whole-walk); Section VI's "systematic" replaced by the
ceiling wording. Essence rev 4 written 2026-09-13.

**Draft 3 (2026-09-13, `submissions-TBIOM-2026/main.tex`, 11 pp):** Section VI written from
§14.15 (meeting point, what the pretrained encoder reads incl. Table `tab:cnxt`, why the
from-scratch network stopped, error structure with the veto and the ceiling wording, what
separates the readers); abstract, introduction finding 3, V.C and Table 2 rewritten around the
pretrained encoder; the "ungated peaks and falls" sentence withdrawn. Numbers in V and the
figures still use the product rule; VI reports both rules. Pending the author's aggregation
decision: Discussion, Conclusion, Reproducibility, authors. `--agg {geo,mean}` added to
`hiride_sequence.py` and `hiride_cohort.py` (commit 75cc29b); regenerate with
`submit_sequence.sh` after adding `--agg mean` and re-render figs 7–8 if the switch is made.

**DECISION 2026-09-13 (author): aggregation switches to the SUM RULE (`--agg mean`).** Jobs
21847728 (`sequence_cnxt-mean_*`) and 21847729 (`sequence_alexnet-mean_*`) regenerate the six
sequence JSONs per encoder under the arithmetic mean. Still to regenerate under the same rule:
the cohort curve (`hiride_cohort.py --agg mean`, AlexNet best recipe, 12 draws) and figs 7–8;
then V.C / VI / abstract / Table 2 numbers move to the sum rule with the product rule reported
once as the check that found the veto. `tracklet_acc` in `results_*.json` already IS the sum
rule, so Table D's multi-shot column needs no change.


### 14.16 2026-09-13 — the sum rule applied: numbers verified, draft 4, two withdrawals

**Inputs.** `sequence_alexnet-mean_*` and `sequence_cnxt-mean_*` (jobs 21847729 / 21847728,
`_meta.agg = "mean"`), six policies × gates each, rsynced to `hiride2-results/`. Every number
below was read from those JSONs by script, not from memory; the product-rule files
(`sequence_cnxt_*`, `sequence_R4_standard_*`) stay on disk as the check.

**R4 cross-session, gated, W=25 (103 decisions), whole recording (28):**
| reader | W=1 | W=25 [95 % CI] | W=100 | whole | top-1/3/5 at W=25 |
|---|---|---|---|---|---|
| AlexNet best recipe | 21.6 | 27.6 [14.7, 42.0] | 32.9 | 31.4 | 27.6/55.1/66.4 |
| 12 measurements | 28.9 | **48.2 [33.6, 61.9]** | 56.4 | 54.3 | 48.2/72.8/85.2 |
| fusion (AlexNet) | 32.5 | 46.8 [32.2, 61.6] | 58.6 | 57.1 | 46.8/77.1/86.4 |
| ConvNeXt best recipe | 29.5 | 47.8 [31.7, 63.7] | 55.7 | 55.0 | 47.8/73.0/82.5 |
| fusion (ConvNeXt) | 39.3 | **61.4 [45.7, 76.2]** | 72.1 | 72.1 | 61.4/84.3/88.3 |
Paired at W=25: AlexNet−metric −20.6 [−37.2, −3.8]; AlexNet fusion−metric −1.4 [−18.4, +15.3]
(the from-scratch fusion adds nothing); ConvNeXt−metric −0.4 [−18.4, +17.4] (PARITY);
ConvNeXt fusion−metric +13.2 [−3.6, +29.7]; fusion−ConvNeXt +13.6 [+5.8, +22.4].
Ungated R4: metric 18.8 → 35.0 [23.4, 47.2] → 42.9 whole (gate worth +13 / +11 pp); AlexNet
18.4 → 25.6 → 27.9; ConvNeXt 25.9 → 41.4 → 49.3; ConvNeXt fusion 30.8 → 48.2 → 58.6,
fusion−metric +13.2 [+1.2, +25.1] RESOLVABLE. Answer-when-sure (metric, gated): vote
fraction > 0.2 keeps 50 % of decisions at 71.2 %; > 0.3 keeps 21 % at 77.3 %.
Per-subject at W=25 gated: measurements 8 never / 7 always, median 48 %; AlexNet fusion
3/3, median 42 % (moves six of the eight off zero, drops subject 006 from 60 % to 0);
ConvNeXt fusion 3 never / 4 always, median 80 %.

**Field's protocol (train all 50, 50-way), sum rule — Table 2 of the manuscript:**
| probe | reader | W=1 | whole |
|---|---|---|---|
| Walking gated | AlexNet averaged | 16.9 | 25.7 |
| Walking gated | 12 measurements | 22.3 | 46.4 |
| Walking gated | fusion AlexNet | 26.9 | 47.9 |
| Walking ungated | AlexNet | 14.3 | 27.1 |
| Walking ungated | 12 measurements | 14.6 | 40.7 |
| Walking ungated | ConvNeXt | 20.6 | 44.3 |
| Walking gated | ConvNeXt | 22.5 | 44.3 |
| Walking gated | fusion ConvNeXt | 32.4 | **62.1** (W=25 49.1 [33.5, 65.8]) |
| Still gated | 12 measurements | 36.8 | 46.4 (W=25 43.4) |
| Still gated | AlexNet | 23.9 | 27.9 |
| Still gated | ConvNeXt | 27.8 | 37.9 (W=25 30.5) |
| Still gated | fusion ConvNeXt | 40.6 | 48.6 |
Distractor cost for the gated measurements at W=25: 48.2 (K=28) → 35.1 (K=50). Walking
ungated W=25: ConvNeXt 32.2 vs metric 26.7 (network the more robust reader of clipped
frames); Still gated W=25: metric 43.4 vs ConvNeXt 30.5 (measurements lead on whole bodies).

**Two withdrawals forced by the sum rule (both were the veto):**
1. §14.11's "ungated, CNN = metric at every window (23.6/23.6)". Under the sum rule the
   ungated whole-walk numbers are 27.1 (AlexNet) vs 40.7 (measurements). Introduction
   finding 1 no longer says "tie at every observation window".
2. §14.15's "the measurements' errors ARE within-window correlated (8 pp below their i.i.d.
   ceiling)". `iid_ceiling` is a plurality over independent draws (rule-free); the "measured"
   it was compared with was the product rule. Under the sum rule the measurements sit 3.3 pp
   below their ceiling (51.5 → 48.2), the AlexNet 3.3 below its own (30.9 → 27.6), ConvNeXt
   1.6 (49.4 → 47.8); lag-k agreement of WRONG frames is similar for both readers (AlexNet
   0.48/0.21/0.20 vs metric 0.45/0.15/0.13 at k = 1/5/10). Wording ceiling: "what limits a
   reader after 2.5 s is its frame-level confusion matrix, not a stronger correlation of its
   errors along the walk". Manuscript VI.D says this now.
   Still valid and rule-independent: veto counts (2.2 / 5.9 frames per wrong metric window),
   confuser stability across seeds (AlexNet 29–36 %, ConvNeXt 57–61 %, measurements 86–89 %),
   both-wrong enrichment (54 % clipped vs 32 %; 56 % out-of-band vs 40 %), stopping cost 1.7 pp.
   Rule-DEPENDENT and not yet re-run: vote consistency (modal share 0.41 vs 0.36, persistence
   0.38 vs 0.26) — computed with `summarise(rows, "d_geo")`; see the code change below.

**Code (this session):**
- `hiride_errors.py`: `--agg {geo,mean}` is now REQUIRED; it decides which rule defines
  right/wrong windows, which decision `persist` is measured against, which score ranks the
  true class (`rank`, formerly `rank_geo`), and the "measured" column beside the i.i.d.
  ceiling; `_meta.agg` recorded; output name `errors_<arch>_<policy>_<gate>_<agg>.json` so the
  09-13 product-rule files are not overwritten. `submit_errors.sh [geo|mean]` (default mean).
- `hiride_figures.py`: Fig 7 legend labels `network / measurements / fusion` (were the JSON
  keys `cnn / metric / geo`; "geo" now means the product rule elsewhere and would mislead).
- Fig 7 was re-rendered LOCALLY (scratch venv with numpy 2.5 + matplotlib 3.11; the script
  only reads JSONs) from `sequence_cnxt-mean_R4_cross_session_{gated,ungated}.json` →
  `hiride2-results/figs_local_sumrule/fig7_operating_point.pdf`, copied into
  `submissions-TBIOM-2026/figs/`. It shows the PRETRAINED encoder under the sum rule; the
  product-rule/from-scratch render is preserved only in the session scratchpad.
- Fig 8 / cohort curve: STILL product rule (`cohort.json` of 09-06). Needs the `hiride-sumrule`
  job (`hiride_cohort.py --agg mean --out $R/sumrule` + `hiride_figures.py --cohort
  $R/sumrule/cohort.json --out $R/figs_sumrule`); the manuscript carries a red todo in V.D.

**Manuscript — draft 4 (`submissions-TBIOM-2026/main.tex`):** abstract, introduction findings
1–3, III.E (sum rule primary), V.C, V.D, V.E + Table 2, VI.A, VI.D, VII moved to the sum rule
with the product rule reported once (VI.D) as the check that found the veto; Discussion,
Conclusion and Reproducibility written; abstract trimmed to ~290 words. Red todos left:
authors/affiliations (the T-Privacy submission listed Zizui Chen and Stephen Czarnuch,
MUN — author to confirm), in-house corpus release policy, archive DOI, cohort/Fig 8 (job
above), vote-consistency numbers (re-run above). T-BIOM regular papers: ≤ 10 pages, MOPC
beyond (venue_fit_audit.md); draft 4 compiles to 11 pages.

**Next commands for the author (Nibi):** `git pull` in toolbox; `bash submit_errors.sh`
(1 CPU job, 8 cores, ≤ 2 h wall, 0 GPU-hours; writes four `errors_*_mean.json`); the
`hiride-sumrule` cohort+figures job if not yet run (1 CPU job, 12 cohort draws × forest
fits, ≤ 2 h; 0 GPU-hours); rsync `results/errors_*_mean.json results/sumrule/
results/figs_sumrule/`. Then: Fig 8 swap, cohort numbers in V.D, consistency numbers in
VI.D, authors → draft 5.

### 14.17 2026-09-14 — cohort curve and error structure under the sum rule; draft 5

**Cohort curve, sum rule** (job 21914765; the first attempt 21876312 computed everything and
died at the final `json.dump` because `--out` did not exist — `hiride_cohort.py` now creates
it after argument parsing, commit e97a7d9). AlexNet best recipe, R4 gated, W=25, 12 draws:
| K | chance | measurements @W (spread) | network @W | fusion @W (upper bound) | retrained network | retrained fusion |
|---|---|---|---|---|---|---|
| 4 | 25.0 | **85.3** (36.4) | 67.6 | 81.0 (55.4) | — | — |
| 7 | 14.3 | **73.5** (28.6) | 56.1 | 75.7 (25.0) | 36.7 | 61.6 |
| 10 | 10.0 | **65.0** (15.8) | 54.8 | 74.3 (33.0) | — | — |
| 14 | 7.1 | **58.1** (27.1) | 38.2 | 60.0 (28.5) | 31.9 | 62.7 |
| 21 | 4.8 | **52.6** (22.0) | 34.2 | 53.6 (18.6) | 24.9 | 51.8 |
| 28 | 3.6 | **48.2** | 27.6 | 47.8 | — | — |
Measurements' margin over chance 3.4× → 13.5×. Retrained fusion with the from-scratch network
is below or level with the measurements alone at every K where wave 18 exists (61.6 / 62.7 /
51.8 vs 73.5 / 58.1 / 52.6) — consistent with V.C (fusion−metric −1.4 pp). The fusion curve in
Fig 8 is the 28-class network restricted to the enrolled columns = upper bound; the caption
says so. OPEN (minor): `cohort.json` gives the K=28 fusion as 47.8 while the sequence file
gives 46.8 for the same cell and rule — the two scripts fuse differently (per-seed fusion
averaged vs seed-averaged posteriors fused, to be checked); the manuscript quotes the sequence
number and does not quote the cohort's K=28 fusion.

**Error structure, sum rule** (job 21876311, `errors_*_R4_cross_session_*_mean.json`, four
files). AlexNet gated W=25 wrong windows: network modal share 0.41 / persistence 0.40 vs
measurements 0.35 / 0.34 (product-rule set was 0.41/0.38 vs 0.36/0.26); ConvNeXt 0.36 / 0.36.
Ceilings unchanged (rule-free). VI.D updated; the red todo removed.

**Figures.** Figs 7 and 8 in the submission are LOCAL renders (scratch venv) from the local
JSONs with the renamed legend (`network / measurements / fusion`, fig_cohort labels renamed
this session); the cluster's `figs_sumrule/` renders are identical in data but Fig 8 there
carries the old labels. Nothing in a figure is computed locally — the scripts only read JSONs.

**Draft 5** (`submissions-TBIOM-2026/main.tex`, 12 pages): every number is the sum rule;
V.D and VI.D filled; Fig 8 caption states the upper bound. Red todos left: authors /
affiliations / funding, the in-house corpus release policy, the archive DOI. The 10-page
target (T-BIOM regular, MOPC beyond) needs content cuts the author must choose; candidates:
Fig 2 and Fig 4 (their numbers are in Tables 1 and 4), the conditions panel Fig 6, Related
Work and Discussion trims.

**Cause of the 47.8 vs 46.8 discrepancy (found 2026-09-14):** `hiride_cohort.py` fused the two
posteriors as an UNNORMALISED product (`exp(log sn + log pm)`), `hiride_sequence.py` and
`hiride_errors.py` normalise the product per frame. Under the product rule the argmax is
unchanged, so the two scripts agreed; under the sum rule the unnormalised product weights each
frame by the mass the two models agree on, which is a different rule. Fixed (both `pg` and
`pg_rt` now normalised). Fig 8's fusion curve in draft 5 is from the unnormalised run; the
measurements' curve and the network's are unaffected. Re-run to align the fusion point with
V.C: 1 CPU job, ~10 min, 0 GPU-hours (same `hiride-sumrule` command; re-render locally after
rsync of `results/sumrule/cohort.json`).

**Corrected cohort run (normalised fusion, 2026-09-14, rsynced `sumrule/cohort.json`):**
measurements and network unchanged; fusion @W now 77.6 / 71.9 / 71.7 / 58.8 / 52.5 / **46.8** for
K = 4 / 7 / 10 / 14 / 21 / 28 (spread 56.4 at K=4), retrained fusion 55.0 / 59.7 / 48.3 at
K = 7 / 14 / 21. K=28 fusion now equals the sequence file (46.8). Fig 8 re-rendered locally and
placed in the submission; V.D quotes the corrected retrained numbers. The open check is closed.

**Author decisions 2026-09-14:** author block duplicated from the T-Privacy submission (Zizui
Chen and Stephen Czarnuch, Memorial University of Newfoundland; corresponding author Czarnuch;
no funding note existed there, none added). The in-house Azure Kinect corpus CANNOT be released
— Reproducibility says so; do not propose derived releases. One red todo left in the
manuscript: the archive DOI.

### 14.18 2026-09-16, submission preparation for T-BIOM

**Where the manuscript lives now.** The T-BIOM draft replaced the 2023 draft in place, as
`papers/paper-depth/{main.tex, refs.bib, figs/, cover_letter.tex, SUBMISSION_CHECKLIST.md}`
(papers commit 88d4063; the old draft, `data/`, `images/`, `ieeetj.cls` and `notes` are
removed from HEAD and remain in history). There is no `submissions-TBIOM-2026/` any more, so
every path above that names it is historical. Generated files (manuscript, cover letter PDF,
source zip) are in `paper-depth/build/`, which is gitignored. CI compiles `*/main.tex` on
master only. Author rule 2026-09-16: never create branches, commit and push on master.

**Venue requirements checked at source.** Regular papers up to 10 pages, with Mandatory
Overlength Page Charges beyond after final layout (the draft is 14 pages). Abstract one
paragraph up to 250 words with no abbreviations, references or equations (now 235 words), 3
to 5 keywords (now 5). An IRB statement naming the official committee, with consent to take
part and to publication, is required in the manuscript and in the portal box. Double-anonymous
review is optional. Portal https://ieee.atyponrex.com/journal/tbiom, Editor-in-Chief Mark Nixon.

**Figures (`hiride_figures.py`).** Drawn at the printed width (COL_W 3.5 in, PAGE_W 7.16 in)
with constrained layout and 8 to 9 pt Arial, fonts embedded as TrueType (`pdf.fonttype 42`),
since the previous Type 3 fonts fail IEEE PDF eXpress and the previous text printed at 3 to
5 pt. Condition, probe and network names come from `COND_LABEL`, `PROBE_LABEL` and
`network_label(meta)`; in-figure titles and footnotes moved into the LaTeX captions; Fig 8
shows the fusion margin on a top axis. Regenerate with
`--stats stats_final.json --range range_profile.json --cohort sumrule/cohort.json
--sequence sequence_cnxt-mean_R4_cross_session_gated.json --sequence
sequence_cnxt-mean_R4_cross_session_ungated.json`. **`hiride2-results/cohort.json` is the stale
product-rule file** (measurements 43.3 % at K=28); the paper uses `sumrule/cohort.json`
(48.2 %). Every drawn number was diffed against the previous renders and is identical. The
conditions panel needs `--prep`, so the submitted Fig 5 was re-laid out locally from the
lossless panels in the cluster render (extracted with `pdfimages`); `fig_conditions` now
produces the same design on the cluster.

**Manuscript changes.** UK English read sentence by sentence (learnt, no em-dashes or prose
colons); Section III presents the approach and Section IV the data and protocol; abbreviations
defined at first use; the archive-DOI todo replaced by a deposit-on-acceptance statement
scoped to the two public corpora. References audited against Crossref, arXiv, PMLR and ACM
records: `friedman2022` had the wrong title and author list (it is "Biometric Performance as
a Function of Gallery Size", six authors), MultiGait's third author is Philip Dissert, Xiao et
al. is ICLR 2021, arXiv identifiers now print, and six entries gained pages or issue numbers.

**Author decision 2026-09-16, the name.** HI-RIDE is this paper as a whole, its methodology,
results and conclusions. There is no model called HI-RIDE and there will not be one. The title
is therefore the name it abbreviates, "Human Identification and Recognition in Depth Imaging
Environments" (the title paper 3 cites as `chen2025hiride`). The manuscript defines the name
once ("We call this work HI-RIDE") and uses it only for the work (the conclusion opens "In
HI-RIDE we have asked"); Section III is "Method", and components are named by function
(learnt reader, measured reader, full-body gate, observation budget, fusion). Never write "with
HI-RIDE", "the HI-RIDE approach", "HI-RIDE uses" or "the learnt reader of HI-RIDE". The working
title in `paper2_lit_audit/ESSENCE.md` rev 3 is superseded. Papers commit 4459fc6.

**Open.** (1) The IRB statement in Section IV-A is red. Consent is recorded here (2026-09-09),
but no committee name, approval or consent to publication is recorded anywhere. (2)
`paper3/main.bib` still gives `chen2025hiride` as "Under review, IEEE Transactions on Privacy",
which rejected it on 2026-09-09.

### 14.19 2026-09-16, the manuscript rewritten from scratch

**Why.** Author instruction 2026-09-16: the paper is new, no HI-RIDE paper was ever published,
and the only prior work of the authors is the skeleton paper (Chen et al. 2023, MLWA). The
§14.18 text assumed the reader already knew the study ("reported only at two extremes", "the
ladder", "readers") and patching it was ruled out, so `paper-depth/main.tex` was rewritten in
full in plain academic English that defines every term where it is first used. Papers commit
f1ec7b8 (local on master; the push failed at the 1Password SSH agent and must be run by hand).

**Structure and names, including figure labels.** Introduction, Related Work, Datasets,
Identification Methods, Experimental Setup, Results (A protocol, B information used by the CNN,
C body measurements, D pretrained CNN, E comparison and combination, F published results,
G individuals and cohort size, H hypotheses not supported), Discussion (published accuracies,
privacy, interpretability, limitations), Conclusion, Data and Code Availability. Protocols are
frame-random, block hold-out (g = 150), cross-recording, cross-session and the standard
protocol, never R0 to R4. The networks are the CNN trained from scratch in the baseline
configuration (global average pooling) or the improved configuration (row-wise pooling, ±8 px
shifts) and the pretrained CNN (ConvNeXt-Tiny). The random forest on the twelve measurements is
the anthropometric classifier. Say full-body frames (not gate), combination (not fusion),
colour (not RGB), and normalised person, normalised silhouette, person re-centred, person
removed (hole or background plate), interior only. The §14.18 component names (learnt reader,
measured reader, full-body gate, observation budget) are superseded. HI-RIDE appears twice, as
the name of the paper in the Introduction and in "In HI-RIDE, we examined" in the Conclusion.

**Corrections made while rewriting, each read from the result JSONs.**
1. Pretrained CNN, single full-body frames, cross-session: 29.5 % (gated W=1 = 29.55), not 29.6.
2. "32.2 against 26.7 % at 2.5 s ungated" is the STANDARD protocol
   (`sequence_cnxt-mean_R4_standard_walking_ungated.json`). Cross-session ungated W=25 is
   ConvNeXt 41.4 against measurements 35.0, and the paper now quotes those.
3. Surface normals (wave 9, gap head) fell from 13.7 to 6.4 % across sessions (§12.2), not 6.7.
4. The head-anchored shape block's loss after aggregation (43.30 to 42.33 at W=25, 50.71 to
   48.57 whole) is a product-rule result, and Table VII says so.
5. Published BIWI numbers. Munaro's 42.9 % is PCM+Skeleton, marked RGB-D in Haque 2016 Table 3
   and cited there to the ICRA 2014 paper, now `munaro2014icra` (DOI 10.1109/ICRA.2014.6907518,
   Crossref-verified). Skeleton NN is 21.1 single (Haque [52], ICRA) and 39.3 multi-shot
   (Haque [53], the chapter). Depth-only sequence results on Walking run from 27.8 to 50.0, with
   45.3 to 50.0 for sequence models, so "43–50 %" became "a previous best of 50 %". Wu et al.
   2017 Table IV used 22 training people, a 28-way gallery and probe split and frames selected
   by face detection, and its "multi-shot" means five gallery images; the paper now says so.
   Munaro's Still 32.5 % could not be verified at source and is no longer quoted. Karianakis
   removed frames "heavily occluded from the image boundaries or too far from the sensor",
   cited to show that frame selection is standard practice.
6. Near-duplication hypothesis: the prediction was a NEGATIVE correlation between the
   adjacent/random |Δdepth| ratio and the R0→R1 drop. The measured +0.64 and +0.78 mean that
   people whose consecutive frames were less similar lost more, because the room drives both.
7. Label-free drift selection: 0.02 and 1.87 are drift/sig (|slope| x 2.2 m / between-subject SD).
8. The i.i.d. ceiling is a plurality vote over independent draws from each class's confusion
   row. The both-wrong enrichment (54 against 32 %, 56 against 40 %) comes from the UNGATED
   AlexNet x RF file; clipped means bottom touch, and out of band means outside the p5–p95 of
   training median depth.

**Tables and figures.** Table VI (standard protocol) has blocks for this study on full-body
frames, this study on all frames and published results, each with single-frame and
whole-recording columns, and published values are no longer attached to our rows.
`hiride_figures.py` uses the names above (`RUNG_LABEL`, new `RUNG_NAME`, `COND_LABEL`,
`PROBE_LABEL`, `network_label`, legends, Fig 8 axes). Figures 1 to 5, 7 and 8 were regenerated
locally, and every drawn number was diffed against the previous renders and is identical. The
conditions figure is unchanged.

**State.** 16 pages (previously 14), abstract 245 words, seven `table*`, no undefined
references, no overfull boxes, no Type 3 fonts, and a clean build from `latex_source.zip`.
Cover letter (one page) and `SUBMISSION_CHECKLIST.md` rewritten. The open items of §14.18 are
unchanged, the IRB statement in Section III-C is still red.

### 14.20 2026-09-17, published figures checked in the cited papers

The author asked where the abstract's "close to 100 % within a session, at most 30 % for single
frames and 50 % for sequences across days" came from. Each value was re-read in the cited paper's
own tables (`hiride2-results/lit-audit/extracts/`, plus the TranSG PDF from arXiv), which forced
four corrections (papers commit after f1ec7b8).
1. **Patruno et al. 2019 (97.84 %) is not a depth result.** Colour descriptors on coloured point
   clouds plus skeleton posture; the BIWI test recordings were left out because the clothing
   changes. The Introduction now leads with depth-only evidence, namely TUM-GAID (Hofmann 2014,
   Table 6, depth gradient histogram energy image, 99.0 % rank-1 same session N, 50 % for the
   16 people re-recorded in April 2012 after a January session, TN) and MultiGait (GaitBase on
   depth silhouettes, 100 % single-session, 65.0–76.7 % multi-session, flagged as a preprint).
2. **The single-frame bound holds for Walking only.** Wu et al. 2017 Table IV gives 30.5 % for
   single Still frames (28 candidates). The abstract, cover letter and Discussion now say
   "walking people".
3. **Hafner et al. 2022**: 89.0 % colour and 44.5 % depth are RobotPKU (their Table 2). On BIWI
   (Table 1) rank-1 is 92.1–94.8 % colour and 54.2–59.8 % depth, identity-disjoint, each person
   in each clothing a separate instance, query and gallery from the same instance. The lit-audit
   file 03_depthid_AUDIT_COMPLETE.md mislabels the RobotPKU row as BIWI; the Uddin 2023 survey's
   "59.8 %" was right.
4. **Delécluse et al. FG 2025, 60.7 % on BIWI depth sequences**, does not state which recordings
   were matched, so Section VI-F names it and leaves it out of Table VI. TranSG (Rao and Miao,
   CVPR 2023, Table 1) is 68.7 % rank-1 on BIWI-S but 32.7 % on BIWI-W with six-frame skeleton
   sequences; Delécluse's table quoted the Still values, and the walking bound stands.
Abstract now 246 words. Rule for later edits: quote a published number only after reading it in
the source table, with its dataset, modality, protocol and decision unit.
Follow-up the same day. The author searched the PDF for "100%" and found it only in the abstract.
The `\,\%` thin space reads as a space in body-text size in PDF viewers, so all 242 percentages
are now `\%` (paper 1 style). The abstract's claim was also not restated in the body; the third
paragraph of the Introduction now opens with it ("close to 100% ... but much lower when they come
from different sessions") before the cited evidence, and the upper bound (30%, 50%) is attributed
to BIWI RGBD-ID in the abstract, cover letter and Discussion, because MultiGait's cross-session
65–77% exceeds it. Abstract 245 words.

### 14.21 2026-09-18, the name removed from the manuscript

**Author instruction 2026-09-18.** The paper does not name itself. "HI-RIDE" is dropped from the
manuscript entirely, reversing the 2026-09-16 decision recorded in §14.18 and §14.19. The two
occurrences in `paper-depth/main.tex` are gone: the Introduction now opens "In this paper, we
address these questions on BIWI RGBD-ID ...", and the Conclusion opens "In this paper, we
examined why published accuracies ...". The title is unchanged, "Human Identification and
Recognition in Depth Imaging Environments", and so is the cover letter, which only ever used the
title. No component was ever called HI-RIDE, so nothing else in the manuscript changed.

**What still carries the name, deliberately.** `chen2025hiride` in `paper3/main.bib` is a BibTeX
key and paper 3's prose calls this work HI-RIDE in its own sentences; that is paper 3's choice
and is out of scope here. The toolbox, this handoff and the results directories keep the name as
internal shorthand. `paper-depth/review/manuscript-extracted.txt` is text extracted from the
previously compiled PDF and still contains both occurrences; it is regenerated from the PDF and
was not edited.

### 14.22 2026-09-18, the blank cells of the mechanism figure

**What the author saw.** Fig. 4 of the manuscript (`fig3_mechanism`, nine conditions x four
rungs x two modalities) has fourteen empty cells and the caption said only "Blank cells were not
evaluated". Audited against `stats_final.json`: they are two kinds, and the figure drew both the
same way, which reads as fourteen outstanding measurements.

**Eight are not measurements at all.** `silhouette` and `sil_scaled` in the colour panel.
`apply_mask_condition` builds both from the userMap alone and discards `img`, and the mask shard
is `<tag>_mask.npy` for either modality, so a colour silhouette is the depth silhouette with its
one channel repeated three times. Wave 3 already said it: "silhouette is modality-free, so
once". Running them would re-measure a depth cell. `hiride_figures.fig_mechanism` now draws them
grey with "n/a" (`MODALITY_FREE`), the caption states why, and the figure in `paper-depth/figs`
was regenerated from the same `stats_final.json`: every printed number is unchanged, byte
comparison of the extracted text shows only the eight n/a labels added.

**Six are real gaps.** `interior_only` depth at R0_frame_random and R3_cross_recording (wave 9
introduced the condition and ran only R1 and R4), and `interior_only` rgb at all four rungs
(never run in any modality but depth). The colour row is the one worth having: interior_only is
the single manipulation that separates clothing texture from the outline, so it answers whether
colour survives losing the boundary the depth network depends on. WAVE25 in `make_runs.py` fills
exactly these, baseline configuration, 5 seeds, 30 cells, ~2 GPU-hours, every line
`--skip-existing`:

    cd ~/toolbox && source ~/venvs/venv311/bin/activate
    python make_runs.py --wave 25 > runs25.txt        # 30 lines
    sbatch --account=def-czarnuch_gpu --array=1-30%8 \
           --export=ALL,RUNS_FILE=$PWD/runs25.txt run_hiride.slurm
    python hiride_collate.py --runs $SCRATCH/hiride2/runs --floor $SCRATCH/hiride2/results

After collating, regenerate `stats_final.json`, redraw the figure and drop "Blank cells were not
evaluated." from the caption. `fig_mechanism` now prints one line per still-missing cell, so the
caption and the figure cannot drift apart unnoticed.

**Not done.** The runs themselves; the cluster is the author's to drive. Nothing in the
manuscript depends on the six cells, so the current figure and caption are submittable as they
stand.

### 14.23 2026-09-22, wave 25 collected; the mechanism figure has no blank cells left

**Runs.** Array 22258854, 30/30 COMPLETED; analysis 22504185 (retag, collate, `hiride_stats.py
--boot 20000`, report), rsynced to `hiride2-results/`. `stats_final.json` 192 → 198 cells; the
pre-wave copy is kept as `stats_final_pre_w25.json`. Every one of the 192 existing cells is
identical in all fields (means, SDs, CIs), as the per-key bootstrap streams of §13.7 promise,
so no interval printed in the paper moved.

**The six cells (baseline configuration, 5 seeds, mean, CI over people):**

| | frame-random | block hold-out | cross-recording | cross-session |
|---|---|---|---|---|
| interior only, depth | **68.86** [62.5, 74.8] | 38.22 (wave 9) | **13.83** [8.5, 20.1] | 11.67 (wave 9) |
| interior only, colour | **91.38** [86.9, 95.1] | **98.63** [97.3, 99.5] | **62.18** [53.8, 70.4] | **17.24** [6.0, 30.0] |

Colour interior only under frame-random is below block hold-out, the only inversion in either
panel. It is seed instability, not a data effect: seeds split 99.9, 99.7 against 84.2, 88.1,
84.9, while block hold-out sits at 97.5 to 99.2. Depth under frame-random spreads the same way
(56.4 to 81.4). Across sessions colour loses almost nothing to the erosion (17.2 against 17.7
for the normalised person), depth about 2 pp (11.7 against 13.6).

**Knock-on 1, Fig. 3.** The paired block grew by 20 records (interior only now has both
modalities at every rung), so the colour-minus-depth means over all networks and manipulations
moved from 19.5 / 38.7 / 33.4 / 1.3 to **20.1 / 40.5 / 35.3 / 1.6 pp**. The old values are
reproduced exactly from `stats_final_pre_w25.json`, and the saturated count is still three.
Section V-A's sentence and `figs/fig1_collapse.pdf` updated; the collapse across sessions stands.

**Knock-on 2, Table III.** The depth mechanism table now carries the interior-only row
(68.86 ± 10.58, 38.22 ± 3.43, 13.83 ± 1.17, 11.67 ± 1.09), so it and Fig. 4 list the same
conditions. `hiride_report.py` gained `interior_only` in `COND_ORDER`; erode variants key as
`interior_only/e{N}` (hiride_keys) and cannot leak into the row. **SD convention:** the paper's
tables print the sample SD (n−1, `hiride_report.agg`), whereas `stats_final.json`'s
`frame_acc_sd` is the population SD; the two differ by √(5/4). The new row was computed from the
per-seed accuracies in `stats_final.json['conditions']` with n−1, after checking that the same
computation reproduces all 28 existing non-full depth cells of `tables.tex` exactly. The local
`tables.tex` predates the report change; the next analysis job regenerates it with the row.

**Unchanged, checked by extracted text:** Fig. 2 (ladder) and Fig. 5 (bits). Paper rebuilds at
16 pages, no overfull boxes.

### 14.24 2026-09-23, an external review of the manuscript, verified; text fixed, three reruns

**The review.** Eight comments from another model (GPT), passed on by the author with "do not
blindly accept". Each was checked against the code, the result JSONs and the paper before
anything changed. All eight diagnoses were right; three of its rewrites were wrong in detail, and
it missed as many instances again. The findings, with the evidence:

1. **Combination rule.** The paper said "averaging their class probabilities with equal weights"
   (Section IV-E, Table VI caption). Every combined number is `hiride_sequence.py:220`, a
   per-frame NORMALISED PRODUCT of (p+1e-12), then the sum rule over frames; 61.4 % reproduces
   from `sequence_cnxt-mean_R4_cross_session_gated.json` (geo, W=25, 0.6136). Now Eq. (1).
2. **Quantisation.** `quantise_depth` runs on the raw clipped depth (`hiride_train.py:614`)
   BEFORE `scale_remove` shifts and bilinearly resizes the person (`:318`, order=1); the mask is
   resized separately (order=0). The paper's 1-bit explanation ("a threshold at 3 m cuts a body
   whose median has been shifted to 3 m") had the order wrong and is also contradicted by the
   2-bit quantiser, whose levels share the 3 m boundary and keep 12.2 %. "The accuracy did not
   change" (2 bits) and "as accurate with 2 bits as with 16" were equivalence claims against a
   2-bit seed SD of 5.04. Not found by the reviewer: the within-session sentence "because depth
   values encode the distance of the person and the scene" described information the normalised
   person does not contain (median shifted to 3 m, background removed).
3. **"2.5 s".** Windows are 25 RETAINED frames (`windows()`), so gated windows skip excluded
   frames; 2.5 s held only without exclusions. Removed from the abstract, contributions,
   Discussion and Conclusion; Section IV-D now states the window rule exactly.
4. **Intervals.** Every reported interval was the MEAN OF FIVE PER-SEED ENDPOINTS
   (`hiride_stats.py`, `hiride_sequence.py`, `hiride_metric_floor.py`), and Section V-D did not
   say so. The text now describes that construction; the joint bootstrap below replaces it. The
   4.9 pp "standard error" treated 103 windows of 28 people as independent and was dropped; the
   9 pp binomial SE for 28 per-person decisions is kept and labelled binomial.
5. **Protocol partition.** The frame-random and block test sets differ (3,703 vs 3,724 frames,
   table under §8); the session step also changes 50 to 28 candidates, the test recordings and the
   training size. §8's "each step changes exactly one thing" is therefore wrong for two of the
   four steps, and the paper no longer calls the steps an additive decomposition. The gap sweep
   (byte-identical test frames) and the training-size step (same test set) remain controlled.
   R3 vs R4 does not "isolate the change of session": R3 trains on Still (posture, ~65 frames per
   person). The "bounding-box baseline" is 13 features (`hiride_prep.py:39`), 7 of them depth or
   image-edge contact; renamed the **mask-and-depth baseline** and defined feature by feature.
6. **Literature.** Line 411's "therefore do not show ... in other recordings" contradicted the
   Introduction's own MultiGait 65-77 % across sessions; rewritten. "Highest published" was
   already scoped to the standard protocol (Delécluse's 60.7 % states no protocol, Section VI-F),
   and the scope is now explicit ("at most 50.0 % in published studies that state this protocol").
7. **Equivalence and independence.** −0.4 pp [−18.4, +17.4] cannot show equality; "equally
   accurate", "the same as a pretrained network" and "interpretability did not require a loss of
   accuracy" are now "similar" with the interval stated. The independent-frames benchmark is a
   PLURALITY vote (`iid_ceiling`), compared with SUM-RULE accuracy: different rules, so the
   "recovered almost all of the improvement" and "limited by its confusion matrix" sentences were
   removed; the product-vs-sum comparison stays where it is like-for-like (Section VI-C,
   43.3 → 48.2 %).
8. **Ethics.** Unchanged; needs the author's records (committee, approval number, date, consent).

The same fixes went into the cover letter and the portal abstract in `SUBMISSION_CHECKLIST.md`.
Abstract 248 words (limit 250). Numeric tokens diffed before/after: only intended changes.

**Code (this commit).**
- `hiride_stats.joint_cluster_boot(parts, rng, n_boot)`: one resample of subjects per replicate,
  shared by all seeds, statistic = mean over seeds. Equals `cluster_boot` exactly for one seed
  (tested); raises if a replicate has no frame for some seed. Used for every cell interval
  (fields renamed `subj_ci_lo` / `subj_ci_hi`; `hiride_figures.py` updated; no old names kept),
  for a new `condition_contrasts` block (seed-pooled condition-vs-full, the source of the 6.9 pp
  [−0.9, +14.8] sentence), in `hiride_sequence.py` (window intervals and paired contrasts) and
  in `hiride_metric_floor.py`. Per-seed records keep their own per-seed `ci`.
- `hiride_sequence.window_spans`: duration of every decision window in median frame intervals of
  its recording (timestamp unit undocumented, so no unit is assumed), stored as `window_span`
  per W; raises if seeds decide on different windows.
- `hiride_errors.py`: `acc[m]["plurality"]`, the plurality of the observed frames of each window,
  the like-for-like partner of the i.i.d. ceiling.

**Reruns.** `bash submit_review_reruns.sh` on Nibi: four CPU jobs, 0 GPU-hours, same invocations
and output names as before (stats BIWI + TVRID + both metric floors; 12 sequence files; 4 error
files). Then `bash collect_review.sh`.

**When the files are back, in the paper.** Replace all 21 intervals with the joint ones: TVRID
(Section VI-A, `stats_tvrid.json` cells), 6.9 pp (`stats_final.json` `condition_contrasts`, R4
depth alexnet scale_removed), 19.0 and 28.1 % (`metric_floor.json`, `metric_floor_fbtest.json`),
the Section VI-C and VI-E window intervals and contrasts (`sequence_{alexnet,cnxt}-mean_R4_
cross_session_{gated,ungated}.json`, `ci` and `contrasts`), 25.9 % (`stats_final.json`, ConvNeXt
cell); restate Section V-D as the joint construction; redraw Figs 2 and 5 (bands); re-read every
"interval included / excluded zero" sentence. Add the observed plurality to Section VI-E and, if
it supports it, a like-for-like statement on dependence. Add the measured window duration to
Section IV-D.

### 14.25 2026-09-23, the review reruns collected; the paper updated; one more small job

**Collected.** The four jobs of §14.24 regenerated all 22 files (backups of the previous 20 in
`hiride2-results/pre_review/`). Every point estimate is identical to before; only intervals moved.
The one exception is the metric floor's permutation `null`, which changed in the fourth significant
figure in 13 of 60 entries (one frame of one shuffled-label draw: a random forest trained on
shuffled labels ties between classes, and its multi-threaded probability sum can break a tie
differently between runs). The null is not quoted in the paper.

**What the joint intervals changed.** They are narrower, as expected (TVRID frame-random
[57.1, 67.9] → [58.8, 66.3]; ConvNeXt 25.9 % [19.2, 33.0] → [19.6, 32.5]; the metric floors are
unchanged at one decimal because the forest's seeds barely differ). Every "includes / excludes
zero" statement about the window contrasts survives. One conclusion REVERSES: cross-session
condition-vs-full contrasts (CNN trained from scratch, baseline, `condition_contrasts`) now exclude
zero for the normalised person +6.9 pp [+2.8, +10.9], the normalised silhouette +6.3 [+2.2, +9.9]
and interior only +5.0 [+1.5, +8.4]; the person only, re-centred person and silhouette still
include zero. The joint interval is conditional on the five trained networks, so the variance of
the seed mean (per-seed SD over √5, from `conditions`) was added to the bootstrap variance as a
check: seed SDs are 0.75-1.21 pp for those three, and no interval changed side (only the 2-bit
contrast flips, seed SD 4.97, not discussed there). §8.3 / §13.11's withdrawn claim ("the only R4
contrast that excludes zero") is thereby superseded by a stronger one under the joint construction.

**Plurality, like for like (`errors_*_gated_mean.json`, W = 25).** Independent-frames plurality
30.9 / 51.5 / 49.4 % (CNN from scratch / anthropometric / pretrained CNN); observed plurality 28.3 /
42.7 / 46.0 %. Dependence costs the CNNs 2.6 and 3.4 pp but the anthropometric classifier 8.8 pp;
on the same windows the sum rule gives 27.6 / 48.2 / 47.8 %.

**Window duration (`window_span`, W = 25).** Walking, full-body: median 72.9 frame intervals, i.e.
7.3 s at 10 fps, quartiles 5.3-11.3 s, 90th percentile 12.8 s, max 17.7 s (103 windows).
Walking, no frame selection: median 2.75 s. Still, full-body: median 2.65 s. The old "2.5 s" was a
third of the real duration for the headline 48.2 % and 61.4 %.

**Paper.** All 21 intervals replaced from the files (formatted programmatically), Section V-D
describes the joint construction, Section VI-B states the three contrasts and the seed check,
Section VI-E has the like-for-like plurality, Section IV-D and the Discussion give the measured
duration, Figs 2 and 5 redrawn (narrower bands; Fig. 5 lost its 60 % tick). 16 pages after
tightening three new sentences. Numeric tokens diffed: only the intended changes.

**Still to do.** Table VII's two pre-registered tests (Section VI-H) quote intervals from
`hiride_aux.py` (distance input: "every confidence interval included zero", "±2.4 pp") and
`hiride_fuse.py` (oracle 7.7-9.0 pp, "excluded zero"), which still averaged per-seed endpoints.
Both now use `joint_cluster_boot`; `bash submit_review_aux.sh` (one CPU job) regenerates
`aux_dist.txt` and `fusion.json`, after which the distance sentence must be re-read, since
narrower intervals may no longer all include zero. Ethics statement still open.

### 14.26 2026-09-23, the pre-registered tests under the joint bootstrap; review closed

Job 22548444 (`submit_review_aux.sh`) completed; `aux_dist.txt` and `fusion.json` rsynced
(previous `fusion.json` in `pre_review/`). Point estimates identical; intervals narrower.

- **Distance as an extra input (Section VI-H, Table VII).** Mean changes unchanged (−0.58 pp size
  kept, −0.50 pp size removed; verdict NO EFFECT). "Every confidence interval included zero" is no
  longer true: across sessions the normalised person LOST 3.7 pp [−7.3, −0.3] with the distance,
  in line with the anthropometric classifier's finding that the distance identifies the recording.
  Upper limits are at most +2.2 pp under cross-recording (was +2.4) and +7.1 pp across sessions,
  both below the 10 pp gap the hypothesis had to explain. Text and the Table VII row updated.
- **Combination oracle.** Either-minus-metric 7.7 / 9.0 / 8.3 pp, all still excluding zero. One
  contrast changed side: the product rule (`geo`, the rule of Section IV-E) with the CNN trained
  from scratch on the normalised silhouette now beats the anthropometric classifier by +2.9 pp
  [+0.1, +5.8] at frame level (was [−2.8, +8.8]). The text now states it; "no comparable
  improvement" to the oracle's 7.7-9.0 pp still holds, and Table VII's row stands.

Paper builds at 16 pages, no overfull boxes; numeric diff shows only these changes. Every interval
in the manuscript now comes from `joint_cluster_boot`. Open: the ethics statement (author records)
and the papers commit (author to choose one commit or one per task).

### 14.27 2026-09-23, second review round (GPT), verified before acting

Nine points, each checked against the code and results. Seven held as stated, two in part:

- **Held, fixed.** (1) The frame-random split is 72/8/20 (`_policy_R0`: test 20 %, then validation
  10 % of the remaining 80 %), not 70/10/20, and block hold-out validation is the preceding 8 % of
  each recording; text and Table I corrected. (2) The permutation baseline shuffles labels over
  train, validation AND test rows (`hiride_train.py:1038`), not the training set alone. (3)
  Full-frame accuracy across sessions was 1.1-2.4 pp above the majority rate and the permutation
  baseline, not "within one point"; with joint intervals [2.7, 11.5] (depth) and [0.5, 12.5]
  (colour) that include both, the text now says no EVIDENCE of identity information rather than
  none retained. (4) Section VI-C said the anthropometric classifier was less accurate than the
  mask-and-depth baseline and the CNN within a session; it beats the baseline under every protocol
  (92.1 vs 89.4, 68.0 vs 17.7, 15.6 vs 8.5, 19.0 vs 5.4) and the CNN under block hold-out (68.0 vs
  62.3). (5) "The highest accuracies in Table VI, 45.3-50.0 %" contradicted the table's own 62.1 %,
  an error introduced in §14.24; now "highest published". (6) The plurality gap is not
  like-for-like after all: `iid_ceiling` weights people by retained frames, the observed accuracy
  by windows, and the confusion rows include frames outside complete windows. The text now reports
  the gaps descriptively and says they are not due to dependence alone. (7) 7.3 s is 73 frame
  intervals converted at the documented ~10 fps; now stated as approximate.
- **Held in part.** (8) The 9 pp binomial SE: GPT asked for it to be removed. Kept as a conditional
  illustration (one independent decision per person), dropped from the Table VI caption, and
  "differences of a few points are not meaningful" softened to "should be interpreted with
  caution". (9) Literature bound: body sentences now say "the studies that state this protocol";
  the abstract keeps its wording (word limit, and nothing cited contradicts it).
- **Open.** Ethics statement (author records).

Also corrected: the `_policy_cross` docstring's "R3->R4 isolates session+clothing".

**Build note.** On `/Volumes/Workspace` a file can be read before it is fully written: two builds
reported a damaged PDF and one a truncated `.aux` ("File ended while scanning use of
\@writefile"). Build in local scratch (`latexmk -outdir=<scratch>`) and copy the finished PDF
into `build/`. The paper stays at 16 pages with every float on its previous page; three rounds of
tightening recovered the lines this round added.

### 14.28 2026-11-28, paper 3 audited against paper 2; ten corrections to paper 2

**The audit.** Paper 3 (`papers/paper3/main.tex`, commit 915a1e7) was audited claim by claim
against the paper 2 manuscript, its result files, both handoffs and `siamese.py`: four lenses,
each re-checked by an independent skeptic, then a completeness pass. 180 findings, none refuted
(104 confirmed, 76 confirmed with a correction), 36 added. Reports are in
`hiride2-results/paper3-audit/` (`paper3_audit_digest.md`, `paper3_audit_full.md`,
`audit_final.json`). Paper 3's own experiments cannot be reported as they stand; see
`PAPER_HANDOFF.md` and the audit for why (depth input is a distance band with no person mask and
median overlap 0.0 with the person on first-session frames, model selected on the test
identities, mAP with a chance level of 57.0 %, depth and colour not on one pipeline).

**Corrections to paper 2 found on the way (papers e5324f1, the single commit of that day, on top
of d3b666c, which commits the state of 18 to 23 September; e5324f1 replaced f856a2a).** Each was checked at source and then by two independent reviews
(`hiride2-results/paper3-audit/paper2_fix_check.json`). No result, interval or conclusion
changed; the abstract is unchanged (248 words); 16 pages, every float on its previous page.

1. **74 % is NOT a rate of clipped bodies. Do not reintroduce it** (this handoff still says so at
   lines 83, 314, 2825, 2830; those are superseded). 74 % = 1 − 2,933/11,446, the share of all
   Walking frames that are not eligible full-body frames. Measured: 5,642 of 11,446 Walking frames
   eligible (49.3 %); of those 47.8 % touch the bottom row and 52.0 % are full-body, so 48 % of
   the frames analysed cut off part of the body. The bottom-row rate over all 11,446 frames was
   never measured. "Most walking frames show a clipped body" became "about half of the test
   frames".
2. **Munaro et al.'s point-cloud matching does not use colour** (ICRA 2014, Fig. 1 caption;
   Table I, Test-Walking: Skeleton 21.1 / 39.3, PCM+Skeleton 27.4 / 42.9). §14.20 and the
   checklist called 42.9 % colour-based on the strength of the "RGB-D" label in Haque et al.'s
   table. Now quoted as depth-only in Related Work. Not added as a row of Table VI: one row costs
   a page (see the layout note). 50.0 % remains the highest published value.
3. **Ground plane.** "Could be read for only 0.5 % of frames" implied a dataset defect; it was the
   `sibling()` file-name bug (§13.16). Now "Our software loaded the ground-plane estimates for
   only 0.5 % of frames" and "Where the ground plane was not loaded, the vertical axis of the
   camera serves as the vertical direction".
4. **Table V printed population SDs** (`frame_acc_sd` in `stats_final.json` is ddof=0); Tables II
   to IV print sample SDs. Now 1.10, 1.57, 2.08, 1.53, 1.49, 1.65. Its last row is labelled
   "no augmentation".
5. **Surface normals: 13.0 → 6.7 %, not 13.7 → 6.4 %** (§12.2's table and §14.19 are superseded).
   Cells `scale_removed/f10` and `scale_removed/f10/nrm`, five seeds; both use the median of 10
   neighbouring frames as input, which the row now says.
6. **Scratch CNN, improved configuration:** inputs span 17.9–19.9 % (re-centred person 19.85), and
   the 2-bit input was never run for it.
7. **Two anthropometric single-frame values are both right:** 19.0 / 28.1 % from
   `hiride_metric_floor.py`, 18.8 / 28.9 % from `hiride_sequence.py`, which refits the forest with
   each CNN seed and, with full-body selection, also restricts the training frames (+0.8 pp).
   The text now says so.
8. **"Approximately 65 frames per person"** is the training count under cross-recording (1,820/28);
   the Still recordings hold about 140 per person.
9. **Clothing:** the dataset says most subjects are dressed differently; "mostly in different
   clothing" at the two dataset descriptions, the Discussion and the Conclusion (not the abstract).
10. **The improved configuration also mirrors training images** (`_aug`, p = 0.5); "random shifts"
    became "augmentation" after the definition.
Also: excluded Training frames are 22.5 %, not 22 %.

**Checked and left unchanged.** Stature SD between people: 105 mm (slope analysis) against 97 mm
in `metric_check.json` (another estimator). Hafner et al.'s co-author is printed "Bhuyian" in the
article. ConvNeXt pages follow the IEEE record.

**Open for paper 2.** (1) RESOLVED the same day, see §14.29: the depth-range values 13.9, 14.3
and 11.4 % in Table VII had no surviving run anywhere and were re-measured as wave 26. (2) Table VI could carry Munaro's PCM+Skeleton row if two lines are
freed elsewhere (author's choice). (3) `build/latex_source.zip` dates from 16 September and must
be regenerated before upload. (4) Ethics statement, as before.

**Layout note.** The manuscript has zero slack: the reference heading sits on the last lines of
page 15, and bibliography entry [44] moves to page 17 as a unit if one line is added anywhere on
pages 3 to 15. Make every edit line-neutral and rebuild before judging it.

### 14.29 2026-11-28, wave 26: the depth range around the person re-measured; plates; access to Nibi

**Why.** Table VII of the manuscript quoted 13.9, 14.3 and 11.4 % for narrowing the depth range
from 6,000 to 300 mm (§11.1c, §12.2). No run with a narrowed range survived: none in the live
runs folder, none in the three archived tarballs, all 536 live runs that record the setting had
6000.0, and no job log mentioned the option. Cause: before fd62aa7 (20 August) the file name had
no `_slab` token, so the sweep of 18 to 19 August was written onto the names of the reference
cells. The middle width was never recorded.

**Wave 26** (`make_runs.py --wave 26`, `submit_wave26.sh`, toolbox 0fd04ec lineage): cross-session,
depth, normalised person, baseline configuration, `--depth-slab-mm` 1200 / 600 / 300, five seeds,
single frames, every line `--skip-existing`. Jobs 28968872 (15 cells, all COMPLETED, 2 to 5 min
each, about 0.8 GPU-hours) and 28968873 (analysis). Reviewed before submission by two independent
passes: file names and statistics keys cannot collide with the reference, and the defaults equal
those of the reference cell. Environment unchanged since the reference cells were written (venv
of 19 August, TensorFlow 2.15.1).

| range | mean of 5 seeds | SD (n-1) | interval over people | difference from 6,000 mm, same frames |
|---|---|---|---|---|
| 6,000 mm (reference) | 13.62 % | 1.49 | [9.7, 17.8] | |
| 1,200 mm | 14.48 % | 3.56 | [10.4, 18.9] | +0.86 pp [-2.2, +4.0] |
| 600 mm | 12.10 % | 2.50 | [8.5, 16.1] | -1.52 pp [-5.3, +2.1] |
| 300 mm | 12.45 % | 1.45 | [9.2, 16.0] | -1.17 pp [-4.5, +2.1] |

No narrowed range improved accuracy; every paired interval includes zero, also when the variance
between seeds is added. The whole +0.86 pp at 1,200 mm comes from one seed (+7.37 pp). Files:
`wave26_paired.json` (from `hiride_w26_paired.py`, the pairing on identical test frames with the
joint bootstrap) and `stats_wave26.json` (201 cells: the 198 of `stats_final.json`, identical
field for field, plus three), both in `$SCRATCH/hiride2/results` and copied to `hiride2-results/`.
**`stats_final.json` was NOT replaced.**

**Manuscript (papers e5324f1).** The row now reads "For single frames, narrowing the depth range
from 6,000 to 1,200, 600 and 300 mm, which increases contrast, gave 14.5, 12.1 and 12.4 % against
13.6 %, and every paired difference had an interval that included zero". "For single frames"
is needed because the row's first sentence is about inputs formed from ten frames (reference
13.0 %). The clause "consistent with batch normalisation compensating for a linear rescaling of
the input" is gone: the option rescales only the valid person pixels about the person's median by
6000/width and clips them; background and invalid pixels do not change (`hiride_train.py`
295-312), so the input as a whole is not linearly rescaled.

**Not done, deliberately.** (1) A same-batch re-run of the reference into a separate folder: needed
only before claiming a DIFFERENCE from 6,000 mm, and the result is a null. (2) A block hold-out
version of the sweep (15 more cells): optional; within a session depth precision does matter
(43.1 against 33.6 %), so the row must stay scoped to the cross-session protocol. (3) The share of
person pixels clipped at 300 mm was not measured (window of 150 mm either side of the median
against a median body extent of 419 mm), so the manuscript does not mention clipping.

**Before any figure regeneration from a statistics file that contains wave 26:** `fig_bits` in
`hiride_figures.py` selects cells by `base_condition == "scale_removed"`, which the three new
cells share; it keeps the reference today only by a tie-break. Exclude `/slab` conditions first.
Also noted by the pre-flight review and not fixed: `run_tag` has no token for
`--depth-encoding depth_sil`, and `--skip-existing` tests only that the json exists.

**Background plates (`plates_meta.json`, read on Nibi).** Pixels never seen without the person:
Still median 1.88 %, max 8.21 %; Training and Walking 0 % in every recording. With depth pixels
never observed with a valid value: Still median 21.28 % (max 29.38), Walking 10.70 % (15.92),
Training 6.66 % (8.29). All are filled from the global plate, the per-pixel median over ALL
recordings of both rooms; 1.17 % of the global depth plate has no value in any recording and
takes the plate's own median depth (`hiride_train.py` 641-653). The comment in
`hiride_plates.py` that "BIWI is one room with a fixed camera" is wrong for the second session.
The manuscript's definition of the background plate no longer says that no outline of the person
remains; it states the fill with 2 % and 21 %. The 38.6 % cross-recording result is tested on
Walking plates, which have no person-shaped fill.

**Reference cell check.** Seeds 1 and 2 of the 6,000 mm reference both score 709 of 5,642. They
are different runs: their predictions differ on 5,522 frames.

**Access to Nibi from the agent (author's decision, 2026-11-28).** The agent may connect itself.
A background master connection with keep-alives survives; one opened as an interactive session
or without keep-alives dropped twice within the hour. Recipe, run in a visible terminal tab:
an askpass helper that answers only the Duo prompt with option 1 (the author approves the push),
then `SSH_ASKPASS_REQUIRE=force SSH_ASKPASS=<helper> ssh -M -S ~/.ssh/cm-nibi -o ControlPersist=6h
-o ServerAliveInterval=30 -o ServerAliveCountMax=6 -f -N nibi.alliancecan.ca`, and every command
through `ssh -S ~/.ssh/cm-nibi nibi.alliancecan.ca ...`. The author wants every command and its
output visible in the terminal panel. The rule that every batch states its cells and GPU-hours
before submission stands.

**Paper 3.** Plan and implementation spec are in `hiride2-results/paper3-audit/`
(`paper3_design_panel.json`, `paper3_code_spec.json`): identity-disjoint re-identification built on
this pipeline with new `hiride3_*` files only, results under `$SCRATCH/hiride3`.
