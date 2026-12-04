"""Paper 3: depth against colour for people absent from training, with a Siamese network, in
the open set (people who were never enrolled must be rejected).

BIWI RGBD-ID with paper 2's prepared data, read through paper 2's own loader (nothing of
paper 2 is changed). Train on the 22 people who have one session, test on the 28 who have
two. Depth and colour go through one pipeline; only the modality differs.

Networks (--net). All are Siamese in the broad sense (Wang and Gupta 2015; Zheng, Yang and
Hauptmann 2016): branches with shared weights compared by a distance, here paper 2's
ConvNeXt-Tiny, Dropout 0.3, a bias-free layer to 256 features and batch normalisation. They
differ only in the loss that compares the branches (identity has none). In training a
bias-free classifier of the training people follows the batch normalisation, and its
cross-entropy on identities (label smoothing 0.1) is added to each network's own loss with
equal weight. A person's prototype is the mean of the L2-normalised batch-normalised features
of its enrolment frames. siamese, pairbce and contrastive are the pair-loss networks.
    siamese  the batch normalisation has no shift or scale (in training every feature has zero
             mean and unit variance over the batch; at test the moving averages are used).
             The L2-normalised features of the twins are joined by a weighted L1 distance and
             a sigmoid, the probability that the two images show one person (Koch et al.
             2015). Its logit is b + sum_k w_k |f1_k - f2_k| with every weight w_k at most 0
             (the weights start at minus the absolute value of their default initialisation,
             and after every training step each positive weight is set to 0), so a difference
             between the twins never counts as evidence of one person. It is trained with
             binary cross-entropy on every pair of each batch, same-person and
             different-person pairs weighted equally. The network is thus trained, as in Zheng
             et al. (2017), with a verification loss and an identification loss. A probe is
             scored against a person by the logit for the pair (probe, prototype).
    triplet  the 256 features before the batch normalisation (BNNeck: scale, no shift) are
             L2-normalised and trained with the batch-hard triplet loss (cosine, margin 0.3);
             a probe is scored by the cosine to the prototype.
    pairbce  as triplet (BNNeck, cosine scoring), but its own loss is the binary cross-entropy
             on every pair of each batch, same-person and different-person pairs weighted
             equally, of the logit 10 (cos - 0.35) of the two L2-normalised batch-normalised
             features: a pair loss with a fixed boundary and no learnt head (Yi et al. 2014).
             0.35 is a rounded boundary between the midpoints of the median cosines of
             same-person and different-person frame pairs of the held-out training people
             under the triplet network (pilot, depth): 0.34 at epoch 5 (medians 0.62 and
             0.06) and 0.38 at epoch 20. The scale 10 gives the epoch-5 medians probabilities
             of about 0.94 and 0.05, so a pair near its label stops pulling.
    contrastive  as triplet (BNNeck, cosine scoring), but its own loss is a contrastive loss
             (Hadsell et al. 2006) on the L2-normalised batch-normalised features with cosine
             distance d: for each image of the batch, its farthest same-person image pulls
             while d > 0.5 and its nearest different-person image pushes while d < 0.8. The
             two margins lie half the triplet margin on either side of the boundary
             1 - 0.35 = 0.65. Unlike the triplet loss, each pair is judged on its own against
             a fixed distance, not against the other pair.
    identity  as triplet (BNNeck, cosine scoring), with no loss of its own: only the
             cross-entropy on identities. It shows what the identity loss alone gives.
    pairbce-f  pairbce's loss on the L2-normalised features before the batch
             normalisation, where triplet's loss acts; the rest as pairbce. It separates the
             effect of the loss from the effect of the features it acts on.
identity and pairbce-f are ablations.
The pilot runs on the 22 training people choose each network's training length E and say
which network identifies better there.

Open-set identification (reject). The 28 test people form 4 groups of 7; in each split the
other 21 are enrolled and the 7 are never enrolled, so every person is unknown once. A probe
is accepted when its best score exceeds a threshold, and identified when it is also named
correctly. Each split's threshold is set on the never-enrolled probes of the other splits of
the same network, never on its own. With the two-session fold networks each of a fold's 7 is
never enrolled in turn, the gallery is the other 6 and 15 single-session people the network
never saw (21, as above), and the threshold comes from the other turns of the same fold
network. Reported: rank-1 among the enrolled (identification without rejection), the AUROC
of enrolled against never-enrolled probes, and the true-positive identification rate (TPIR)
at false-positive identification rates (FPIR) of 1% and 10% with the FPIR reached, a 95%
interval from resampling people with every threshold set again, and points of the DET curve.

On Nibi, from ~/projects/def-czarnuch/chenzz/toolbox:
    mkdir -p $SCRATCH/paper3/logs
    for g in all inputs rgbmask folds folds43; do python paper3.py runs $g --net siamese; done \
        > $SCRATCH/paper3/runs_siamese.txt
    sbatch --array=1-$(wc -l < $SCRATCH/paper3/runs_siamese.txt) \
           --export=ALL,RUNS=$SCRATCH/paper3/runs_siamese.txt \
           --output=$SCRATCH/paper3/logs/%x_%A_%a.out run_paper3.slurm
    # when the jobs have finished (S is the other networks' E):
    python paper3.py pilot --out $SCRATCH/paper3/runs                          # E of each network
    python paper3.py table --out $SCRATCH/paper3/runs --E <E> --E-siamese <S>  # rank-1 among 28
    python paper3.py folds --out $SCRATCH/paper3/runs --E <E> --E-siamese <S>  # two-session training
    python paper3.py reject --out $SCRATCH/paper3/runs --E <E> --E-siamese <S> # open-set identification
    python paper3.py pairs --out $SCRATCH/paper3/runs --E <E> --E-siamese <S>  # random pairs
    python paper3.py pairs --out $SCRATCH/paper3/runs --E <E> --folds          # ... fold networks
    python paper3.py winpairs --out <folder> --E <E> --prep $SCRATCH/hiride2/prep  # window against window
    python paper3.py winpairs --out $SCRATCH/paper3/runs --E <E> --prep $SCRATCH/hiride2/prep \
        --partners casia-only,casia-joint [--folds]  # depth + measurements + a silhouette network
    python paper3.py view --out $SCRATCH/paper3/runs --prep <prep> --E <E>     # view-matched prototypes
CASIA-B pretraining (depth, normalised silhouette): first, once, on the login node,
    python paper3.py casia --zip ~/nearline/def-czarnuch/chenzz/rawdata/casia_b/GaitDatasetB-silh.zip \
        --out $SCRATCH/paper3/runs
then the runs of group casia, then those of casiaft (and scratch, then scratchft; joint needs
only the file); table and pairs score casia, casia-only, casia-joint and the scratch networks
against triplet, and scratch-casia and scratch-casia-only also against scratch.
Without --E-siamese only the triplet networks are scored; with it every other network is
scored at S and compared with the triplet network. table, folds and reject also take
--prep $SCRATCH/hiride2/prep with:
    --unit window | recording   decide over 25 probe frames (an incomplete last window is
                                dropped) or over the whole recording, by averaging the scores
    --full-body                 probes only where the mask touches neither image edge
    --measure                   add paper 2's twelve body measurements (ten lengths, a surface
                                area and a volume; z-scored with the 22 training people,
                                Euclidean distance, median prototype): each matcher's scores
                                are standardised over the 28 candidates per probe and added,
                                so no weight is chosen
    --measure-on full-body      the measurements only from frames with the whole body in view
                                (gallery prototypes and probe frames); a probe frame cut by the
                                image edge keeps the network's score alone
    --measure-match nearest     each probe frame against the mean distance to a candidate's
                                NEAREST_K closest enrolment frames instead of their median
    --measure-weights two-day   each measurement weighted by one over its spread between the two
                                sessions, learnt from the two-session people outside the probe
                                person's fold (the 4 folds of 7 of the fold experiment), so a
                                measurement that changes between days counts less; the probe
                                person is never used, the network is unchanged; with
                                --measure-on full-body (weights learnt on full-body frames);
                                not for reject
    --net-weights two-day       the same rule for the network's 256 features (table and
                                ensemble, main cosine networks): each feature weighted by one
                                over its spread between a second-session frame and the person's
                                first-session prototype in the two-session people outside the
                                probe person's fold, then the cosine of the weighted features
                                (equal weights give the plain cosine); the network is not
                                retrained
    --net-project two-day       instead, remove from the network's features the main directions of
                                the day change (day_directions), learnt from the two-session
                                people outside the probe person's fold; how many (NAP_R) is chosen
                                inside those people (nap_choice), never on the fold's own; then
                                the cosine; table and ensemble, main cosine networks
    --measure-on clip           paper 2's twelve on frames with the whole body in view; its
                                crown-anchored bands on frames whose crown is in view but whose
                                feet are cut, each band only where it lies wholly above the
                                lowest visible point; nothing where the crown is cut; 0.0 read
                                as not measured; each column scaled by the 22's pooled
                                within-person SD; distance over the columns the probe and every
                                candidate have
    python paper3.py grid --out <folder> --prep $SCRATCH/hiride2/prep --E <E>
                                every combination of those options (probes all or full-body x
                                measurements none, every frame, full-body frames, alone, by clip or
                                by clip alone x frame, window, recording), same and cross, per
                                person with people and seeds resampled, each minus the network on
                                single frames, and by clip (alone) minus full-body frames (alone),
                                paired; explored on the test people, so reported whole
    python paper3.py ensemble --out <folder> --E <E> [the options above]
                                each complete group of SEED_GROUPS (seeds 0-4, 5-9) of the
                                triplet network scored as one network (standardised scores
                                summed), per person, against the mean of its own single seeds;
                                verdict by the rule fixed before the results
reject --rule tnorm also takes --measure / --measure-only (each matcher, network and body
measurements, is T-normed by the probe unit's scores against the 22 and the T-scores are
added; a frame without a measurement is left out of its unit) and --ensemble; every run
scores the network alone beside it on the same files, splits and units, and reports the
AUROC with an interval resampling people and seeds, probe-to-person verification (every unit
against all 28 enrolled: AUROC, EER, per-person rank-1), and each scoring minus the network
alone. TPIR thresholds: each split's from the never-enrolled probes of the other splits.

Runs (python paper3.py runs <group> --net triplet | siamese | pairbce | contrastive | identity |
pairbce-f; the lists of the other networks leave out the untrained runs, which have no loss of
their own):
    all     30  pilot 6 (folds 0 to 2 inside the 22, normalised person, seed 0); main 20
                (depth and colour x full frame and normalised person x seeds 0 to 4);
                untrained 4 (the same cells, ImageNet weights, no training)
    inputs  60  paper 2's other input manipulations (person only, person removed with a hole
                or the background plate, person re-centred, silhouette, normalised
                silhouette, interior only), 5 seeds each as in paper 2
    cohort  20  no training: the 22 training people embedded with each main network's weights at
                epoch 5, the known strangers that reject --rule tnorm compares against; each
                cohort run stores the matching features (cohort_ files) and the features
                before the batch normalisation (cohortf_ files)
    cohortdepth 20  as cohort, depth only, with the weights at epochs 5 and 10
    depth   10  main runs of depth only (full frame and normalised person, seeds 0 to 4), for
                the ablation networks
    rgbmask 15  colour person only, normalised person and interior only, cut out with the mask
                computed from the colour image (paper 2's rgbseg shards), 5 seeds
    folds43 40  arm two22: the 21 from both sessions plus the 22 single-session people (as many
                frames each as the median of the 21), so 43 people; score with folds --gallery7
    folds   80  two-session training: the 28 in 4 folds of 7; a network trained on the other
                21 from the first session only (arm one) or from both sessions (arm two),
                equal frames per person, depth and colour, normalised person, 5 seeds; the
                7 are matched among 28 candidates (themselves and 21 of the 22)
    casia    6  CASIA-B pretraining, triplet, depth normalised silhouette (sil_scaled), seeds 0
                to 4, CASIA_E epochs with weights and embeddings of the 28 after each (the
                network casia-only): 124 people, normal walks against bag and coat walks in
                every batch, half the frames cut at the bottom (casia_set); and ImageNet alone
                on the silhouettes (untrained, seed 0)
    casiaft  5  the main runs of the normalised silhouette, seeds 0 to 4, each starting from
                the CASIA-B network of its seed after CASIA_E epochs (the network casia)
    scratch 10  paper 2's CNN trained from scratch (AlexNet's five convolutional blocks, row-wise
                pooling, random weights) on the normalised silhouette, seeds 0 to 4: CASIA-B
                pretraining as group casia but SCRATCH_CASIA_E epochs with checkpoints 2, 5
                and SCRATCH_CASIA_E (the network scratch-casia-only); and the main runs (scratch)
    scratchft 5 the main runs of that CNN, each starting from the CASIA-B network from scratch
                of its seed after SCRATCH_CASIA_E epochs (the network scratch-casia)
    joint    5  CASIA-B's 124 people and the 22 together, triplet, normalised silhouette, from
                ImageNet, seeds 0 to 4 (the network casia-joint): every batch draws its 8 people
                from all of them alike (no order, so nothing learnt from one set is trained away
                by the other), CASIA-B's frames as casia_set; an epoch is all their frames // 32
                steps; CASIA_E epochs with weights and embeddings of the 28 after each
Every trained run but the CASIA-B ones (CASIA_E epochs, checkpoints 1 to CASIA_E, casia-only and
casia-joint scored at CASIA_E; from scratch SCRATCH_CASIA_E epochs, scratch-casia-only scored at
SCRATCH_CASIA_E) trains 20 epochs and keeps weights and embeddings after 5, 10, 15 and 20;
a Siamese run stores its head with every embedding file. A run whose last file exists is
skipped; nothing is overwritten.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

VAL_SALT = "paper3-val-2026-11-28"
TEST_SALT = "paper3-test-2026-11-28"
CKPTS = (5, 10, 15, 20)
P_PEOPLE, K_FRAMES = 8, 4          # a batch holds 8 people with 4 frames each
MARGIN, LR, SHIFT, DIM = 0.3, 1e-4, 8, 256
PAIR_NETS = ("siamese", "pairbce", "contrastive")
ABLATION_NETS = ("identity", "pairbce-f")
OTHER_NETS = PAIR_NETS + ABLATION_NETS
PAIR_S, PAIR_COS = 10.0, 0.35
POS_MARGIN, NEG_MARGIN = 1 - PAIR_COS - MARGIN / 2, 1 - PAIR_COS + MARGIN / 2
GAP = 150                          # pilot probes start 150 frame numbers after the gallery
WINDOW = 25                        # probe frames per decision with --unit window
NEAREST_K = 5                      # enrolment frames per candidate with --measure-match nearest
NAP_R = (0, 1, 2, 3, 4, 5, 6, 8, 10)   # day-change directions --net-project two-day chooses among
NAP_CHOSEN = {}                    # (fold, directions chosen): count, printed by table
N_BOOT = 20000
SEQ_A, SEQ_STILL, SEQ_WALK = "Training", "Testing/Still", "Testing/Walking"
NET = "imagenet"                   # the initialisation of the trained networks
MODALITIES = ("depth", "rgb")
INPUTS = ("full", "scale_removed")  # paper 2's names: full frame, normalised person
# paper 2's other input manipulations (its section on input manipulations): person only, person
# removed (hole), person removed (background plate), person re-centred, silhouette, normalised
# silhouette, interior only (mask eroded by 2 pixels, paper 2's loader default). The two
# silhouettes come from the mask alone, so they are the same for both modalities and run once.
MANIP = {"depth": ("person", "bg_hole", "bg_plate", "person_centred", "silhouette", "sil_scaled",
                   "interior_only"),
         "rgb": ("person", "bg_hole", "bg_plate", "person_centred", "interior_only")}
ALL_INPUTS = INPUTS + MANIP["depth"]
PRE_NETS = ("casia", "casia-only", "casia-joint")  # CASIA-B pretraining, then the 22 (casia); pretraining
                                   # alone (casia-only); CASIA-B's people and the 22 in the same batches (casia-joint)
CASIA_FILE = "casia_b.npz"         # CASIA-B's silhouettes in one file, in --out (paper3.py casia)
CASIA_VIEWS = ("000", "018", "036", "054", "126", "144", "162", "180")   # not the side views 072-108,
                                   # which BIWI rarely shows; both ends of the circle, so front or back does not matter
CASIA_PER_WALK = 8                 # eligible frames per walk and view, spread over the walk
CASIA_E = 2                        # pretraining epochs (an epoch is frames // 32 steps)
CUT = (0.55, 0.95)                 # half the CASIA-B frames keep only this share of the person's height
SCRATCH_NETS = ("scratch", "scratch-casia", "scratch-casia-only")   # paper 2's CNN trained from scratch:
                                   # on the 22; CASIA-B pretraining, then the 22; the pretraining alone
SCRATCH_CASIA_E = 10               # its CASIA-B pretraining epochs (from scratch, so more than CASIA_E)
PROTOCOLS = {                      # name: (gallery sequence, probe sequence)
    "same": (SEQ_STILL, SEQ_WALK),          # same session, primary
    "cross": (SEQ_A, SEQ_WALK),             # across sessions, primary
    "cross_still": (SEQ_A, SEQ_STILL),
    "same_reversed": (SEQ_WALK, SEQ_STILL),
}


# ----------------------------------------------------------------------------- people and frames

def hash_order(ids, salt):
    """People ordered by the 8-byte BLAKE2b digest of 'salt|id', ties by id."""
    key = lambda s: (hashlib.blake2b(f"{salt}|{s}".encode(), digest_size=8).digest(), s)
    return sorted(ids, key=key)


def spread(n, m):
    """m positions spread evenly over n: floor((2i + 1) n / (2m))."""
    return [((2 * i + 1) * n) // (2 * m) for i in range(m)]


def load_prep(prep):
    from hiride_data import load_manifest, eligible_mask
    man = load_manifest(os.path.join(prep, "manifest.npz"))
    cues = np.load(os.path.join(prep, "cues.npz"), allow_pickle=False)
    keep = eligible_mask(cues["cues"], [str(f) for f in cues["feats"]])
    return man, keep


def people(man):
    """(22 single-session people, 28 two-session people)."""
    a = set(man["subject"][man["seq"] == SEQ_A].tolist())
    b = set(man["subject"][man["session"] == "B"].tolist())
    return sorted(a - b), sorted(a & b)


def rows_of(man, keep, subj, seq):
    """Eligible manifest rows of one person in one sequence, in frame order."""
    r = np.where(keep & (man["subject"] == subj) & (man["seq"] == seq))[0]
    return r[np.argsort(man["frame"][r], kind="stable")]


def val_folds(train22):
    order = hash_order(train22, VAL_SALT)
    return [order[k::5] for k in range(5)]          # sizes 5, 5, 4, 4, 4


def test_folds(test28):
    order = hash_order(test28, TEST_SALT)
    return [order[k::4] for k in range(4)]          # 7 each


def distractors(train22):
    """The 21 of the 22 single-session people who join the gallery of the fold experiment."""
    return hash_order(train22, TEST_SALT + "-distractors")[:21]


def pilot_split(man, keep, subj):
    """Held-out person of the pilot: gallery = first half of the eligible Training
    frames; probes = frames of the last fifth more than GAP frame numbers later."""
    r = rows_of(man, keep, subj, SEQ_A)
    g = r[:len(r) // 2]
    tail = r[(len(r) * 4) // 5:]
    p = tail[man["frame"][tail] > man["frame"][g[-1]] + GAP] if len(g) else tail[:0]
    return g, p


def training_people(man, keep, a):
    """{person: [rows of one session] or [rows of session 1, rows of session 2]}."""
    train22, test28 = people(man)
    if a.kind in ("main", "pilot", "joint"):
        held = set(val_folds(train22)[a.fold]) if a.kind == "pilot" else set()
        return {s: [rows_of(man, keep, s, SEQ_A)] for s in train22 if s not in held}
    held = set(test_folds(test28)[a.fold])
    out, bs = {}, []
    for s in [s for s in test28 if s not in held]:
        A = rows_of(man, keep, s, SEQ_A)
        B = np.concatenate([rows_of(man, keep, s, SEQ_STILL), rows_of(man, keep, s, SEQ_WALK)])
        b = (min(len(A), len(B)) // 2) * 2          # equal frames per person in both arms
        bs.append(b)
        out[s] = ([A[spread(len(A), b)]] if a.arm == "one"
                  else [A[spread(len(A), b // 2)], B[spread(len(B), b // 2)]])
    if a.arm == "two22":     # arm two plus the 22 single-session people, as many frames each
        m = int(np.median(bs))
        for s in train22:
            A = rows_of(man, keep, s, SEQ_A)
            out[s] = [A[spread(len(A), min(m, len(A)))]]
    return out


def eval_rows(man, keep, a):
    """(rows to embed, role per row): pilot gallery 'g' and probes 'p'; every eligible frame
    of the 28 test people; or, for a fold, the first session of its 28 candidates and the
    second session of its 7 test people."""
    train22, test28 = people(man)
    if a.kind == "pilot":
        rows, role = [], []
        for s in val_folds(train22)[a.fold]:
            g, p = pilot_split(man, keep, s)
            rows += [g, p]
            role += ["g"] * len(g) + ["p"] * len(p)
        return np.concatenate(rows), np.array(role)
    if a.kind in ("main", "casia", "joint"):
        r = np.where(keep & np.isin(man["subject"], test28))[0]
    else:
        held = test_folds(test28)[a.fold]
        cands = held + distractors(train22)
        r = np.where(keep & ((np.isin(man["subject"], cands) & (man["seq"] == SEQ_A))
                             | (np.isin(man["subject"], held) & (man["session"] == "B"))))[0]
    return r, np.array(["-"] * len(r))


# ----------------------------------------------------------------------------- model and training

def build(ch, size, n_classes, pretrained, net, scratch=False):
    """Paper 2's ConvNeXt-Tiny (1-channel stem for depth, row-wise pooling), or with scratch paper
    2's CNN trained from scratch (AlexNet's five convolutional blocks with batch normalisation,
    row-wise pooling, random weights), then Dropout 0.3
    and a bias-free layer to 256 features: the branch. Batch normalisation and a bias-free
    classifier of the training people follow it. Returns (model, head, model of the pooled
    backbone features); the model's outputs are [branch features, batch-normalised features
    (the matching features), logits of the classifier]. Siamese: the batch normalisation has
    no shift or scale, and the head is one unit on |f1 - f2| of the L2-normalised matching
    features with weights at most 0, so its output, the logit of the same-person probability,
    is its bias minus a weighted L1 distance. ImageNet features of depth images share one
    dominant direction, which the batch normalisation removes from each training batch; the
    pair loss alone has a constant optimum (ln 2) with every embedding equal, and the
    classifier's loss gives every image a gradient towards its own person, away from that
    optimum. Triplet, pairbce and contrastive: the batch normalisation is BNNeck (scale, no
    shift), and there is no head."""
    import tensorflow as tf
    from hiride_train import build_alexnet, build_convnext
    L = tf.keras.layers
    base = (build_alexnet((size, size, ch), 2, head="stripe") if scratch
            else build_convnext((size, size, ch), 2, pretrained=pretrained, head="stripe"))
    pooled = [l for l in base.layers if isinstance(l, L.Dropout)][0].input
    x = L.Dropout(0.3)(pooled)
    f = L.Dense(DIM, use_bias=False, name="emb")(x)
    if net == "siamese":
        bn = L.BatchNormalization(center=False, scale=False, dtype="float32", name="bn")(f)
        head = L.Dense(1, dtype="float32", name="head")
        head.build((None, DIM))
        head.kernel.assign(-tf.abs(head.kernel))
    else:
        bn = L.BatchNormalization(center=False, name="bnneck")(f)
        head = None
    logits = L.Dense(max(n_classes, 1), use_bias=False, dtype="float32", name="cls")(bn)
    return tf.keras.Model(base.input, [f, bn, logits]), head, tf.keras.Model(base.input, pooled)


def keep_distance(head):
    """Set every positive weight of the Siamese head to 0: the projection after each optimiser
    step, which keeps the head's logit its bias minus a weighted L1 distance."""
    import tensorflow as tf
    head.kernel.assign(tf.minimum(head.kernel, 0.0))


def match_features(model):
    """The features a network matches with: the batch-normalised ones (model output 1)."""
    return lambda x: model(x, training=False)[1]


def pair_loss(f, y, head):
    """Binary cross-entropy on every pair i < j of the batch, with the mean over same-person
    pairs and the mean over different-person pairs weighted equally. The logit is the Siamese
    head on |f1 - f2| of the L2-normalised features, or without a head (pairbce)
    PAIR_S (cos - PAIR_COS) of the two L2-normalised features."""
    import tensorflow as tf
    f = tf.math.l2_normalize(tf.cast(f, tf.float32), axis=1)
    if head is None:
        z = PAIR_S * (tf.matmul(f, f, transpose_b=True) - PAIR_COS)
    else:
        z = head(tf.abs(f[:, None, :] - f[None, :, :]))[..., 0]
    same = tf.cast(tf.equal(y[:, None], y[None, :]), tf.float32)
    upper = 1.0 - tf.linalg.band_part(tf.ones_like(z), -1, 0)
    bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=same, logits=z)
    pos, neg = same * upper, (1.0 - same) * upper
    return 0.5 * (tf.reduce_sum(bce * pos) / tf.reduce_sum(pos) + tf.reduce_sum(bce * neg) / tf.reduce_sum(neg))


def batch_hard(f, y):
    """Batch-hard triplet loss on L2-normalised features, cosine distance, margin 0.3."""
    import tensorflow as tf
    f = tf.math.l2_normalize(tf.cast(f, tf.float32), axis=1)
    d = 1.0 - tf.matmul(f, f, transpose_b=True)
    same = tf.equal(y[:, None], y[None, :])
    pos = tf.reduce_max(tf.where(same, d, -1e9), axis=1)
    neg = tf.reduce_min(tf.where(same, 1e9, d), axis=1)
    return tf.reduce_mean(tf.nn.relu(pos - neg + MARGIN))


def contrastive(f, y):
    """Contrastive loss on L2-normalised features, cosine distance d: for each image, its
    farthest same-person image of the batch while d > POS_MARGIN and its nearest
    different-person image while d < NEG_MARGIN, each against its fixed margin."""
    import tensorflow as tf
    f = tf.math.l2_normalize(tf.cast(f, tf.float32), axis=1)
    d = 1.0 - tf.matmul(f, f, transpose_b=True)
    same = tf.equal(y[:, None], y[None, :])
    pos = tf.reduce_max(tf.where(same, d, -1e9), axis=1)
    neg = tf.reduce_min(tf.where(same, 1e9, d), axis=1)
    return tf.reduce_mean(tf.nn.relu(pos - POS_MARGIN) + tf.nn.relu(NEG_MARGIN - neg))


def own_loss(net, f, bn, y, head):
    """A network's own loss on a batch: triplet's on the features before the batch
    normalisation f, contrastive's and pairbce's on the batch-normalised features bn, pairbce's
    on f for pairbce-f, the pair loss through the head on bn for siamese, and none (0) for
    identity."""
    import tensorflow as tf
    if net == "triplet":
        return batch_hard(f, y)
    if net == "contrastive":
        return contrastive(bn, y)
    if net == "identity":
        return tf.zeros((), tf.float32)
    return pair_loss(f if net == "pairbce-f" else bn, y, head)


def augment(rng, x):
    """Mirror with probability 0.5 and shift by up to 8 pixels (fill -1)."""
    n, H, W, _ = x.shape
    pad = np.pad(x, ((0, 0), (SHIFT, SHIFT), (SHIFT, SHIFT), (0, 0)), constant_values=-1.0)
    out = np.empty_like(x)
    for i in range(n):
        dy, dx = rng.integers(0, 2 * SHIFT + 1, size=2)
        im = pad[i, dy:dy + H, dx:dx + W]
        out[i] = im[:, ::-1] if rng.random() < 0.5 else im
    return out


def load_images(shards, plates, man, rows, a, dtype=np.float32, chunk=1024):
    """Paper 2's input for these rows, in [-1, 1], loaded in chunks."""
    from hiride_train import load_split_arrays
    first = load_split_arrays(shards, rows[:1], a.modality, a.condition, 16, plates, man)
    X = np.empty((len(rows),) + first.shape[1:], dtype=dtype)
    for i in range(0, len(rows), chunk):
        X[i:i + chunk] = load_split_arrays(shards, rows[i:i + chunk], a.modality,
                                           a.condition, 16, plates, man)
    return X


def embed(fn, X, bs=64):
    """L2-normalised features of the images X, in batches."""
    F = np.concatenate([np.asarray(fn(X[j:j + bs].astype(np.float32)), dtype=np.float32)
                        for j in range(0, len(X), bs)]).reshape(len(X), -1)
    return F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)


def run_tag(a):
    kind = {"main": "main", "casia": "main", "joint": "main", "pilot": f"pilot{a.fold}",
            "fold": f"fold{a.fold}_{a.arm}"}[a.kind]
    if not a.epochs:
        how = f"{a.init}-untrained"
    elif a.kind == "casia":
        how = PRE_NETS[1] if a.init == "imagenet" else SCRATCH_NETS[2]
    elif a.kind == "joint":
        how = PRE_NETS[2]
    else:
        how = a.init if a.net == "triplet" else f"{a.init}-{a.net}"
    cond = a.condition + ("-rgbmask" if a.mask_source == "rgbseg" else "")
    return f"{kind}_{a.modality}_{cond}_{how}_s{a.seed}"


def save_emb(path, F, rows, role, man, head=None):
    """Embeddings of the rows, with the Siamese head's weights and bias when there is one."""
    tmp = path + ".part.npz"
    extra = {} if head is None else dict(head_w=head.kernel.numpy()[:, 0].astype(np.float32),
                                         head_b=np.float32(head.bias.numpy()[0]))
    np.savez(tmp, rows=rows, role=role, subject=man["subject"][rows], seq=man["seq"][rows],
             frame=man["frame"][rows], feats=F.astype(np.float16), **extra)
    os.replace(tmp, path)          # the final name never existed: train() checks first


def cmd_casia(a):
    """CASIA-B's silhouettes as one file, CASIA_FILE in --out, read from the zip as it is
    (nothing extracted; no TensorFlow, for the login node). For each person, walk (6 normal, 2
    with a bag, 2 in a coat) and view in CASIA_VIEWS: CASIA_PER_WALK eligible frames spread over
    the walk, eligible as BIWI's (at least 2000 / (640 x 480) of the frame is the person and at
    most a quarter) and with the person at least a third of the frame's height. The mask is
    resized to --size with the prep's nearest rule, the 4:3 frame squashed as BIWI's, and its
    bits are packed."""
    import io
    import tarfile
    import zipfile
    from PIL import Image
    path = os.path.join(a.out, CASIA_FILE)
    if os.path.exists(path):
        sys.exit(f"error: {path} exists")
    os.makedirs(a.out, exist_ok=True)
    S, keep, n_read, n_ok = a.size, dict(mask=[], subject=[], walk=[], view=[], frame=[]), 0, 0
    with zipfile.ZipFile(os.path.expanduser(a.zip)) as z:
        for name in sorted(n for n in z.namelist() if n.endswith(".tar.gz")):
            walks = {}
            with tarfile.open(fileobj=z.open(name), mode="r|gz") as t:
                for m in t:
                    p = m.name.split("/")
                    if m.isfile() and len(p) == 4 and p[3].endswith(".png") and p[2] in CASIA_VIEWS:
                        walks.setdefault((p[0], p[1], p[2]), []).append(
                            (int(p[3][:-4].rsplit("-", 1)[1]), t.extractfile(m).read()))
            for (subj, walk, view), frames in sorted(walks.items()):
                ok = []
                for f, png in sorted(frames):
                    m = np.asarray(Image.open(io.BytesIO(png)).convert("L")) > 127
                    rows = np.where(m.any(1))[0]
                    n_read += 1
                    if (2000 / (640 * 480) <= m.mean() <= 0.25 and len(rows)
                            and rows[-1] - rows[0] + 1 >= m.shape[0] / 3):
                        ok.append((f, m))
                n_ok += len(ok)
                for f, m in [ok[i] for i in spread(len(ok), min(CASIA_PER_WALK, len(ok)))]:
                    h, w = m.shape
                    small = m[(np.arange(S) * h) // S][:, (np.arange(S) * w) // S]
                    for k, v in zip(keep, (np.packbits(small, axis=1), subj, walk, view, f)):
                        keep[k].append(v)
            print(f"[casia] {name}: {len(keep['frame'])} frames kept so far", flush=True)
    np.savez(path + ".part.npz", size=np.array(S), **{k: np.array(v) for k, v in keep.items()})
    os.replace(path + ".part.npz", path)
    print(f"[written] {path}: {len(set(keep['subject']))} people, {n_read} frames read in {len(CASIA_VIEWS)} views, "
          f"{n_ok} eligible, {len(keep['frame'])} kept")


def casia_set(a, S):
    """(images, {person: [positions of the normal walks, positions of the bag and coat walks]})
    of CASIA_FILE in --out, made into BIWI's normalised silhouette (sil_scaled) in [-1, 1],
    float16; each person's frames ordered by walk, view and frame. Half the frames, drawn once
    and the same for every seed, first lose the person below a share of its height drawn from
    CUT, like BIWI's people cut off by the bottom of the frame (48% of the Walking probes)."""
    from hiride_train import apply_mask_condition
    d = np.load(os.path.join(a.out, CASIA_FILE))
    if int(d["size"]) != S:
        sys.exit(f"error: {CASIA_FILE} holds {int(d['size'])}-pixel masks and the prep {S}")
    masks, subj, walk = d["mask"], d["subject"], d["walk"]
    order = np.lexsort((d["frame"], d["view"], walk, subj))
    rng = np.random.default_rng(0)
    cut = np.where(rng.random(len(subj)) < 0.5, rng.uniform(CUT[0], CUT[1], len(subj)), 1.0)
    X, zero = np.empty((len(order), S, S, 1), np.float16), np.zeros((S, S, 1), np.float32)
    for i, k in enumerate(order):
        m = np.unpackbits(masks[k], axis=1)[:, :S]
        rows = np.where(m.any(1))[0]
        if cut[k] < 1:
            m[rows[0] + int(cut[k] * (rows[-1] - rows[0] + 1)):] = 0
        X[i] = apply_mask_condition(zero, m, "sil_scaled", 0.0) * 2.0 - 1.0
    subj, normal = subj[order], np.char.startswith(walk[order].astype(str), "nm")
    pos = {}
    for s in np.unique(subj):
        idx = np.where(subj == s)[0]
        pos[str(s)] = [g for g in (idx[normal[idx]], idx[~normal[idx]]) if len(g)]
    print(f"[casia] {len(pos)} people, {len(X)} frames, {100 * np.mean(cut < 1):.0f}% cut at the bottom")
    return X, pos


def start_from_casia(a, model, ch, size):
    """Copy the CASIA-B network of this seed into model, every layer but the classifier, which
    stays new for the training people: with --init casia the ImageNet start after CASIA_E
    epochs, with --init scratch-casia paper 2's CNN from scratch after SCRATCH_CASIA_E."""
    scratch = a.init == "scratch-casia"
    pre, e = (SCRATCH_NETS[2], SCRATCH_CASIA_E) if scratch else (PRE_NETS[1], CASIA_E)
    path = os.path.join(a.out, f"w_main_depth_sil_scaled_{pre}_s{a.seed}_e{e}.weights.h5")
    if not os.path.exists(path):
        sys.exit(f"error: {path} missing: run the CASIA-B pretraining of seed {a.seed} first "
                 f"(runs {'scratch' if scratch else 'casia'})")
    n = len(np.unique(np.load(os.path.join(a.out, CASIA_FILE))["subject"]))
    src = build(ch, size, n, pretrained=False, net=a.net, scratch=scratch)[0]
    src.load_weights(path)
    names = [d.name for d in model.layers]
    if len(src.layers) != len(model.layers) or names.count("cls") != 1:
        sys.exit("error: the CASIA-B network and this network differ in their layers")
    for s, d in zip(src.layers, model.layers):
        if d.name != "cls":
            d.set_weights(s.get_weights())
    print(f"[init] every layer but the classifier from {path}")


def embed_cohort(a, tag):
    """Embed the 22 training people's eligible first-session frames with a trained run's saved
    network at epoch a.cohort_e: a cohort of people known not to be enrolled, for rejection.
    Two files: the L2-normalised matching features (cohort_) and the L2-normalised features
    before the batch normalisation (cohortf_, where the triplet loss acts). A file that exists
    is kept."""
    import tensorflow as tf
    from hiride_train import open_shards, open_plates
    paths = {k: os.path.join(a.out, f"{k}_{tag}_e{a.cohort_e}.npz") for k in ("cohort", "cohortf")}
    todo = [k for k in paths if not os.path.exists(paths[k])]
    if not todo:
        print(f"[skip] {paths['cohort']} and {paths['cohortf']} exist")
        return
    weights = os.path.join(a.out, f"w_{tag}_e{a.cohort_e}.weights.h5")
    if not os.path.exists(weights):
        sys.exit(f"error: {weights} missing: the cohort is embedded with a trained run's saved network")
    if a.mixed:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    man, keep = load_prep(a.prep)
    shards = open_shards(a.prep, a.modality, a.mask_source)
    plates = open_plates(a.prep, a.modality, man) if a.condition == "bg_plate" else None
    train22, _ = people(man)
    rows = np.concatenate([rows_of(man, keep, s, SEQ_A) for s in train22])
    X = load_images(shards, plates, man, rows, a, dtype=np.float16)
    size, ch = X.shape[1], X.shape[3]
    model, _, _ = build(ch, size, len(train22), pretrained=False, net=a.net, scratch=a.init.startswith("scratch"))
    model.load_weights(weights)
    fns = {"cohort": match_features(model), "cohortf": lambda x: model(x, training=False)[0]}
    for k in todo:
        save_emb(paths[k], embed(fns[k], X), rows, np.array(["-"] * len(rows)), man)
    print(f"[done] cohort of {len(train22)} people, {len(rows)} frames: " + ", ".join(paths[k] for k in todo))


def train(a):
    tag = run_tag(a)
    os.makedirs(a.out, exist_ok=True)
    if a.cohort:
        return embed_cohort(a, tag)
    ckpts = [e for e in a.ckpts if e <= a.epochs] or [0]
    last = os.path.join(a.out, f"emb_{tag}_e{ckpts[-1]}.npz")
    if os.path.exists(last):
        print(f"[skip] {last} exists")
        return
    if any(os.path.exists(os.path.join(a.out, f"{k}_{tag}_e{e}.{x}"))
           for e in ckpts for k, x in (("emb", "npz"), ("w", "weights.h5"))):
        sys.exit(f"error: some files of {tag} exist but not the last embedding; move them away first")
    import tensorflow as tf
    from hiride_train import open_shards, open_plates
    tf.keras.utils.set_random_seed(a.seed)
    if a.mixed:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    man, keep = load_prep(a.prep)
    shards = open_shards(a.prep, a.modality, a.mask_source)
    plates = open_plates(a.prep, a.modality, man) if a.condition == "bg_plate" else None
    erows, role = eval_rows(man, keep, a)
    log = dict(tag=tag, args=vars(a), started=time.strftime("%Y-%m-%d %H:%M:%S"),
               n_eval=int(len(erows)), epochs=[])
    logpath = os.path.join(a.out, f"run_{tag}_{time.strftime('%Y%m%d_%H%M%S')}.json")
    t0 = time.time()
    Xe = load_images(shards, plates, man, erows, a, dtype=np.float16)  # loaded once
    print(f"[eval] {tag}: {len(erows)} frames to embed, loaded in {time.time() - t0:.0f} s", flush=True)

    size = next(iter(shards[0].values())).shape[1]
    X, pos = casia_set(a, size) if a.kind in ("casia", "joint") else (None, {})   # CASIA-B's people
    if a.kind == "joint":                        # named apart from BIWI's people, whose ids they share
        pos = {f"casia-{s}": v for s, v in pos.items()}
    tp = training_people(man, keep, a) if a.kind != "casia" and a.epochs else {}
    who = sorted(pos) + sorted(tp)
    labels = {s: i for i, s in enumerate(who)}
    ch = 3 if a.modality == "rgb" else 1
    model, head, backbone = build(ch, size, len(labels), pretrained=(a.init == "imagenet"), net=a.net,
                                  scratch=a.init.startswith("scratch"))
    if a.init in ("casia", "scratch-casia"):
        start_from_casia(a, model, ch, size)

    if not a.epochs:                             # no training: pooled backbone features
        save_emb(last, embed(lambda x: backbone(x, training=False), Xe), erows, role, man)
        log["seconds"] = time.time() - t0
        json.dump(log, open(logpath, "w"), indent=1)
        print(f"[done] {tag}: {len(erows)} frames embedded without training")
        return

    if tp:                                       # BIWI's training people, after CASIA-B's in joint
        trows = np.concatenate([r for s in sorted(tp) for r in tp[s]])
        Xb = load_images(shards, plates, man, trows, a, dtype=np.float16)
        at = 0 if X is None else len(X)          # per person, the positions of each session in X
        X = Xb if X is None else np.concatenate([X, Xb])
        for s in sorted(tp):
            pos[s] = []
            for r in tp[s]:
                pos[s].append(np.arange(at, at + len(r)))
                at += len(r)
    steps = len(X) // (P_PEOPLE * K_FRAMES)
    rng = np.random.default_rng(a.seed)
    print(f"[train] {tag}: {len(who)} people, {len(X)} frames, {steps} steps per epoch")

    def pick(r, k):        # k frames spread over the recording in time: one per segment
        return [rng.choice(seg) if len(seg) else rng.choice(r) for seg in np.array_split(r, k)]

    def batch():           # 8 people, 4 frames each (2 from each session in arm two)
        idx, lab = [], []
        for s in rng.choice(who, P_PEOPLE, replace=len(who) < P_PEOPLE):
            take = [f for r in pos[s] for f in pick(r, K_FRAMES // len(pos[s]))]
            idx += take
            lab += [labels[s]] * len(take)
        return augment(rng, X[idx].astype(np.float32)), np.array(lab, dtype=np.int32)

    opt = tf.keras.optimizers.Adam(LR)
    if a.mixed:
        opt = tf.keras.mixed_precision.LossScaleOptimizer(opt)
    ce = tf.keras.losses.CategoricalCrossentropy(from_logits=True, label_smoothing=0.1)
    n_cls = len(labels)

    variables = model.trainable_variables + ([] if head is None else head.trainable_variables)

    own = {"triplet": "triplet", "identity": None}.get(a.net, "pair")
    if own:
        log[own] = []
    log["identity"] = []

    @tf.function
    def step(x, y):
        with tf.GradientTape() as tape:
            f, bn, logits = model(x, training=True)
            metric = own_loss(a.net, f, bn, y, head)
            ident = ce(tf.one_hot(y, n_cls), logits)
            loss = metric + ident
            scaled = opt.get_scaled_loss(loss) if a.mixed else loss
        g = tape.gradient(scaled, variables)
        if a.mixed:
            g = opt.get_unscaled_gradients(g)
        opt.apply_gradients(zip(g, variables))
        if head is not None:
            keep_distance(head)
        return loss, metric, ident

    for epoch in range(1, a.epochs + 1):
        m, lm, li = (float(v) for v in np.mean([[float(v) for v in step(*batch())] for _ in range(steps)], axis=0))
        log["epochs"].append(m)
        if own:
            log[own].append(lm)
        log["identity"].append(li)
        print(f"[epoch {epoch}] loss {m:.4f} (" + (f"{own} {lm:.4f}, " if own else "")
              + f"identity {li:.4f})  {time.time() - t0:.0f} s", flush=True)
        if not np.isfinite(m):
            log["diverged"] = epoch
            json.dump(log, open(logpath, "w"), indent=1)
            sys.exit(f"error: loss not finite at epoch {epoch}")
        if epoch in ckpts:
            model.save_weights(os.path.join(a.out, f"w_{tag}_e{epoch}.weights.h5"))
            F = embed(match_features(model), Xe)
            save_emb(os.path.join(a.out, f"emb_{tag}_e{epoch}.npz"), F, erows, role, man, head)
            print(f"[saved] epoch {epoch}: weights and {len(erows)} embeddings", flush=True)
    log["seconds"] = time.time() - t0
    log["steps_per_epoch"] = steps
    json.dump(log, open(logpath, "w"), indent=1)
    print(f"[done] {tag} in {log['seconds'] / 60:.1f} min")


# ----------------------------------------------------------------------------- evaluation

def head_of(e):
    """(weights, bias) of the Siamese head stored with a network's embeddings; None for a
    network without a head, which is scored by the cosine."""
    return (e["head_w"].astype(np.float32), float(e["head_b"])) if "head_w" in e else None


def scores(G, gsub, Pf, head=None):
    """(candidates, score of each probe frame against one prototype per gallery person): the
    cosine, or with a Siamese head the logit of the probability that probe and prototype show
    one person."""
    cands = np.array(sorted(set(gsub.tolist())))
    proto = np.stack([G[gsub == c].astype(np.float32).mean(0) for c in cands])
    proto /= np.maximum(np.linalg.norm(proto, axis=1, keepdims=True), 1e-12)
    P = Pf.astype(np.float32)
    if head is None:
        return cands, P @ proto.T
    w, b = head
    return cands, np.stack([np.abs(P - q) @ w for q in proto], 1) + b


def pair_scores(F, i, j, head):
    """Score of each image pair (F[i], F[j]): the cosine, or the Siamese head's logit."""
    if head is None:
        return (F[i] * F[j]).sum(1)
    return np.abs(F[i] - F[j]) @ head[0] + head[1]


def ranks_of(S, cands, psub):
    """Rank of the true person; a candidate within 1e-9 of it is ranked ahead of it."""
    missing = sorted(set(psub.tolist()) - set(cands.tolist()))
    if missing:
        sys.exit(f"error: probe people without gallery frames: {missing}")
    t = np.searchsorted(cands, psub)
    st = S[np.arange(len(S)), t]
    return (S >= st[:, None] - 1e-9).sum(1)          # the true person itself counts once


def ranks(G, gsub, Pf, psub, head=None):
    cands, S = scores(G, gsub, Pf, head)
    return ranks_of(S, cands, psub)


def standardise(S, ref=slice(None)):
    """Scores standardised per probe over the columns ref (every candidate; with --rule tnorm
    the 22 training people, which makes it the T-norm)."""
    R = np.ascontiguousarray(S[:, ref])   # row by row, so float32 sums run as on the 22's own matrix
    return (S - R.mean(1, keepdims=True)) / np.maximum(R.std(1, keepdims=True), 1e-12)


class Extra:
    """What the table step reads from the prep: full-body frames and the body measurements."""

    def __init__(self, prep, measure):
        from hiride_data import eligible_mask
        man, keep = load_prep(prep)
        cues = np.load(os.path.join(prep, "cues.npz"), allow_pickle=False)
        feats = [str(f) for f in cues["feats"]]
        self.full_body = eligible_mask(cues["cues"], feats, full_body=True)
        self.M = self.M12 = self.MC = self.edge_agree = None
        if measure:                  # paper 2's twelve measurements, z-scored with the 22
            from hiride_fuse import load_metric
            full, have, cols, _ = load_metric(prep, man, "metric")
            M = full[:, cols].astype(np.float64)
            train22, test28 = people(man)
            ref = have & np.isin(man["subject"], train22) & (man["seq"] == SEQ_A)
            mu, sd = M[ref].mean(0), M[ref].std(0)
            self.M = (M - mu) / np.where(sd > 0, sd, 1.0)
            # --measure-weights two-day: column weights per fold of the 28, from the other 21 only
            self.fold_of = {s: f for f, held in enumerate(test_folds(test28)) for s in held}
            self.W = two_day_weights(self.M, keep & self.full_body, man["subject"], man["seq"],
                                     man["session"], test_folds(test28))
            self.drift_rows = (keep & self.full_body, man["subject"], man["seq"], man["session"])
            # --measure-on clip: the twelve where the whole body is in view, the crown-anchored
            # bands where the crown is in view, each scaled by the 22's within-person SD
            names = [str(n) for n in np.load(os.path.join(prep, "metric_features.npz"))["names"]]
            shape = load_metric(prep, man, "shape")[2]
            crown = keep & (cues["cues"][:, feats.index("top_touch")] <= 0)
            ref22 = keep & np.isin(man["subject"], train22) & (man["seq"] == SEQ_A)
            stature = full[:, names.index("stature_mm")].astype(np.float64)
            both = ~np.isnan(stature)    # the cue flags and paper 2's own should be the same edge test (grid prints it)
            self.edge_agree = [float(np.mean((cues["cues"][both, feats.index(c)] > 0) == (full[both, names.index(m)] > 0)))
                               for c, m in (("top_touch", "top_clip"), ("bot_touch", "bot_clip"))] + [int(both.sum())]
            self.M12 = within_scaled(full[:, cols], self.full_body[:, None], ref22, man["subject"])
            self.MC = within_scaled(full[:, shape], crown_valid([names[j] for j in shape], stature, crown),
                                    ref22, man["subject"])


def two_day_weights(M, ok, subj, seq, session, folds):
    """{fold: column weights} for --measure-weights two-day. For each fold, every column's spread
    between sessions in the people of the other folds: the mean over a person's second-session
    frames of the squared difference from the median of the same person's first-session frames,
    averaged over those people with equal weight (rows ok with every column measured). The weight
    is one over its square root, so the distance becomes a Mahalanobis distance with this diagonal
    variance and a column that changes between days counts less. The fold's own people, whose
    probes these weights score, are never used."""
    all28 = {x for g in folds for x in g}
    return {f: drift_weights(M, ok, subj, seq, session, sorted(all28 - set(held))) for f, held in enumerate(folds)}


def drift_weights(M, ok, subj, seq, session, learn):
    """Column weights from the people learn only (two_day_weights' rule): one over the root of the
    mean, over those people with equal weight, of the mean squared difference between a person's
    second-session frames and the median of the same person's first-session frames."""
    fin = ok & np.isfinite(M).all(1)
    v = []
    for s in learn:
        A, B = M[fin & (subj == s) & (seq == SEQ_A)], M[fin & (subj == s) & (session == "B")]
        if len(A) and len(B):
            v.append(((B - np.median(A, 0)) ** 2).mean(0))
    return 1 / np.sqrt(np.maximum(np.mean(v, 0), 1e-12))


def net_two_day_weights(F, subj, seq, Bok, folds):
    """{fold: feature weights} for --net-weights two-day, the rule of two_day_weights on the
    network's features: for each fold, each feature's mean squared difference between a
    second-session frame (rows Bok) and the same person's first-session prototype (the normalised
    mean, as scores builds it), averaged over the people of the other folds with equal weight; the
    weight is one over its square root. The fold's own people are never used."""
    F = F.astype(np.float32)
    out = {}
    for f, held in enumerate(folds):
        v = []
        for s in sorted({x for g in folds for x in g} - set(held)):
            A, B = F[(subj == s) & (seq == SEQ_A)], F[(subj == s) & (seq != SEQ_A) & Bok]
            if len(A) and len(B):
                q = A.mean(0)
                v.append(((B - q / max(float(np.linalg.norm(q)), 1e-12)) ** 2).mean(0))
        out[f] = 1 / np.sqrt(np.maximum(np.mean(v, 0), 1e-12))
    return out


def day_directions(F, subj, seq, Bok, people):
    """Rows: the directions of the day change of the network's features, strongest first: the right
    singular vectors of each person's mean second-session feature (rows Bok) minus mean first-session
    feature, not centred, so a shift shared by everyone counts."""
    F = F.astype(np.float32)
    shifts = [F[(subj == s) & (seq != SEQ_A) & Bok].mean(0) - F[(subj == s) & (seq == SEQ_A)].mean(0)
              for s in people if ((subj == s) & (seq != SEQ_A) & Bok).any() and ((subj == s) & (seq == SEQ_A)).any()]
    return np.linalg.svd(np.stack(shifts), full_matrices=False)[2]


def projected(F, V, r):
    """F without its components along the first r rows of V, each row L2-normalised again."""
    X = F.astype(np.float32)
    if r:
        X = X - (X @ V[:r].T) @ V[:r]
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def window_rank1(S, cands, psub, pfr):
    """Share of the windows of WINDOW consecutive probe frames (per person, in frame order, an
    incomplete last window dropped) whose mean score is highest for the true person."""
    ok = []
    for s in np.unique(psub):
        idx = np.where(psub == s)[0]
        idx = idx[np.argsort(pfr[idx], kind="stable")]
        ok += [cands[S[idx[i:i + WINDOW]].mean(0).argmax()] == s for i in range(0, len(idx) - WINDOW + 1, WINDOW)]
    return float(np.mean(ok)) if ok else 0.0


def nap_choice(F, e, gseq, pseq, Bok, folds, f):
    """(directions, how many to remove) for the probes of fold f under --net-project two-day, from the
    other folds only. Each other fold in turn has its probe frames (pseq, rows Bok) identified among
    the other folds' people (their gseq frames) by windows of WINDOW frames, after removing r
    directions learnt from the remaining two folds; r is the one of NAP_R with the best mean window
    rank-1 (the smallest on a tie). The directions are then learnt from all the other folds."""
    inner = [k for k in range(len(folds)) if k != f]
    people = [s for k in inner for s in folds[k]]
    subj, seq = e["subject"], e["seq"]
    g = (seq == gseq) & np.isin(subj, people)
    score = np.zeros(len(NAP_R))
    for t in inner:
        V = day_directions(F, subj, seq, Bok, [s for k in inner if k != t for s in folds[k]])
        p = (seq == pseq) & Bok & np.isin(subj, folds[t])
        for i, r in enumerate(NAP_R):
            cands, S = scores(projected(F[g], V, r), subj[g], projected(F[p], V, r))
            score[i] += window_rank1(S, cands, subj[p], e["frame"][p])
    return day_directions(F, subj, seq, Bok, people), NAP_R[int(np.argmax(score))]


def within_scaled(X, ok, ref, subj):
    """X with NaN where nothing was measured (0.0 is paper 2's mark for a band of 30 points or fewer
    and the ratios built on it; NaN a frame without measurements) or where a value is not valid
    (ok False), each column divided by its pooled within-person SD over the rows ref (the 22's
    Training frames, valid values only)."""
    import warnings
    X = np.where(ok & (X != 0), X, np.nan).astype(np.float64)
    R, s = X[ref], subj[ref]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for q in np.unique(s):
            R[s == q] -= np.nanmean(R[s == q], 0)
        sd = np.nanstd(R, 0)
    return X / np.where(sd > 0, sd, 1.0)


def crown_valid(names, stature, crown):
    """Where a crown-anchored value was measured whole: the crown is in view and the column's
    lowest band (its largest offset below the crown, plus paper 2's half band) lies above the
    lowest visible point (stature_mm below the crown)."""
    from hiride_metric import BAND_HALF_MM
    reach = np.array([max(int(t) for t in n.split("_")[1:]) for n in names]) + BAND_HALF_MM
    with np.errstate(invalid="ignore"):
        return crown[:, None] & (reach[None, :] <= stature[:, None])


def clip_scores(X, grows, gsub, prows, cands, missing=0.0):
    """Minus the root mean square difference between each probe frame and the per-column median of
    each candidate's gallery frames (NaN: not measured), over the columns the probe has and every
    candidate's median has, so all candidates of a probe are compared on the same columns. A probe
    with none gets `missing` (0.0: no information; NaN: left out of its unit, --rule tnorm)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        proto = np.stack([np.nanmedian(X[grows[gsub == c]], 0) for c in cands])
        proto[:, ~np.isfinite(proto).all(0)] = np.nan
        S = -np.sqrt(np.nanmean((X[prows][:, None, :] - proto[None]) ** 2, 2))
    return np.where(np.isfinite(S), S, missing)


def measure_scores(M, grows, gsub, prows, cands, missing=0.0, k=None):
    """Minus the Euclidean distance between each probe frame's measurements and the median of
    each candidate's gallery frames; with k, minus the mean distance to the candidate's k nearest
    gallery frames (the enrolment frames most like the probe, for instance at a similar distance
    from the camera, rather than a median that no frame matches). A probe without measurements
    gets `missing` (0.0: no information; NaN: left out of its unit, --rule tnorm); a candidate
    without measured gallery frames gets the probe's lowest score."""
    import warnings
    P = M[prows]
    if k:
        S, no_proto = np.full((len(prows), len(cands)), np.nan), np.ones(len(cands), bool)
        for j, c in enumerate(cands):
            G = M[grows[gsub == c]]
            G = G[np.isfinite(G).all(1)]
            if len(G):
                D = np.sqrt(np.maximum((P ** 2).sum(1)[:, None] + (G ** 2).sum(1)[None] - 2 * P @ G.T, 0))
                kk = min(k, len(G))
                S[:, j], no_proto[j] = -np.partition(D, kk - 1, axis=1)[:, :kk].mean(1), False
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            proto = np.stack([np.nanmedian(M[grows[gsub == c]], axis=0) for c in cands])
        S = -np.sqrt(((P[:, None, :] - proto[None, :, :]) ** 2).sum(2))
        no_proto = ~np.isfinite(proto).all(1)
    if no_proto.any() and (~no_proto).any():
        S[:, no_proto] = S[:, ~no_proto].min(1, keepdims=True)
    S[~np.isfinite(S).all(1)] = missing
    return S


def match(e, gseq, pseq, a, ex):
    """Ranks and subjects of the probe units of one protocol, with the options of a."""
    S, cands, psub, prow = unit_scores(e, gseq, pseq, a, ex)
    return ranks_of(S, cands, psub), psub, prow


def unit_scores(e, gseq, pseq, a, ex, enrolled=None):
    """(scores of each probe unit against each gallery person, gallery people, subject and
    first row of each unit); enrolled limits the gallery to those people. e["ens"] (load_net):
    several networks on the same frames scored as one, their standardised scores summed and
    standardised again. With --rule tnorm the 22 training people join every matcher as
    candidates (the network: their cohort embeddings; the measurements: their Training frames,
    so the same columns as the candidates); each matcher is averaged over the frames of the unit
    it scored, T-normed by the unit's scores against the 22, and the T-scores are summed with
    equal weight (a matcher that scored no frame of the unit adds 0)."""
    import warnings
    g, p = e["seq"] == gseq, e["seq"] == pseq
    if enrolled is not None:
        g &= np.isin(e["subject"], enrolled)
    if ex is not None and a.full_body:
        p &= ex.full_body[e["rows"]]
    rule = getattr(a, "rule", "best")
    tn = rule == "tnorm"
    gsub, grows, pr = e["subject"][g], e["rows"][g], e["rows"][p]
    if tn:                           # the 22 as extra candidates; their columns are split off at the end
        gsub, grows = np.r_[gsub, e["cohort_subject"]], np.r_[grows, e["cohort_rows"]]
    netw = getattr(a, "net_weights", "equal") == "two-day"
    netp = getattr(a, "net_project", "none") == "two-day"
    if netw or netp:                 # each probe person's frames with features adjusted without its fold
        two28 = sorted(set(e["subject"][e["seq"] != SEQ_A].tolist()))
        if tn or head_of(e) is not None or len(two28) != 28 or (netw and netp):
            sys.exit("error: --net-weights two-day and --net-project two-day are for the main embeddings of the "
                     "28, cosine-scored, without --rule tnorm, one at a time")
        nfolds = test_folds(two28)
        pfold = np.array([{s: f for f, h in enumerate(nfolds) for s in h}[s] for s in e["subject"][p]], dtype=int)
        Bok = ex.full_body[e["rows"]] if ex is not None and a.full_body else np.ones(len(e["rows"]), bool)
    Ss = []
    for i, F in enumerate(e.get("ens", [e["feats"]])):
        if netw:
            S = None
            for f, w in net_two_day_weights(F, e["subject"], e["seq"], Bok, nfolds).items():
                Fw = F.astype(np.float32) * w
                Fw /= np.maximum(np.linalg.norm(Fw, axis=1, keepdims=True), 1e-12)
                cands, Sf = scores(Fw[g], e["subject"][g], Fw[p][pfold == f])
                S = np.zeros((int(p.sum()), len(cands)), np.float32) if S is None else S
                S[pfold == f] = Sf
        elif netp:
            S = None
            for f in range(len(nfolds)):
                V, r = nap_choice(F, e, gseq, pseq, Bok, nfolds, f)
                NAP_CHOSEN[(f, r)] = NAP_CHOSEN.get((f, r), 0) + 1
                cands, Sf = scores(projected(F[g], V, r), e["subject"][g], projected(F[p][pfold == f], V, r))
                S = np.zeros((int(p.sum()), len(cands)), np.float32) if S is None else S
                S[pfold == f] = Sf
        else:
            cands, S = scores(F[g], e["subject"][g], F[p], head_of(e))
        if tn:                       # the 22 scored apart: the same float32 products as before step 3
            cc, C = scores(e["cohort_ens"][i], e["cohort_subject"], F[p], head_of(e))
            cands, S = np.r_[cands, cc], np.hstack([S, C])
        Ss.append(S)
    ref = np.isin(cands, e["cohort_subject"]) if tn else slice(None)
    S = Ss[0] if len(Ss) == 1 else standardise(sum(standardise(x, ref) for x in Ss), ref)  # an ensemble counts once
    mats = [S]
    if ex is not None and ex.M is not None and (a.measure or a.measure_only):
        miss = np.nan if tn else 0.0
        k = NEAREST_K if getattr(a, "measure_match", "median") == "nearest" else None
        two = getattr(a, "measure_weights", "equal") == "two-day"
        if k and a.measure_on == "clip":
            sys.exit("error: --measure-match nearest takes --measure-on all or full-body")
        if two and a.measure_on != "full-body":
            sys.exit("error: --measure-weights two-day takes --measure-on full-body (the weights are learnt on "
                     "full-body frames)")
        if a.measure_on == "clip":   # the twelve with the whole body in view, the crown bands where only the feet
            S2 = np.where(ex.full_body[pr][:, None],   # are cut, one call over every candidate: the same columns
                          clip_scores(ex.M12, grows, gsub, pr, cands, miss),
                          clip_scores(ex.MC, grows, gsub, pr, cands, miss))   # crown cut: missing
        else:
            gm = ex.full_body[grows] if a.measure_on == "full-body" else np.ones(len(grows), bool)
            if two:                  # each probe person with the weights of its fold (learnt without it)
                fold = np.array([ex.fold_of[s] for s in e["subject"][p]], dtype=int)
                S2 = np.zeros((len(pr), len(cands)))
                for f, w in ex.W.items():
                    if (fold == f).any():
                        S2[fold == f] = measure_scores(ex.M * w, grows[gm], gsub[gm], pr[fold == f], cands, miss, k)
            else:
                S2 = measure_scores(ex.M, grows[gm], gsub[gm], pr, cands, miss, k)
            if a.measure_on == "full-body":
                S2[~ex.full_body[pr]] = miss     # a probe frame cut by the image edge: no information
        if tn:
            mats = [S2] if a.measure_only else [S, S2]
        else:                        # standardised per probe, zeros stay zeros
            mats = [standardise(S2) if a.measure_only else standardise(S) + standardise(S2)]
    psub, prow, pfr = e["subject"][p], e["rows"][p], e["frame"][p]
    if a.unit != "frame":            # average the scores over windows or whole recordings
        if rule == "consistency":    # or the share of frames whose best match is each candidate
            mats = [(X == X.max(1, keepdims=True)).astype(np.float64) for X in mats]
        blocks = []
        for s in np.unique(psub):
            idx = np.where(psub == s)[0]
            idx = idx[np.argsort(pfr[idx], kind="stable")]
            blocks += ([idx] if a.unit == "recording"
                       else [idx[i:i + WINDOW] for i in range(0, len(idx) - WINDOW + 1, WINDOW)])
        mean = np.nanmean if tn else np.mean       # tnorm: unmeasured frames are left out (NaN)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mats = [np.array([mean(X[b], 0) for b in blocks]).reshape(len(blocks), X.shape[1]) for X in mats]
        first = np.array([b[0] for b in blocks], dtype=int)
        psub, prow = psub[first], prow[first]
    elif rule == "consistency":
        sys.exit("error: --rule consistency needs --unit window or recording")
    if not tn:
        return mats[0], cands, psub, prow
    S = sum(np.nan_to_num(standardise(X, ref)) for X in mats)   # each matcher against the known strangers
    return S[:, ~ref], cands[~ref], psub, prow


def interval(parts, seed=0):
    """95% interval of the seed-averaged rate, people resampled once for all seeds."""
    from hiride_stats import joint_cluster_boot
    return joint_cluster_boot(parts, np.random.default_rng(seed), N_BOOT)


def load_emb(path):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def cohort_path(f):
    return os.path.join(os.path.dirname(f), "cohort_" + os.path.basename(f)[len("emb_"):])


def load_net(f, cohort=False):
    """One network's embeddings (f a file), or several networks on the same frames scored as one
    (f a list: a seed ensemble, e["ens"]), with the 22's cohort embeddings of each when asked."""
    fs = [f] if isinstance(f, str) else list(f)
    es = [load_emb(x) for x in fs]
    cs = [load_emb(cohort_path(x)) for x in fs] if cohort else []
    if any(not np.array_equal(x["rows"], y[0]["rows"]) for y in (es, cs) if y for x in y):
        sys.exit(f"error: the networks of an ensemble embed different frames: {fs}")
    e = dict(es[0], ens=[x["feats"] for x in es])
    if cs:
        e.update(cohort_ens=[c["feats"] for c in cs], cohort_subject=cs[0]["subject"], cohort_rows=cs[0]["rows"])
    return e


def best_constant(subj):
    _, c = np.unique(subj, return_counts=True)
    return c.max() / c.sum()


def setting(a):
    on = ({"full-body": "_on-fullbody", "clip": "_on-clip"}.get(a.measure_on, "")
          if a.measure or a.measure_only else "")
    near = "_nearest" if (a.measure or a.measure_only) and getattr(a, "measure_match", "median") == "nearest" else ""
    two = "_twoday" if (a.measure or a.measure_only) and getattr(a, "measure_weights", "equal") == "two-day" else ""
    net = ("_nettwoday" if getattr(a, "net_weights", "equal") == "two-day" else "") + \
          ("_netproj" if getattr(a, "net_project", "none") == "two-day" else "")
    return f"{a.unit}{'_fullbody' if a.full_body else ''}{'_measure' if a.measure else ''}{on}{near}{two}{net}"


def nets(a):
    """The trained networks scored, by their name in file names: triplet at --E, the CASIA-B
    networks (triplet after CASIA-B pretraining at --E, the pretraining alone at CASIA_E), paper
    2's CNN from scratch (on the 22 and after CASIA-B pretraining at --E, the pretraining alone
    at SCRATCH_CASIA_E) where they exist, and the other networks at --E-siamese when it is given."""
    return [NET, *PRE_NETS, *SCRATCH_NETS] + ([f"{NET}-{n}" for n in OTHER_NETS] if a.E_siamese is not None else [])


def epoch_of(a, how):
    """The checkpoint scored for a trained network (None for one of the others without
    --E-siamese)."""
    return {NET: a.E, PRE_NETS[0]: a.E, PRE_NETS[1]: CASIA_E, PRE_NETS[2]: CASIA_E, SCRATCH_NETS[0]: a.E,
            SCRATCH_NETS[1]: a.E, SCRATCH_NETS[2]: SCRATCH_CASIA_E}.get(how, a.E_siamese)


def against_of(how, a):
    """[(label, network)] a scored network is compared with: triplet for every network but triplet,
    and also paper 2's CNN from scratch on the 22 for the scratch networks with CASIA-B."""
    if how not in nets(a)[1:]:
        return []
    out = [(f"{pair_name(how)} minus triplet", NET)]
    if how in SCRATCH_NETS[1:]:
        out.append((f"{how} minus {SCRATCH_NETS[0]}", SCRATCH_NETS[0]))
    return out


def pair_name(how):
    """A network's name without the initialisation (siamese, pairbce, contrastive, identity,
    pairbce-f; casia and casia-only as they are)."""
    return how[len(NET) + 1:] if how.startswith(NET + "-") else how


def tag_E(a):
    return f"E{a.E}" + ("" if a.E_siamese is None else f"_S{a.E_siamese}")


def write_result(folder, name, obj):
    path = os.path.join(folder, f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.json")
    if os.path.exists(path):
        sys.exit(f"error: {path} exists")
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    print(f"[written] {path}")


def cmd_pilot(a):
    """V(e): rank-1 of held-out training people, averaged over people then over folds 0 to 2,
    for each network that has pilot runs. E per modality is the smallest e within 0.01 of the
    best V; one E, the larger, for both modalities. The network whose V(E), averaged over the
    modalities, is higher identifies better on the training people."""
    out = {}
    for how in [NET] + [f"{NET}-{n}" for n in OTHER_NETS]:
        if not glob.glob(os.path.join(a.out, f"emb_pilot*_{how}_s0_e*.npz")):
            print(f"[skip] no pilot runs of {how}")
            continue
        res = {}
        for mod in MODALITIES:
            V = {}
            for e in CKPTS:
                per_fold = []
                for k in range(3):
                    d = load_emb(os.path.join(a.out, f"emb_pilot{k}_{mod}_scale_removed_{how}_s0_e{e}.npz"))
                    g, p = d["role"] == "g", d["role"] == "p"
                    ok = ranks(d["feats"][g], d["subject"][g], d["feats"][p], d["subject"][p], head_of(d)) == 1
                    subj = d["subject"][p]
                    per_fold.append(np.mean([ok[subj == s].mean() for s in np.unique(subj)]))
                V[e] = float(np.mean(per_fold))
            best, worst = max(V.values()), min(V.values())
            E = CKPTS[0] if best - worst < 0.01 else min(e for e in CKPTS if V[e] >= best - 0.01 - 1e-9)
            res[mod] = dict(V=V, E=E)
            print(f"{how:22s} {mod:5s} V(e): " + "  ".join(f"{e}: {V[e]:.3f}" for e in CKPTS) + f"  -> {E}")
        E = max(res[m]["E"] for m in MODALITIES)
        out[how] = dict(modalities=res, E=E, V_at_E=float(np.mean([res[m]["V"][E] for m in MODALITIES])))
        print(f"{how}: E = {E}, V(E) averaged over the modalities {out[how]['V_at_E']:.3f}")
    if not out:
        sys.exit("error: no pilot runs found")
    better = max(out, key=lambda h: out[h]["V_at_E"])
    print(f"identifies better on the training people: {better}")
    write_result(a.out, "pilot", dict(networks=out, better=better))


def cells_main(a):
    """{(modality, input, network): {seed: embedding file}}: the trained networks at their
    checkpoint (the others only with --E-siamese) and the untrained ones."""
    cells = {}
    for path in sorted(glob.glob(os.path.join(a.out, "emb_main_*.npz"))):
        if path.endswith(".part.npz"):
            continue
        body, ep = os.path.basename(path)[len("emb_main_"):-len(".npz")].rsplit("_e", 1)
        mod, rest = body.split("_", 1)
        cond_how, seed = rest.rsplit("_s", 1)
        cond, how = cond_how.rsplit("_", 1)
        if not how.endswith("-untrained") and int(ep) != epoch_of(a, how):
            continue
        cells.setdefault((mod, cond, how), {})[int(seed)] = path
    return cells


def extra_for(a):
    if not (a.full_body or a.measure or a.measure_only):
        return None
    if not a.prep:
        sys.exit("error: --full-body and --measure need --prep")
    return Extra(a.prep, a.measure or a.measure_only)


def paired(c, d):
    """Difference c minus d on identical probe units, seeds matched; (diff, lo, hi, per seed)."""
    seeds = sorted(set(c) & set(d))
    parts = [(c[s][0] - d[s][0], c[s][1]) for s in seeds]
    lo, hi = interval(parts)
    return float(np.mean([p[0].mean() for p in parts])), lo, hi, [float(p[0].mean()) for p in parts], seeds


def cmd_table(a):
    ex, cells, rows, per = extra_for(a), cells_main(a), [], {}
    measured = a.measure or a.measure_only
    NAP_CHOSEN.clear()
    refs = ([("nearest minus median", "nearest_minus_median", dict(measure_match="median"))]
            if measured and a.measure_match == "nearest" else []) + \
           ([("two-day weights minus equal", "two_day_minus_equal", dict(measure_weights="equal"))]
            if measured and a.measure_weights == "two-day" else []) + \
           ([("two-day network weights minus equal", "net_two_day_minus_equal", dict(net_weights="equal"))]
            if a.net_weights == "two-day" else []) + \
           ([("day directions removed minus none", "net_project_minus_none", dict(net_project="none"))]
            if a.net_project == "two-day" else [])                     # each changes one option only
    ref_per = {key: {} for _, key, _ in refs}
    for (mod, cond, how), files in sorted(cells.items()):
        for name, (gseq, pseq) in PROTOCOLS.items():
            parts, r5, rr, subj = [], [], [], None
            for seed in sorted(files):
                r, subj, _ = match(load_emb(files[seed]), gseq, pseq, a, ex)
                parts.append(((r == 1).astype(float), subj))
                r5.append(np.mean(r <= 5)); rr.append(np.mean(1.0 / r))
            lo, hi = interval(parts)
            rows.append(dict(modality=mod, input=cond, network=how, protocol=name, seeds=sorted(files),
                             n_units=int(len(subj)), rank1=float(np.mean([p[0].mean() for p in parts])),
                             lo=lo, hi=hi, rank5=float(np.mean(r5)), mrr=float(np.mean(rr)),
                             chance=1 / 28, best_constant=best_constant(subj)))
            per[(mod, cond, how, name)] = dict(zip(sorted(files), parts))
            chosen_main = dict(NAP_CHOSEN)   # the choices reported are the main scoring's, not the refs'
            for _, key, change in refs:  # the same units scored the other way, for the paired contrast
                o = argparse.Namespace(**{**vars(a), **change})
                ref_per[key][(mod, cond, how, name)] = {s: ((r == 1).astype(float), su) for s in sorted(files)
                                                        for r, su, _ in [match(load_emb(files[s]), gseq, pseq, o, ex)]}
            NAP_CHOSEN.clear()
            NAP_CHOSEN.update(chosen_main)
    print(f"setting: {setting(a)}{' (measurements only)' if a.measure_only else ''}")
    print(f"{'modality':8s} {'input':14s} {'network':22s} {'protocol':14s} units  rank-1 [95% interval]  rank-5   MRR")
    for r in rows:
        print(f"{r['modality']:8s} {r['input']:14s} {r['network']:22s} {r['protocol']:14s} {r['n_units']:5d} "
              f"{100 * r['rank1']:5.1f} [{100 * r['lo']:5.1f}, {100 * r['hi']:5.1f}]  "
              f"{100 * r['rank5']:5.1f} {100 * r['mrr']:5.1f}  (chance 3.57%, best constant "
              f"{100 * r['best_constant']:.2f}%)")
    contrasts = []                               # colour minus depth, paired on identical probes
    for (mod, cond, how, name), c in sorted(per.items()):
        base = cond[:-len("-rgbmask")] if cond.endswith("-rgbmask") else cond   # colour with its own mask
        if mod != "rgb" or ("depth", base, how, name) not in per:
            continue
        diff, lo, hi, each, seeds = paired(c, per[("depth", base, how, name)])
        contrasts.append(dict(input=cond, network=how, protocol=name, seeds=seeds, diff=diff, lo=lo, hi=hi,
                              per_seed=each))
        print(f"colour minus depth, {cond}, {how}, {name}: {100 * diff:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
              f"  per seed " + " ".join(f"{100 * v:+.1f}" for v in each))
    against = []
    for (mod, cond, how, name), c in sorted(per.items()):
        for what, ref in against_of(how, a):
            if (mod, cond, ref, name) not in per:
                continue
            diff, lo, hi, each, seeds = paired(c, per[(mod, cond, ref, name)])
            against.append(dict(network=how, against=ref, modality=mod, input=cond, protocol=name, seeds=seeds,
                                diff=diff, lo=lo, hi=hi, per_seed=each))
            print(f"{what}, {mod}, {cond}, {name}: {100 * diff:+.1f} [{100 * lo:+.1f}, "
                  f"{100 * hi:+.1f}]  per seed " + " ".join(f"{100 * v:+.1f}" for v in each))
    measured_c = {"nearest_minus_median": []}    # paired on identical units and seeds
    for label, key, _ in refs:
        measured_c[key] = []
        for ck, c in sorted(ref_per[key].items()):
            diff, lo, hi, each, seeds = paired(per[ck], c)
            measured_c[key].append(dict(modality=ck[0], input=ck[1], network=ck[2], protocol=ck[3], seeds=seeds,
                                        diff=diff, lo=lo, hi=hi, per_seed=each))
            print(f"{label}, {' '.join(ck)}: {100 * diff:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
                  f"  per seed " + " ".join(f"{100 * v:+.1f}" for v in each))
    chosen = [dict(fold=f, directions=r, times=n) for (f, r), n in sorted(NAP_CHOSEN.items())]
    if chosen:                                   # --net-project two-day: what the folds' own choice gave
        print("day directions removed, chosen per fold over every cell, protocol and seed (fold: directions x times): "
              + "; ".join(f"{c['fold']}: {c['directions']} x{c['times']}" for c in chosen))
    write_result(a.out, f"table_{tag_E(a)}_{setting(a)}{'_only' if a.measure_only else ''}",
                 dict(E=a.E, E_siamese=a.E_siamese, setting=setting(a), measure_only=a.measure_only, rows=rows,
                      colour_minus_depth=contrasts, pair_minus_triplet=against, nap_chosen=chosen, **measured_c))


def person_rates(parts):
    """(people, seeds x people: each person's share of correctly named units in each seed, NaN
    where a person has no unit) from one (correct, subjects) pair per seed."""
    people = np.unique(np.concatenate([np.asarray(s, dtype=str) for _, s in parts]))
    R = np.full((len(parts), len(people)), np.nan)
    for i, (v, s) in enumerate(parts):
        idx = np.searchsorted(people, np.asarray(s, dtype=str))
        n = np.bincount(idx, minlength=len(people))
        R[i, n > 0] = np.bincount(idx, weights=v, minlength=len(people))[n > 0] / n[n > 0]
    return people, R


def people_seeds_interval(R, seed=0):
    """(mean over people then over seeds of R, 95% interval) where every bootstrap replicate
    draws the people and the seeds with replacement, so the interval holds both the spread of
    the people and the spread of the training runs."""
    import warnings
    rng = np.random.default_rng(seed)
    n, k = R.shape
    ps, pp = rng.integers(0, n, (N_BOOT, n)), rng.integers(0, k, (N_BOOT, k))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        stat = np.nanmean(np.nanmean(R[ps[:, :, None], pp[:, None, :]], 2), 1)
        value = float(np.nanmean(np.nanmean(R, 1)))
    lo, hi = np.nanpercentile(stat, [2.5, 97.5])
    return value, float(lo), float(hi)


CLIP_SENTENCE = ("paper 2's twelve on frames with the whole body in view; its crown-anchored bands on frames "
                 "whose crown is in view but whose feet are cut, each band only where it lies wholly above "
                 "the lowest visible point; nothing where the crown is cut; 0.0 read as not measured; each "
                 "column scaled by the 22's pooled within-person SD; distance over the columns the probe and "
                 "every candidate have")
GRID_MEASURE = ("none", "every frame", "full-body frames", "alone", "by clip", "by clip alone")
GRID_ON = {"full-body frames": "full-body", "by clip": "clip", "by clip alone": "clip"}
GRID_AGAINST = {"by clip": "full-body frames", "by clip alone": "alone"}   # each paired with step 1's setting


def cmd_grid(a):
    """Every scoring option on the same networks: probes (all, or full-body frames only) x body
    measurements (none; added on every frame; added only where the whole body is in view, in the
    gallery and in the probes, the network still scoring every frame; alone; by clip, the
    measurements by which edge cuts a frame, --measure-on clip; by clip alone) x unit (frame,
    window, recording), for each main cell in --out, same and cross sessions. These options were
    explored on the test people, so the grid is reported whole and no setting is chosen from it.
    Reported per person (each person's share of correctly named units, people weighted equally)
    with a 95% interval from resampling people and seeds, each setting minus the network on
    single frames of all probes, and by clip (alone) minus full-body frames (alone), paired on
    people and seeds."""
    if not a.prep:
        sys.exit("error: grid needs --prep")
    ex, cells, rows = Extra(a.prep, True), cells_main(a), []
    print(f"[clip] {ex.MC.shape[1]} crown columns; cue and measurement edge flags agree on {100 * ex.edge_agree[0]:.3f}% "
          f"(top) and {100 * ex.edge_agree[1]:.3f}% (bottom) of {ex.edge_agree[2]} measured frames")
    for (mod, cond, how), files in sorted(cells.items()):
        embs = {s: load_emb(files[s]) for s in sorted(files)}
        for name in ("same", "cross"):
            gseq, pseq = PROTOCOLS[name]
            base, done = None, {}
            for full_body in (False, True):
                for meas in GRID_MEASURE:
                    for unit in ("frame", "window", "recording"):
                        o = argparse.Namespace(unit=unit, full_body=full_body,
                                               measure=meas in ("every frame", "full-body frames", "by clip"),
                                               measure_only=meas.endswith("alone"),
                                               measure_on=GRID_ON.get(meas, "all"))
                        parts = []
                        for s in sorted(files):
                            r, subj, _ = match(embs[s], gseq, pseq, o, ex)
                            parts.append(((r == 1).astype(float), subj))
                        people, R = person_rates(parts)
                        base = base or (people, R)            # the first setting: frame, all probes, network
                        both = np.intersect1d(people, base[0])
                        D = R[:, np.searchsorted(people, both)] - base[1][:, np.searchsorted(base[0], both)]
                        v, lo, hi = people_seeds_interval(R)
                        d, dlo, dhi = people_seeds_interval(D)
                        done[full_body, meas, unit] = (people, R)
                        vs = dict(against=None, minus_step1=None, minus_step1_lo=None, minus_step1_hi=None)
                        if meas in GRID_AGAINST:  # the same probes and units: the same people and seeds
                            p1, R1 = done[full_body, GRID_AGAINST[meas], unit]
                            if not (np.array_equal(people, p1) and R.shape == R1.shape):
                                sys.exit(f"error: grid {mod} {cond} {name}: {meas} and {GRID_AGAINST[meas]} differ in people")
                            vs = dict(zip(("minus_step1", "minus_step1_lo", "minus_step1_hi"),
                                          people_seeds_interval(R - R1)), against=GRID_AGAINST[meas])
                        rows.append(dict(modality=mod, input=cond, network=how, protocol=name, seeds=sorted(files),
                                         probes="full-body" if full_body else "all", measurements=meas, unit=unit,
                                         n_units=int(len(parts[0][1])), n_people=int(np.isfinite(R).any(0).sum()),
                                         unit_rank1=float(np.mean([p[0].mean() for p in parts])),
                                         person_rank1=v, lo=lo, hi=hi, minus_frame=d, minus_frame_lo=dlo,
                                         minus_frame_hi=dhi, **vs))
    print("per-person rank-1 (people weighted equally) [95% interval, people and seeds resampled]; "
          "minus: the same minus the network on single frames of all probes, paired; vs: by clip (alone) "
          "minus full-body frames (alone), paired")
    for r in rows:
        print(f"{r['modality']:5s} {r['input']:14s} {r['network']:10s} {r['protocol']:5s} probes {r['probes']:9s} "
              f"measurements {r['measurements']:16s} {r['unit']:9s} {r['n_units']:5d} units {r['n_people']:2d} people  "
              f"{100 * r['person_rank1']:5.1f} [{100 * r['lo']:5.1f}, {100 * r['hi']:5.1f}]  "
              f"(per unit {100 * r['unit_rank1']:5.1f})  minus {100 * r['minus_frame']:+5.1f} "
              f"[{100 * r['minus_frame_lo']:+5.1f}, {100 * r['minus_frame_hi']:+5.1f}]"
              + (f"  vs {r['against']} {100 * r['minus_step1']:+5.1f} [{100 * r['minus_step1_lo']:+5.1f}, "
                 f"{100 * r['minus_step1_hi']:+5.1f}]" if r["against"] else ""))
    write_result(a.out, f"grid_{tag_E(a)}", dict(E=a.E, E_siamese=a.E_siamese, n_boot=N_BOOT, rows=rows))



def cmd_ensemble(a):
    """Seed ensembles of the triplet network: each complete group of SEED_GROUPS scored as one
    network (unit_scores) in the recipe the options give, against the mean of its own single
    seeds, same and cross. Per-person rank-1; the ensemble and its gain over its singles (paired
    per person) resample people only (the ensemble uses the seeds up), the singles people and
    seeds; colour minus depth for both. The verdict is the rule fixed before the results (step 4
    of the accuracy plan): stop if either group gains under 1 point; go if both gain 2 points or
    more with intervals above 0; unclear otherwise."""
    import warnings
    ex, rows, R = extra_for(a), [], {}
    for (mod, cond, how), files in sorted(cells_main(a).items()):
        if how != NET:
            continue
        for gi, grp in enumerate(SEED_GROUPS):
            if not all(s in files for s in grp):
                continue
            e = load_net([files[s] for s in grp])
            for name in ("same", "cross"):
                parts = [((r == 1).astype(float), su) for r, su, _ in
                         (match(x, *PROTOCOLS[name], a, ex) for x in [e] + [dict(e, ens=[F]) for F in e["ens"]])]
                people, Ri = person_rates(parts)          # row 0 the ensemble, then its single seeds
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    D = Ri[:1] - np.nanmean(Ri[1:], 0, keepdims=True)
                    per_seed = [float(np.nanmean(r)) for r in Ri[1:]]
                R[mod, cond, gi, name] = (people, Ri)
                rows.append(dict(modality=mod, input=cond, group=gi, seeds=list(grp), protocol=name,
                                 ensemble=people_seeds_interval(Ri[:1]), singles=people_seeds_interval(Ri[1:]),
                                 per_seed=per_seed, minus_singles=people_seeds_interval(D)))
    verdicts = []
    for key in sorted({(r["modality"], r["input"], r["protocol"]) for r in rows}):
        d = [r["minus_singles"] for r in rows if (r["modality"], r["input"], r["protocol"]) == key]
        if len(SEED_GROUPS) > 1 and len(d) == len(SEED_GROUPS):     # the rule compares two groups
            v = ("stop" if any(x < 0.01 for x, _, _ in d)
                 else "go" if all(x >= 0.02 and lo > 0 for x, lo, _ in d) else "unclear")
            verdicts.append(dict(zip(("modality", "input", "protocol"), key), verdict=v))
    cmd = [dict(input=c, group=gi, protocol=n, ensembles=people_seeds_interval(Ri[:1] - Rd[:1]),
                singles=people_seeds_interval(Ri[1:] - Rd[1:]))        # the singles seed-matched
           for (m, c, gi, n), (pp, Ri) in sorted(R.items()) if m == "rgb" and ("depth", c, gi, n) in R
           for pd, Rd in [R["depth", c, gi, n]] if np.array_equal(pp, pd)]
    pct = lambda t: f"{100 * t[0]:5.1f} [{100 * t[1]:5.1f}, {100 * t[2]:5.1f}]"
    print(f"setting: {setting(a)}; per-person rank-1 (people weighted equally); ensemble: people resampled; "
          f"singles: people and seeds resampled")
    for r in rows:
        print(f"{r['modality']:5s} {r['input']:14s} seeds {','.join(map(str, r['seeds'])):10s} {r['protocol']:5s} "
              f"ensemble {pct(r['ensemble'])}  singles {pct(r['singles'])}  per seed "
              + " ".join(f"{100 * v:.1f}" for v in r["per_seed"]) + f"  ensemble minus singles {pct(r['minus_singles'])}")
    for v in verdicts:
        print(f"verdict {v['modality']} {v['input']} {v['protocol']}: {v['verdict']}")
    for c in cmd:
        print(f"colour minus depth {c['input']} group {c['group']} {c['protocol']}: ensembles {pct(c['ensembles'])}, "
              f"singles {pct(c['singles'])}")
    write_result(a.out, f"ensemble_{tag_E(a)}_{setting(a)}",
                 dict(E=a.E, setting=setting(a), seed_groups=SEED_GROUPS, n_boot=N_BOOT, rows=rows,
                      verdicts=verdicts, colour_minus_depth=cmd))

FOLD_ARMS = ("one", "two", "two22")


def fold_cells(a, arms):
    """{(modality, 'scale_removed, arm <arm>', network): {seed: the 4 fold files}} for every seed
    whose 4 fold networks all exist."""
    cells = {}
    for how in nets(a):
        for mod in MODALITIES:
            for arm in arms:
                for seed in range(5):
                    files = [os.path.join(a.out, f"emb_fold{k}_{arm}_{mod}_scale_removed_{how}_s{seed}_"
                                                 f"e{epoch_of(a, how)}.npz") for k in range(4)]
                    if all(os.path.exists(f) for f in files):
                        cells.setdefault((mod, f"scale_removed, arm {arm}", how), {})[seed] = files
    return cells


def cmd_folds(a):
    """Two-session training: every person decided by the network of the fold that held it out,
    across sessions (first-session gallery, Walking probes). The gallery holds 28 candidates
    (the fold's 7 and 21 single-session people), or with --gallery7 the fold's 7 alone, which
    is the fair comparison for arm two22, whose network was trained on those 21."""
    ex, res, out = extra_for(a), {}, {}
    for how in nets(a):
        sfx = "" if how == NET else f"_{pair_name(how)}"
        for mod in MODALITIES:
            for arm in FOLD_ARMS:
                per_seed = {}
                for seed in range(5):
                    files = [os.path.join(a.out, f"emb_fold{k}_{arm}_{mod}_scale_removed_{how}_s{seed}_"
                                                 f"e{epoch_of(a, how)}.npz") for k in range(4)]
                    if not all(os.path.exists(f) for f in files):
                        continue
                    ok, subj, prow, fold_rate = [], [], [], []
                    for f in files:
                        e = load_emb(f)
                        seven = sorted(set(e["subject"][e["seq"] == SEQ_WALK].tolist())) if a.gallery7 else None
                        S, cands, s, pr = unit_scores(e, SEQ_A, SEQ_WALK, a, ex, seven)
                        r = ranks_of(S, cands, s)
                        ok.append((r == 1).astype(float)); subj.append(s); prow.append(pr)
                        fold_rate.append(float((r == 1).mean()))
                    order = np.argsort(np.concatenate(prow), kind="stable")
                    per_seed[seed] = (np.concatenate(ok)[order], np.concatenate(subj)[order], fold_rate)
                if not per_seed:
                    continue
                lo, hi = interval([(v[0], v[1]) for v in per_seed.values()])
                rate = float(np.mean([v[0].mean() for v in per_seed.values()]))
                res[(how, mod, arm)] = per_seed
                out[f"{mod}_{arm}{sfx}"] = dict(seeds=sorted(per_seed), rank1=rate, lo=lo, hi=hi)
                print(f"{how:22s} {mod:5s} arm {arm}: rank-1 {100 * rate:.1f} [{100 * lo:.1f}, {100 * hi:.1f}] "
                      f"seeds {sorted(per_seed)}")
            for x, y in (("two", "one"), ("two22", "two"), ("two22", "one")):
                if (how, mod, x) in res and (how, mod, y) in res:
                    diff, lo, hi, each, seeds = paired(res[(how, mod, x)], res[(how, mod, y)])
                    out[f"{mod}_{x}_minus_{y}{sfx}"] = dict(diff=diff, lo=lo, hi=hi, per_seed=each, seeds=seeds)
                    print(f"{how:22s} {mod:5s} arm {x} minus arm {y}: {100 * diff:+.1f} [{100 * lo:+.1f}, "
                          f"{100 * hi:+.1f}]  per seed " + " ".join(f"{100 * v:+.1f}" for v in each))
        for arm in FOLD_ARMS:
            if (how, "rgb", arm) in res and (how, "depth", arm) in res:
                diff, lo, hi, each, seeds = paired(res[(how, "rgb", arm)], res[(how, "depth", arm)])
                out[f"colour_minus_depth_{arm}{sfx}"] = dict(diff=diff, lo=lo, hi=hi, per_seed=each, seeds=seeds)
                print(f"{how:22s} arm {arm}: colour minus depth {100 * diff:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
    for how in nets(a)[1:]:
        for mod in MODALITIES:
            for arm in FOLD_ARMS:
                s, t = (how, mod, arm), (NET, mod, arm)
                if s in res and t in res:
                    diff, lo, hi, each, seeds = paired(res[s], res[t])
                    out[f"{mod}_{arm}_{pair_name(how)}_minus_triplet"] = dict(diff=diff, lo=lo, hi=hi, per_seed=each,
                                                                              seeds=seeds)
                    print(f"{mod:5s} arm {arm}: {pair_name(how)} minus triplet {100 * diff:+.1f} [{100 * lo:+.1f}, "
                          f"{100 * hi:+.1f}]")
    print("gallery: " + ("the fold's 7 test people (chance 1 in 7)" if a.gallery7 else "28 candidates"))
    write_result(a.out, f"folds_{tag_E(a)}_{setting(a)}{'_gallery7' if a.gallery7 else ''}", out)


def auroc(pos, neg):
    """Probability that an enrolled probe's best score exceeds an unknown probe's (ties half)."""
    neg = np.sort(np.asarray(neg, dtype=np.float64))
    pos = np.asarray(pos, dtype=np.float64)
    below = np.searchsorted(neg, pos, side="left")
    equal = np.searchsorted(neg, pos, side="right") - below
    return float((below + 0.5 * equal).sum() / (len(pos) * len(neg)))


FPIRS = (0.01, 0.10)
CURVE = (0.01, 0.02, 0.05, 0.10, 0.20, 0.50)
N_UNSEEN = 15
N_OPEN_BOOT = 2000
SEED_GROUPS = (tuple(range(5)), tuple(range(5, 10)))   # seed ensembles: each complete group scored as one network
NET_ALONE = "network alone"                            # reject: every other scoring is paired with it
THRESHOLD_RULE = ("each split's threshold from the never-enrolled probes of the other splits (test people, never "
                  "the split's own); AUROC needs no threshold")


def held_out(splits):
    """Per split of one network: the never-enrolled probe scores of its other splits, sorted,
    with their people, then the split's own (never-enrolled best scores and people, enrolled
    best scores, named correctly, enrolled people)."""
    out = []
    for j, (tu, su, tk, ok, sk) in enumerate(splits):
        u = np.concatenate([s[0] for i, s in enumerate(splits) if i != j])
        p = np.concatenate([s[1] for i, s in enumerate(splits) if i != j])
        o = np.argsort(u, kind="stable")
        out.append((u[o], p[o], tu, su, tk, ok, sk))
    return out


def open_rates(prepared, f, c):
    """(TPIR, FPIR) at the target FPIR f, every person weighted by c. Each split's threshold is
    the smallest held-out never-enrolled score above which at most a share f of the held-out
    probes lies; a probe is accepted when its best score exceeds the threshold. A split whose
    held-out probes all have weight 0 has no threshold; its enrolled probes are the people of
    those held-out probes, so they have weight 0 too, and the split is left out. A rate with no
    probe of weight above 0 is unknown (NaN)."""
    hit = n = fa = m = 0.0
    for u, p, tu, su, tk, ok, sk in prepared:
        cum = np.cumsum(c[p])
        if not len(u) or cum[-1] == 0:
            if c[sk].sum() > 0:
                sys.exit("error: a split has enrolled probes but no held-out never-enrolled probes to set "
                         "its threshold on")
            continue
        tau = u[min(int(np.searchsorted(cum, (1 - f) * cum[-1] - 1e-9)), len(u) - 1)]
        hit += (c[sk] * (ok & (tk > tau))).sum()
        n += c[sk].sum()
        fa += (c[su] * (tu > tau)).sum()
        m += c[su].sum()
    return (hit / n if n else np.nan), (fa / m if m else np.nan)


def open_boot(prepared, f, k):
    """Replicates of the seed-averaged TPIR at f: k people drawn with replacement (the same draws
    for every cell, a person's enrolled and never-enrolled probes together), every threshold
    set again in each replicate."""
    rng = np.random.default_rng(0)
    reps = np.empty(N_OPEN_BOOT)
    for b in range(N_OPEN_BOOT):
        c = np.bincount(rng.integers(0, k, k), minlength=k).astype(np.float64)
        reps[b] = np.mean([open_rates(p, f, c)[0] for p in prepared])
    return reps


def cmd_reject(a):
    """Open-set identification (module docstring): the main networks with 4 splits of 21 enrolled
    and 7 never enrolled, or with --folds the fold networks of arms one and two, each of a fold's
    7 never enrolled in turn with the other 6 and 15 unseen single-session people enrolled.
    Reported per cell: rank-1 among the enrolled without rejection, the AUROC of enrolled against
    never-enrolled best scores (within each network, averaged), TPIR at FPIR 1% and 10% with the
    FPIR reached (every threshold from the other splits of the same network), the DET points,
    and colour minus depth and each other network minus triplet in TPIR on identical draws
    of people."""
    if (a.measure or a.measure_only) and a.rule != "tnorm":
        sys.exit("error: reject takes --measure only with --rule tnorm: otherwise the combined scores are "
                 "standardised per probe, so the best one says how far the top candidate stands out, not how "
                 "close it is, and a threshold on it cannot reject people who were never enrolled")
    if a.ensemble and (a.rule != "tnorm" or a.folds):
        sys.exit("error: --ensemble needs --rule tnorm and the main runs (a summed standardised score cannot "
                 "be thresholded without the T-norm)")
    ex, rows, boots, aboots = extra_for(a), [], {}, {}
    if a.folds:
        jobs = [(key, "cross", files) for key, files in sorted(fold_cells(a, ("one", "two")).items())]
    else:
        cells = cells_main(a)
        if a.ensemble:               # each complete seed group of the triplet network as one network
            cells = {k: {i: [v[s] for s in G] for i, G in enumerate(SEED_GROUPS) if all(s in v for s in G)}
                     for k, v in cells.items() if k[2] == NET}
        jobs = [(key, name, files) for key, files in sorted(cells.items()) for name in ("same", "cross")]
    if a.rule == "tnorm":            # needs the stranger cohort of each run (runs cohort)
        if a.folds:
            sys.exit("error: --rule tnorm is for the main runs (their cohort is the 22 training people)")
        jobs = [(k, n, {s: f for s, f in files.items()
                        if all(os.path.exists(cohort_path(x)) for x in ([f] if isinstance(f, str) else f))})
                for k, n, files in jobs]
        for k, n, files in jobs:
            if not files:
                print(f"[skip] {', '.join(k)}, {n}: no cohort embeddings at this checkpoint")
        jobs = [j for j in jobs if j[2]]
        if not jobs:
            sys.exit("error: no cohort embeddings found; run the cohort runs first (paper3.py runs cohort)")
    opts = [(NET_ALONE, argparse.Namespace(**{**vars(a), "measure": False, "measure_only": False}))]
    if a.measure or a.measure_only:  # every other scoring on identical files, splits and units
        opts.append(("measurements alone" if a.measure_only else "network + measurements", a))
    for ((mod, cond, how), name, files), (label, o) in [(j, x) for j in jobs for x in opts]:
        gseq, pseq = PROTOCOLS[name]
        per_seed, ver = [], []
        for seed in sorted(files):
            networks = []
            for f in (files[seed] if a.folds else [files[seed]]):
                e = load_net(f, a.rule == "tnorm")
                if a.folds:
                    seven = sorted(set(e["subject"][e["seq"] == pseq].tolist()))
                    others = sorted(set(e["subject"][e["seq"] == gseq].tolist()) - set(seven))
                    unseen = hash_order(others, TEST_SALT + "-distractors")[:N_UNSEEN]
                    turns = [([h], [s for s in seven if s != h] + unseen) for h in seven]
                else:
                    test28 = sorted(set(e["subject"].tolist()))
                    turns = [(held, [s for s in test28 if s not in held]) for held in test_folds(test28)]
                splits = []
                for held, enrolled in turns:
                    S, cands, psub, _ = unit_scores(e, gseq, pseq, o, ex, enrolled)
                    top, pred, unk = S.max(1), cands[S.argmax(1)], np.isin(psub, held)
                    true = S[np.where(~unk)[0], np.searchsorted(cands, psub[~unk])]
                    splits.append((top[unk], psub[unk], top[~unk], pred[~unk] == psub[~unk], psub[~unk], true))
                networks.append(splits)
            per_seed.append(networks)
            if not a.folds:          # probe-to-person verification: every unit against all 28 enrolled
                ver.append(unit_scores(e, gseq, pseq, o, ex)[:3])
        people = np.unique(np.concatenate([np.concatenate([s[1], s[4]]) for nw in per_seed for sp in nw for s in sp]))
        closed, aucs, prepared, diag = [], [], [], []
        for networks in per_seed:
            oks, sks, auc_nw, prep = [], [], [], []
            for splits in networks:
                tu, su, tk, ok, sk, true = (np.concatenate([s[i] for s in splits]) for i in range(6))
                oks.append(ok); sks.append(sk); auc_nw.append(auroc(tk, tu))
                # why rejection works or not: the best score of enrolled probes named correctly or
                # wrongly, against that of never-enrolled probes, and the true person's score itself
                diag.append(dict(best_correct=float(tk[ok].mean()) if ok.any() else None,
                                 best_wrong=float(tk[~ok].mean()) if (~ok).any() else None,
                                 best_unknown=float(tu.mean()), true_score=float(true.mean()),
                                 auroc_correct_vs_unknown=auroc(tk[ok], tu) if ok.any() else None,
                                 auroc_wrong_vs_unknown=auroc(tk[~ok], tu) if (~ok).any() else None,
                                 auroc_true_vs_unknown=auroc(true, tu)))
                prep += held_out([(s[0], np.searchsorted(people, s[1]), s[2], s[3], np.searchsorted(people, s[4]))
                                  for s in splits])
            closed.append((np.concatenate(oks).astype(float), np.concatenate(sks)))
            aucs.append(float(np.mean(auc_nw)))
            prepared.append(prep)
        one = np.ones(len(people))
        point = {f: np.mean([open_rates(p, f, one) for p in prepared], axis=0) for f in CURVE}
        row = dict(modality=mod, input=cond, network=how, protocol=name, scoring=label,
                   seeds=[s for g in sorted(files) for s in SEED_GROUPS[g]] if a.ensemble else sorted(files),
                   closed_rank1=float(np.mean([p[0].mean() for p in closed])),
                   closed_interval=interval(closed), auroc=float(np.mean(aucs)), auroc_per_seed=aucs,
                   det=[dict(fpir_target=f, tpir=float(point[f][0]), fpir=float(point[f][1])) for f in CURVE],
                   diagnosis={k: (float(np.mean([d[k] for d in diag if d[k] is not None]))
                                  if any(d[k] is not None for d in diag) else None) for k in diag[0]})
        ix = lambda q: np.searchsorted(people, q)
        rej = [[(np.concatenate([s[2] for s in sp]), ix(np.concatenate([s[4] for s in sp])),
                 np.concatenate([s[0] for s in sp]), ix(np.concatenate([s[1] for s in sp]))) for sp in nw]
               for nw in per_seed]
        reps = boot_auroc(rej, len(people))
        aboots[(mod, cond, how, name, label, "rejection AUROC")] = (people, reps, row["auroc"])
        row["auroc_interval"] = [float(x) for x in np.percentile(reps, [2.5, 97.5])]
        if ver:                      # genuine: a unit against its own person; impostors: against the other 27
            vi, va, ve, r1 = [], [], [], []
            for S, cands, psub in ver:
                if not np.isin(cands, people).all():
                    sys.exit("error: verification needs probe units for every enrolled person")
                own = cands[None, :] == psub[:, None]
                i, j = np.broadcast_arrays(ix(psub)[:, None], ix(cands)[None, :])
                vi.append([(S[own], i[own], S[~own], np.stack([i[~own], j[~own]], 1))])
                va.append(auroc(S[own], S[~own])); ve.append(eer(S[own], S[~own]))
                r1.append(((ranks_of(S, cands, psub) == 1).astype(float), psub))
            vreps = boot_auroc(vi, len(people))
            aboots[(mod, cond, how, name, label, "verification AUROC")] = (people, vreps, float(np.mean(va)))
            row.update(verify_auroc=float(np.mean(va)), verify_auroc_per_seed=va,
                       verify_interval=[float(x) for x in np.percentile(vreps, [2.5, 97.5])],
                       verify_eer=float(np.mean(ve)), verify_eer_per_seed=ve,
                       person_rank1_28=people_seeds_interval(person_rates(r1)[1]))
        for f in FPIRS:
            reps = open_boot(prepared, f, len(people))
            boots[(mod, cond, how, name, label, f)] = (people, reps, float(point[f][0]))
            pc = round(100 * f)
            row[f"tpir_fpir{pc}"] = float(point[f][0])
            row[f"tpir_fpir{pc}_interval"] = (float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5)))
            row[f"fpir_reached{pc}"] = float(point[f][1])
        rows.append(row)
    print(f"setting: {setting(a)}; rule {a.rule}{'; seed ensembles' if a.ensemble else ''}; "
          + (f"fold networks, each of a fold's 7 never enrolled in turn, the other 6 and {N_UNSEEN} unseen "
             f"single-session people enrolled" if a.folds else "21 enrolled and 7 never enrolled per split, 4 splits")
          + "; thresholds: " + THRESHOLD_RULE)
    print(f"{'modality':8s} {'input':24s} {'network':22s} {'protocol':9s} {'scoring':22s} rank-1  AUROC [95%]   "
          + "   ".join(f"TPIR at FPIR {round(100 * f)}% [95% interval] (FPIR reached)" for f in FPIRS)
          + "   verification AUROC [95%], EER, per-person rank-1 among 28")
    for r in rows:
        print(f"{r['modality']:8s} {r['input']:24s} {r['network']:22s} {r['protocol']:9s} {r['scoring']:22s} "
              f"{100 * r['closed_rank1']:5.1f}%  {r['auroc']:.3f} [{r['auroc_interval'][0]:.3f}, "
              f"{r['auroc_interval'][1]:.3f}]   "
              + "   ".join(f"{100 * r[f'tpir_fpir{pc}']:5.1f}% [{100 * r[f'tpir_fpir{pc}_interval'][0]:.1f}, "
                         f"{100 * r[f'tpir_fpir{pc}_interval'][1]:.1f}] ({100 * r[f'fpir_reached{pc}']:.1f}%)"
                         for pc in (round(100 * f) for f in FPIRS))
              + (f"   {r['verify_auroc']:.3f} [{r['verify_interval'][0]:.3f}, {r['verify_interval'][1]:.3f}], "
                 f"{100 * r['verify_eer']:.1f}%, {100 * r['person_rank1_28'][0]:.1f}" if "verify_auroc" in r else ""))
        if a.diagnose:
            d = r["diagnosis"]
            fmt = lambda v, p=3: "n/a" if v is None else f"{v:.{p}f}"
            print(f"    best score: named correctly {fmt(d['best_correct'])}, named wrongly {fmt(d['best_wrong'])}, "
                  f"never enrolled {fmt(d['best_unknown'])}; true person's score {fmt(d['true_score'])}; AUROC "
                  f"against never enrolled: correct {fmt(d['auroc_correct_vs_unknown'], 2)}, wrong "
                  f"{fmt(d['auroc_wrong_vs_unknown'], 2)}, true person's score {fmt(d['auroc_true_vs_unknown'], 2)}")

    def against(mod, cond, how, name, label):
        base = cond[:-len("-rgbmask")] if cond.endswith("-rgbmask") else cond
        out = [("colour minus depth", ("depth", base, how, name, label))] if mod == "rgb" else []
        if how in nets(a)[1:]:
            out.append((f"{pair_name(how)} minus triplet", (mod, cond, NET, name, label)))
        if label != NET_ALONE:
            out.append((f"{label} minus {NET_ALONE}", (mod, cond, how, name, NET_ALONE)))
        return out

    contrasts, auroc_contrasts = [], []
    for (mod, cond, how, name, label, f), (people, reps, t) in sorted(boots.items()):
        for what, other in against(mod, cond, how, name, label):
            other += (f,)
            if other not in boots:
                continue
            people2, reps2, t2 = boots[other]
            if not np.array_equal(people, people2):
                sys.exit(f"error: {what} for {mod}, {cond}, {how}, {name}: the two cells have different people")
            d = reps - reps2
            contrasts.append(dict(contrast=what, modality=mod, input=cond, network=how, protocol=name, scoring=label,
                                  fpir=f, diff=t - t2, lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5))))
            print(f"{what}, {mod}, {cond}, {how}, {name}, {label}, TPIR at FPIR {round(100 * f)}%: "
                  f"{100 * (t - t2):+.1f} [{100 * contrasts[-1]['lo']:+.1f}, {100 * contrasts[-1]['hi']:+.1f}]")
    for (mod, cond, how, name, label, q), (people, reps, t) in sorted(aboots.items()):
        for what, other in against(mod, cond, how, name, label):
            other += (q,)
            if other not in aboots:
                continue
            people2, reps2, t2 = aboots[other]
            if not np.array_equal(people, people2):
                sys.exit(f"error: {what} for {mod}, {cond}, {how}, {name}: the two cells have different people")
            diff = t - t2
            lo, hi = (float(x) for x in np.percentile(reps - reps2, [2.5, 97.5]))
            reading = None           # the readings fixed before the results (step 3 of the accuracy plan)
            if what == f"{label} minus {NET_ALONE}":
                reading = (("improved" if diff >= 0.05 and lo > 0 else "limitation") if q == "rejection AUROC"
                           else "gain" if lo > 0 else "loss" if hi < 0 else "not shown")
            auroc_contrasts.append(dict(contrast=what, quantity=q, modality=mod, input=cond, network=how,
                                        protocol=name, scoring=label, diff=diff, lo=lo, hi=hi, reading=reading))
            print(f"{what}, {q}, {mod}, {cond}, {how}, {name}, {label}: {diff:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                  + (f"  -> {reading}" if reading else ""))
    write_result(a.out, f"reject_{tag_E(a)}_{setting(a)}_{a.rule}{'_ensemble' if a.ensemble else ''}"
                        f"{'_folds' if a.folds else ''}",
                 dict(E=a.E, E_siamese=a.E_siamese, setting=setting(a), rule=a.rule, folds=a.folds,
                      ensemble=a.ensemble, n_open_boot=N_OPEN_BOOT, threshold_rule=THRESHOLD_RULE,
                      rows=rows, contrasts=contrasts, auroc_contrasts=auroc_contrasts))


def boot_auroc(per_seed, k, n_boot=N_OPEN_BOOT):
    """Replicates of the seed-averaged AUROC: k people drawn with replacement (default_rng(0): the
    same draws for every cell and scoring, whatever its number of seeds) and the seeds drawn with
    replacement (default_rng(1)). per_seed[s]: one (positives, their people, negatives, their
    people) per network, people as indices; a negative with two people (an impostor: probe a,
    prototype b) counts c[a] c[b] times, as in pairs; a seed's networks are averaged."""
    import warnings
    w = lambda c, i: c[i] if i.ndim == 1 else c[i[:, 0]] * c[i[:, 1]]
    per_seed = [[(p, ip, q[o], iq[o]) for p, ip, q, iq in nw for o in [np.argsort(q, kind="stable")]]
                for nw in per_seed]
    rp, rs, n, reps = np.random.default_rng(0), np.random.default_rng(1), len(per_seed), np.empty(n_boot)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for b in range(n_boot):
            c = np.bincount(rp.integers(0, k, k), minlength=k).astype(np.float64)
            reps[b] = np.nanmean([np.nanmean([weighted_auroc(p, w(c, ip), q, w(c, iq))
                                              if w(c, ip).sum() > 0 and w(c, iq).sum() > 0 else np.nan
                                              for p, ip, q, iq in per_seed[s]]) for s in rs.integers(0, n, n)])
    return reps


N_PAIRS = 10000          # same-person pairs, and as many different-person pairs, per protocol
N_PAIR_BOOT = 1000


def weighted_auroc(pos, wpos, neg, wneg):
    """AUROC with a weight per score (people drawn several times in a bootstrap count several times)."""
    o = np.argsort(neg, kind="stable")
    neg, wneg = neg[o], wneg[o]
    cum = np.concatenate([[0.0], np.cumsum(wneg)])
    below = cum[np.searchsorted(neg, pos, side="left")]
    equal = cum[np.searchsorted(neg, pos, side="right")] - below
    return float((wpos * (below + 0.5 * equal)).sum() / (wpos.sum() * wneg.sum()))


def eer(pos, neg):
    """Equal error rate: where the share of different-person pairs accepted equals the share of
    same-person pairs rejected (thresholds at 2,001 quantiles of all scores)."""
    t = np.quantile(np.concatenate([pos, neg]), np.linspace(0, 1, 2001))
    far = (neg[None, :] >= t[:, None]).mean(1)
    frr = (pos[None, :] < t[:, None]).mean(1)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2)


def draw_pairs(e, gseq, pseq, rng):
    """Random pairs of an enrolment image and a probe image: N_PAIRS of the same person and
    N_PAIRS of two different people, chosen uniformly over people and then over frames."""
    P = np.array(sorted(set(e["subject"][e["seq"] == pseq].tolist())))
    gi = [np.where((e["seq"] == gseq) & (e["subject"] == s))[0] for s in P]
    pi = [np.where((e["seq"] == pseq) & (e["subject"] == s))[0] for s in P]
    c = rng.integers(0, len(P), N_PAIRS)                       # the person of each same-person pair
    a = rng.integers(0, len(P), N_PAIRS)                       # two different people per other pair
    b = (a + rng.integers(1, len(P), N_PAIRS)) % len(P)
    same = np.array([[rng.choice(gi[i]), rng.choice(pi[i])] for i in c])
    diff = np.array([[rng.choice(gi[i]), rng.choice(pi[j])] for i, j in zip(a, b)])
    return P, same, c, diff, a, b


def cmd_pairs(a):
    """Verification on random pairs: is an enrolment image and a probe image the same person?
    The same pairs (fixed seed, chosen by manifest row) are scored for every trained network, by
    the head's logit (siamese) or the cosine (the others). Reported: AUROC of same-person against
    different-person scores, with a 95% interval from resampling people (seeds averaged in every
    replicate), the equal error rate, and colour minus depth and each other network minus
    triplet in AUROC on identical pairs and identical draws of people. With --folds the fold
    networks of arms one, two and two22 (normalised person): each fold network is scored on
    pairs of its fold's 7 people, whom it never saw (N_PAIRS of each kind per fold), its AUROC
    and EER are averaged over the 4 folds and then the seeds, the people are resampled over all
    28, and the arms are compared on identical pairs and identical draws of people."""
    if a.folds:
        cells = fold_cells(a, FOLD_ARMS)
    else:
        cells = {k: {s: [f] for s, f in v.items()} for k, v in cells_main(a).items() if k[2] in nets(a)}
    rows, boots, aucs_of = [], {}, {}
    for (mod, cond, how), files in sorted(cells.items()):
        for name in ("same", "cross"):
            gseq, pseq = PROTOCOLS[name]
            aucs, eers, per_seed = [], [], []
            for seed in sorted(files):
                parts, fold_auc, fold_eer = [], [], []
                for path in files[seed]:      # one file per network: the main network, or each fold's
                    e = load_emb(path)
                    F = e["feats"].astype(np.float32)
                    F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
                    P, same, ps, diff, da, db = draw_pairs(e, gseq, pseq, np.random.default_rng(0))
                    gs = pair_scores(F, same[:, 0], same[:, 1], head_of(e))
                    ds = pair_scores(F, diff[:, 0], diff[:, 1], head_of(e))
                    fold_auc.append(auroc(gs, ds)); fold_eer.append(eer(gs, ds))
                    parts.append((P, gs, ps, ds, da, db))
                people_all = np.array(sorted(set().union(*[set(p[0].tolist()) for p in parts])))
                per_seed.append([(gs, g[ps], ds, g[da], g[db]) for P, gs, ps, ds, da, db in parts
                                 for g in [np.searchsorted(people_all, P)]])
                aucs.append(float(np.mean(fold_auc))); eers.append(float(np.mean(fold_eer)))

            def boot_auc(gs, wg, ds, wd):     # a network none of whose drawn people form a pair counts not
                return weighted_auroc(gs, wg, ds, wd) if wg.sum() > 0 and wd.sum() > 0 else np.nan

            rng, n = np.random.default_rng(1), len(people_all)
            reps = []
            for _ in range(N_PAIR_BOOT):     # resample people; a pair counts as often as its people
                c = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
                reps.append(np.mean([np.nanmean([boot_auc(gs, c[gp], ds, c[d1] * c[d2])
                                                 for gs, gp, ds, d1, d2 in nets_of_seed])
                                     for nets_of_seed in per_seed]))
            reps = np.array(reps)
            boots[(mod, cond, how, name)] = reps
            aucs_of[(mod, cond, how, name)] = float(np.mean(aucs))
            rows.append(dict(modality=mod, input=cond, network=how, protocol=name, seeds=sorted(files),
                             auroc=float(np.mean(aucs)), lo=float(np.percentile(reps, 2.5)),
                             hi=float(np.percentile(reps, 97.5)), eer=float(np.mean(eers)),
                             accuracy_at_eer=float(1 - np.mean(eers)), auroc_per_seed=aucs, eer_per_seed=eers))
    print(f"random pairs: {N_PAIRS} same-person and {N_PAIRS} different-person pairs per protocol"
          + (" and fold network, among the fold's 7 people" if a.folds else "")
          + ", enrolment image against probe image")
    w = 24 if a.folds else 16
    print(f"{'modality':8s} {'input':{w}s} {'network':22s} {'protocol':8s} AUROC [95% interval]   EER    accuracy at EER")
    for r in rows:
        print(f"{r['modality']:8s} {r['input']:{w}s} {r['network']:22s} {r['protocol']:8s} {r['auroc']:.3f} "
              f"[{r['lo']:.3f}, {r['hi']:.3f}]   {100 * r['eer']:4.1f}%  {100 * r['accuracy_at_eer']:5.1f}%"
              + ("  EER per seed " + " ".join(f"{100 * v:.1f}" for v in r["eer_per_seed"]) if a.folds else ""))
    diffs = []
    for (mod, cond, how, name), reps in sorted(boots.items()):
        against = []
        if mod == "rgb":
            against.append(("colour minus depth", ("depth", cond, how, name)))
        against += [(what, (mod, cond, ref, name)) for what, ref in against_of(how, a)]
        if a.folds:                   # the training data against each other, same network and pairs
            arm = cond.rsplit(" ", 1)[1]
            for x, y in (("two", "one"), ("two22", "two"), ("two22", "one")):
                if arm == x:
                    against.append((f"arm {x} minus arm {y}", (mod, f"scale_removed, arm {y}", how, name)))
        for what, other in against:
            if other not in boots:
                continue
            d = reps - boots[other]
            diffs.append(dict(contrast=what, modality=mod, input=cond, network=how, protocol=name,
                              diff=aucs_of[(mod, cond, how, name)] - aucs_of[other],
                              lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5))))
            print(f"{what}, AUROC, {mod}, {cond}, {how}, {name}: {diffs[-1]['diff']:+.3f} "
                  f"[{diffs[-1]['lo']:+.3f}, {diffs[-1]['hi']:+.3f}]")
    write_result(a.out, f"pairs_{tag_E(a)}{'_folds' if a.folds else ''}",
                 dict(E=a.E, E_siamese=a.E_siamese, folds=a.folds, n_pairs=N_PAIRS, rows=rows, contrasts=diffs))


# ----------------------------------------------------------------------------- window pairs

N_WIN_BOOT = 1000        # replicates (people and seeds resampled) of the window-pair AUROC intervals
FARS = (0.01, 0.10)      # false-accept rates at which the share of same-person pairs accepted is given
WIN_SCORINGS = ("network", "measurements", "network + measurements",
                "measurements, two-day weights", "network + measurements, two-day weights")


def window_blocks(e, ok, seq, people, n=None):
    """The windows of one recording, cut as unit_scores cuts its probe units: n (WINDOW)
    consecutive frames (rows ok, in frame order) of each person in people. (subject of each
    window, the windows as index arrays into e)."""
    n = n or WINDOW
    subj, blocks = [], []
    p = np.where((e["seq"] == seq) & ok & np.isin(e["subject"], people))[0]
    for s in np.unique(e["subject"][p]):
        idx = p[e["subject"][p] == s]
        idx = idx[np.argsort(e["frame"][idx], kind="stable")]
        for i in range(0, len(idx) - n + 1, n):
            subj.append(s)
            blocks.append(idx[i:i + n])
    return np.array(subj), blocks


def window_codes(F, blocks):
    """Each window's code: the mean of its frames' L2-normalised features, normalised again."""
    F = F.astype(np.float32)
    F = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
    W = np.stack([F[b].mean(0) for b in blocks])
    return W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)


def window_measures(M, rows, blocks):
    """Each window's measurements: the per-column median over its frames (NaN where none measured)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.stack([np.nanmedian(M[rows[b]], 0) for b in blocks])


def measure_pair_scores(A, B, w):
    """Minus the root mean square of the weighted differences between every window of A and every
    window of B, over the columns both have (NaN where they share none)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return -np.sqrt(np.nanmean(((A[:, None, :] - B[None, :, :]) * w) ** 2, 2))


def fold_pairs(fg, fp):
    """{(f, g), f <= g: where a pair's two people lie in folds f and g}."""
    lo, hi = np.minimum.outer(fg, fp), np.maximum.outer(fg, fp)
    return {(f, g): (lo == f) & (hi == g) for f in np.unique(lo) for g in np.unique(hi) if f <= g
            and ((lo == f) & (hi == g)).any()}


def pair_weights(ex, two28):
    """{(f, g): measurement weights} learnt (drift_weights) from the people outside folds f and g."""
    folds = test_folds(two28)
    return {(f, g): drift_weights(ex.M, *ex.drift_rows,
                                  sorted(set(two28) - set(folds[f]) - set(folds[g])))
            for f in range(len(folds)) for g in range(f, len(folds))}


def measure_two_day_z(A, B, fg, fp, imp, W):
    """measure_pair_scores with each pair's weights learnt without the pair's two folds (W from
    pair_weights), standardised as znorm_by_others: by the different-person pairs (imp) whose two
    people both lie outside the pair's two folds, those reference pairs scored with the pair's
    own weights, so nothing of the pair's two folds sets its weights or its reference. A pair not
    scored (NaN) gets 0."""
    Z = np.zeros(imp.shape)
    for (f, g), sel in fold_pairs(fg, fp).items():
        S = measure_pair_scores(A, B, W[(f, g)])
        out = ~np.isin(fg, [f, g])[:, None] & ~np.isin(fp, [f, g])[None, :]
        ref = S[imp & out & np.isfinite(S)]
        Z[sel] = (S[sel] - ref.mean()) / max(float(ref.std()), 1e-12)
    Z[~np.isfinite(Z)] = 0.0
    return Z


def znorm_by_others(S, fg, fp, imp):
    """Each pair's score standardised by the different-person pairs (imp) whose two people both lie
    outside the pair's two folds, so nothing of the pair's own people sets it; a pair not scored
    (NaN) gets 0, the different-person mean."""
    Z = np.zeros(S.shape)
    for (f, g), sel in fold_pairs(fg, fp).items():
        out = ~np.isin(fg, [f, g])[:, None] & ~np.isin(fp, [f, g])[None, :]
        ref = S[imp & out & np.isfinite(S)]
        Z[sel] = (S[sel] - ref.mean()) / max(float(ref.std()), 1e-12)
    Z[~np.isfinite(Z)] = 0.0
    return Z


def tar_at(pos, neg, far):
    """Share of same-person pairs accepted at the threshold that accepts the share far of the
    different-person pairs (a pair is accepted above the threshold)."""
    return float((pos > np.quantile(neg, 1 - far)).mean())


def cmd_winpairs(a):
    """The goal's measure: are a few seconds of images and another few seconds of images the same
    person? Every window (WINDOW consecutive full-body frames) of the gallery recording of the 28
    is paired with every window of their probe recording: same-person pairs against
    different-person pairs, all of them. Scores: the cosine of the two windows' codes
    (window_codes); minus the distance between their median measurements, with equal weights or
    with two-day weights learnt from the people outside the pair's two folds (pair_weights); each
    standardised by the different-person pairs of the people outside the pair's two folds
    (znorm_by_others; the two-day measurements by measure_two_day_z, whose reference pairs are
    scored with the pair's own weights), and summed for network + measurements. Nothing is fitted
    on a pair's own people. Reported per cell, protocol and scoring: AUROC with a 95% interval
    resampling people and seeds (boot_auroc, N_WIN_BOOT), the equal error rate, and the share of
    same-person pairs accepted at 1% and 10% false accepts; paired AUROC contrasts on identical
    pairs and draws: measurements added, two-day weights against equal, and each network against
    triplet. --window sets the frames per window; --folds scores the fold networks
    (winpairs_folds); --partners adds silhouette networks to the depth network (winpairs_partners)."""
    ex = Extra(a.prep, True)
    n = a.window or WINDOW
    if a.partners:
        return winpairs_partners(a, ex, n)
    if a.folds:
        return winpairs_folds(a, ex, n)
    cells = {k: v for k, v in cells_main(a).items() if k[2] in nets(a)}
    rows, reps_of, cache = [], {}, {}
    for (mod, cond, how), files in sorted(cells.items()):
        for name, (gseq, pseq) in PROTOCOLS.items():
            per, pts, sizes = {sc: [] for sc in WIN_SCORINGS}, {sc: [] for sc in WIN_SCORINGS}, None
            for seed in sorted(files):
                e = load_emb(files[seed])
                ok = ex.full_body[e["rows"]]
                two28 = sorted(set(e["subject"][e["seq"] != SEQ_A].tolist()))
                people = np.array(two28)
                fold = {s: f for f, h in enumerate(test_folds(two28)) for s in h}
                gs, gb = window_blocks(e, ok, gseq, two28, n)
                ps, pb = window_blocks(e, ok, pseq, two28, n)
                fg, fp = np.array([fold[s] for s in gs]), np.array([fold[s] for s in ps])
                same = gs[:, None] == ps[None, :]
                if tuple(two28) not in cache:
                    cache[tuple(two28)] = pair_weights(ex, two28)
                Ag, Ap = window_measures(ex.M, e["rows"], gb), window_measures(ex.M, e["rows"], pb)
                z = lambda S: znorm_by_others(S, fg, fp, ~same)
                zn = z(window_codes(e["feats"], gb) @ window_codes(e["feats"], pb).T)
                ze = z(measure_pair_scores(Ag, Ap, np.ones(ex.M.shape[1])))
                zt = measure_two_day_z(Ag, Ap, fg, fp, ~same, cache[tuple(two28)])
                I, J = np.broadcast_arrays(np.searchsorted(people, gs)[:, None], np.searchsorted(people, ps)[None, :])
                sizes = dict(gallery_windows=len(gb), probe_windows=len(pb), same_pairs=int(same.sum()),
                             different_pairs=int((~same).sum()), people=len(people))
                for sc, S in zip(WIN_SCORINGS, (zn, ze, zn + ze, zt, zn + zt)):
                    pos, neg = S[same], S[~same]
                    per[sc].append([(pos, I[same], neg, np.stack([I[~same], J[~same]], 1))])
                    pts[sc].append((auroc(pos, neg), eer(pos, neg), *(tar_at(pos, neg, f) for f in FARS)))
            for sc in WIN_SCORINGS:
                reps = boot_auroc(per[sc], sizes["people"], N_WIN_BOOT)
                reps_of[(mod, cond, how, name, sc)] = (reps, sorted(files))
                m = np.mean(pts[sc], 0)
                rows.append(dict(modality=mod, input=cond, network=how, protocol=name, scoring=sc,
                                 seeds=sorted(files), **sizes, auroc=float(m[0]),
                                 lo=float(np.percentile(reps, 2.5)), hi=float(np.percentile(reps, 97.5)),
                                 auroc_per_seed=[float(p[0]) for p in pts[sc]], eer=float(m[1]),
                                 **{f"tar_far{round(100 * f)}": float(v) for f, v in zip(FARS, m[2:])}))
    contrasts = []
    for (mod, cond, how, name, sc), (reps, seeds) in sorted(reps_of.items()):
        against = []
        if sc == "network + measurements":
            against.append(("measurements added", (mod, cond, how, name, "network")))
        if sc.endswith("two-day weights"):
            against.append(("two-day weights minus equal", (mod, cond, how, name, sc[:-len(", two-day weights")])))
        if sc != "measurements" and not sc.startswith("measurements,"):
            against += [(what, (mod, cond, ref, name, sc)) for what, ref in against_of(how, a)]
        for what, other in against:
            if other not in reps_of or reps_of[other][1] != seeds:
                continue
            d = reps - reps_of[other][0]
            this = next(r["auroc"] for r in rows if (r["modality"], r["input"], r["network"], r["protocol"],
                                                       r["scoring"]) == (mod, cond, how, name, sc))
            ref_a = next(r["auroc"] for r in rows if (r["modality"], r["input"], r["network"], r["protocol"],
                                                        r["scoring"]) == other)
            contrasts.append(dict(contrast=what, modality=mod, input=cond, network=how, protocol=name,
                                  scoring=sc, diff=this - ref_a, lo=float(np.nanpercentile(d, 2.5)),
                                  hi=float(np.nanpercentile(d, 97.5))))
    print(f"window against window: {n} consecutive full-body frames on each side, every pair of the 28, "
          "scores standardised by the different-person pairs of the people outside the pair's two folds")
    print(f"{'modality':8s} {'input':15s} {'network':20s} {'protocol':14s} {'scoring':40s} windows  "
          "AUROC [95% interval]   EER    accepted at 1% / 10% false accepts")
    for r in rows:
        print(f"{r['modality']:8s} {r['input']:15s} {r['network']:20s} {r['protocol']:14s} {r['scoring']:40s} "
              f"{r['gallery_windows']}/{r['probe_windows']}  {r['auroc']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]  "
              f"{100 * r['eer']:5.1f}%  {100 * r['tar_far1']:5.1f}% / {100 * r['tar_far10']:5.1f}%")
    for c in contrasts:
        print(f"{c['contrast']}, AUROC, {c['modality']} {c['input']} {c['network']}, {c['protocol']}, {c['scoring']}: "
              f"{c['diff']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]")
    write_result(a.out, f"winpairs_{tag_E(a)}_w{n}", dict(E=a.E, E_siamese=a.E_siamese, window=n,
                                                          rows=rows, contrasts=contrasts))


def winpairs_folds(a, ex, n):
    """winpairs --folds: the fold networks of arms one, two and two22 (normalised person), each on
    the window pairs of its own fold's 7 people, whom it never saw, by the network's cosine alone
    (one network's pairs share one scale, so nothing is standardised). AUROC, EER and the accepted
    shares are averaged over the 4 fold networks and then the seeds; the interval resamples the
    28 people and the seeds; the arms are compared on identical pairs and draws."""
    rows, reps_of = [], {}
    for (mod, cond, how), files in sorted(fold_cells(a, FOLD_ARMS).items()):
        for name, (gseq, pseq) in PROTOCOLS.items():
            per, pts = [], []
            for seed in sorted(files):
                got, everyone = [], set()
                for path in files[seed]:
                    e = load_emb(path)
                    ok = ex.full_body[e["rows"]]
                    seven = sorted(set(e["subject"][e["seq"] != SEQ_A].tolist()))
                    everyone |= set(seven)
                    gs, gb = window_blocks(e, ok, gseq, seven, n)
                    ps, pb = window_blocks(e, ok, pseq, seven, n)
                    got.append((gs, ps, window_codes(e["feats"], gb) @ window_codes(e["feats"], pb).T))
                people = np.array(sorted(everyone))
                nets_, pt = [], []
                for gs, ps, S in got:
                    same = gs[:, None] == ps[None, :]
                    I, J = np.broadcast_arrays(np.searchsorted(people, gs)[:, None],
                                               np.searchsorted(people, ps)[None, :])
                    pos, neg = S[same], S[~same]
                    nets_.append((pos, I[same], neg, np.stack([I[~same], J[~same]], 1)))
                    pt.append((auroc(pos, neg), eer(pos, neg), *(tar_at(pos, neg, f) for f in FARS)))
                per.append(nets_)
                pts.append(np.mean(pt, 0))
            reps = boot_auroc(per, len(people), N_WIN_BOOT)
            reps_of[(mod, cond, how, name)] = (reps, sorted(files))
            m = np.mean(pts, 0)
            rows.append(dict(modality=mod, input=cond, network=how, protocol=name, scoring="network",
                             seeds=sorted(files), people=len(people), auroc=float(m[0]),
                             lo=float(np.percentile(reps, 2.5)), hi=float(np.percentile(reps, 97.5)),
                             auroc_per_seed=[float(p[0]) for p in pts], eer=float(m[1]),
                             **{f"tar_far{round(100 * f)}": float(v) for f, v in zip(FARS, m[2:])}))
    contrasts = []
    auc = {(r["modality"], r["input"], r["network"], r["protocol"]): r["auroc"] for r in rows}
    for (mod, cond, how, name), (reps, seeds) in sorted(reps_of.items()):
        arm = cond.rsplit(" ", 1)[1]
        for x, y in (("two", "one"), ("two22", "two"), ("two22", "one")):
            other = (mod, f"scale_removed, arm {y}", how, name)
            if arm != x or other not in reps_of or reps_of[other][1] != seeds:
                continue
            d = reps - reps_of[other][0]
            contrasts.append(dict(contrast=f"arm {x} minus arm {y}", modality=mod, network=how, protocol=name,
                                  diff=auc[(mod, cond, how, name)] - auc[other],
                                  lo=float(np.nanpercentile(d, 2.5)), hi=float(np.nanpercentile(d, 97.5))))
    print(f"window against window, fold networks: {n} consecutive full-body frames on each side, the pairs of "
          "each fold network's own 7 people, the network's cosine")
    for r in rows:
        print(f"{r['modality']:8s} {r['input']:26s} {r['network']:10s} {r['protocol']:14s} {r['auroc']:.3f} "
              f"[{r['lo']:.3f}, {r['hi']:.3f}]  EER {100 * r['eer']:5.1f}%  accepted at 1% / 10% false accepts "
              f"{100 * r['tar_far1']:5.1f}% / {100 * r['tar_far10']:5.1f}%  per seed "
              + " ".join(f"{v:.3f}" for v in r["auroc_per_seed"]))
    for c in contrasts:
        print(f"{c['contrast']}, AUROC, {c['modality']} {c['network']}, {c['protocol']}: {c['diff']:+.3f} "
              f"[{c['lo']:+.3f}, {c['hi']:+.3f}]")
    write_result(a.out, f"winpairs_{tag_E(a)}_w{n}_folds", dict(E=a.E, window=n, folds=True, rows=rows,
                                                                 contrasts=contrasts))


def codes_on(e, blocks, ref):
    """Window codes of network e for windows cut on ref's frames (blocks index ref's rows); e may
    embed other frames than ref, so its rows are matched."""
    if np.array_equal(e["rows"], ref["rows"]):
        return window_codes(e["feats"], blocks)
    at = {r: i for i, r in enumerate(e["rows"].tolist())}
    return window_codes(e["feats"], [np.array([at[r] for r in ref["rows"][b].tolist()]) for b in blocks])


def label_free(X):
    """X standardised by the mean and SD of all its pairs (no labels used); 0 where not scored."""
    Z = (X - np.nanmean(X)) / max(float(np.nanstd(X)), 1e-12)
    Z[~np.isfinite(Z)] = 0.0
    return Z


def winpairs_partners(a, ex, n):
    """winpairs --partners: the depth network (normalised person, triplet at --E) + the two-day
    measurements + one silhouette network as partner (each network of --partners at its own
    checkpoint, epoch_of), seed with seed, on the seeds that the depth network and every partner
    have; and the same with each network's seeds averaged (an ensemble: the mean of the seeds'
    cosines, one seed set). On all 28 as winpairs: each cosine standardised by znorm_by_others, the
    measurements by measure_two_day_z. With --folds, the main network (arm main) and the fold
    networks of each arm whose 4 fold networks exist for those seeds, each on its own fold's 7
    people (the main network on each fold's 7 in turn), every score standardised by all the pairs of
    that fold (label_free: no other people's pairs share a fold network's scale) and the
    measurements weighted by that fold's two-day weights (learnt from the other 21); AUROC, EER and
    the accepted shares are averaged over the 4 folds, then the seeds. Paired AUROC contrasts on
    identical pairs and draws: each partner added, each partner minus the first, and with --folds
    each arm minus arm main."""
    partners = a.partners.split(",")
    depth = lambda s: os.path.join(a.out, f"emb_main_depth_scale_removed_{NET}_s{s}_e{a.E}.npz")
    sil = lambda p, s: os.path.join(a.out, f"emb_main_depth_sil_scaled_{p}_s{s}_e{epoch_of(a, p)}.npz")
    fold = lambda arm, k, s: os.path.join(a.out, f"emb_fold{k}_{arm}_depth_scale_removed_{NET}_s{s}_e{a.E}.npz")
    seeds = [s for s in range(10) if os.path.exists(depth(s)) and all(os.path.exists(sil(p, s)) for p in partners)]
    if not seeds:
        sys.exit(f"error: no seed has the depth network at --E and every partner in {a.out}")
    cache = {}

    def ld(path):
        if path not in cache:
            cache[path] = load_emb(path)
        return cache[path]
    e0 = ld(depth(seeds[0]))
    two28 = sorted(set(e0["subject"][e0["seq"] != SEQ_A].tolist()))
    people, folds, W = np.array(two28), test_folds(two28), pair_weights(ex, two28)
    fold_of = {s: f for f, h in enumerate(folds) for s in h}
    arms = (["main"] + [arm for arm in FOLD_ARMS if all(os.path.exists(fold(arm, k, s)) for k in range(4)
                                                       for s in seeds)]) if a.folds else ["all 28"]
    scorings = [("depth", False, None), ("depth + measurements", True, None)] + \
               [(f"depth + measurements + {p}", True, p) for p in partners]

    def tup(S, gs, ps):
        same = gs[:, None] == ps[None, :]
        I, J = np.broadcast_arrays(np.searchsorted(people, gs)[:, None], np.searchsorted(people, ps)[None, :])
        return S[same], I[same], S[~same], np.stack([I[~same], J[~same]], 1)

    rows, reps_of = [], {}
    for name, (gseq, pseq) in PROTOCOLS.items():
        for arm in arms:
            units = []           # per seed, per unit (all 28, or each fold): windows, scale, cosines, measurements
            for s in seeds:
                us = []
                for k in (range(4) if a.folds else [None]):
                    e = ld(depth(s)) if arm in ("main", "all 28") else ld(fold(arm, k, s))
                    who = two28 if k is None else folds[k]
                    if arm not in ("main", "all 28") and sorted(set(e["subject"][e["seq"] != SEQ_A].tolist())) != sorted(who):
                        sys.exit(f"error: {fold(arm, k, s)} is not the network of fold {k}'s people")
                    ok = ex.full_body[e["rows"]]
                    gs, gb = window_blocks(e, ok, gseq, who, n)
                    ps, pb = window_blocks(e, ok, pseq, who, n)
                    Ag, Ap = window_measures(ex.M, e["rows"], gb), window_measures(ex.M, e["rows"], pb)
                    if k is None:
                        fg, fp = np.array([fold_of[x] for x in gs]), np.array([fold_of[x] for x in ps])
                        imp = gs[:, None] != ps[None, :]
                        std = lambda X, fg=fg, fp=fp, imp=imp: znorm_by_others(X, fg, fp, imp)
                        zm = measure_two_day_z(Ag, Ap, fg, fp, imp, W)
                    else:
                        std, zm = label_free, label_free(measure_pair_scores(Ag, Ap, W[(k, k)]))
                    C = {p: codes_on(ld(sil(p, s)), gb, e) @ codes_on(ld(sil(p, s)), pb, e).T for p in partners}
                    us.append((gs, ps, std, window_codes(e["feats"], gb) @ window_codes(e["feats"], pb).T, C, zm))
                if units and not all(np.array_equal(u[0], v[0]) and np.array_equal(u[1], v[1])
                                     for u, v in zip(us, units[0])):
                    sys.exit(f"error: the seeds of arm {arm} cut different windows, so they cannot be averaged")
                units.append(us)
            avg = [(gs, ps, std, np.mean([us[i][3] for us in units], 0),       # each unit, the seeds averaged
                    {p: np.mean([us[i][4][p] for us in units], 0) for p in partners}, zm)
                   for i, (gs, ps, std, _, _, zm) in enumerate(units[0])]
            for label, meas, p in scorings:
                comb = lambda gs, ps, std, X, C, zm: tup(std(X) + (zm if meas else 0) + (std(C[p]) if p else 0), gs, ps)
                for key, per in ((label, [[comb(*u) for u in us] for us in units]),
                                 (f"seeds averaged: {label}", [[comb(*u) for u in avg]])):
                    if key.startswith("seeds averaged") and not meas:
                        continue
                    pts = [np.mean([(auroc(t[0], t[2]), eer(t[0], t[2]), *(tar_at(t[0], t[2], f) for f in FARS))
                                    for t in nw], 0) for nw in per]
                    reps = boot_auroc(per, len(people), N_WIN_BOOT)
                    reps_of[(arm, name, key)] = reps
                    m = np.mean(pts, 0)
                    rows.append(dict(arm=arm, protocol=name, scoring=key, seeds=seeds, people=len(people),
                                     auroc=float(m[0]), lo=float(np.percentile(reps, 2.5)),
                                     hi=float(np.percentile(reps, 97.5)), auroc_per_seed=[float(x[0]) for x in pts],
                                     eer=float(m[1]), **{f"tar_far{round(100 * f)}": float(v) for f, v in zip(FARS, m[2:])}))
    auc = {(r["arm"], r["protocol"], r["scoring"]): r["auroc"] for r in rows}
    contrasts = []
    for (arm, name, key), reps in reps_of.items():
        pre = "seeds averaged: " if key.startswith("seeds averaged") else ""
        against = []
        for i, p in enumerate(partners):
            if key.endswith(f" + {p}"):
                against.append((f"{p} added", (arm, name, f"{pre}depth + measurements")))
                if i:
                    against.append((f"{p} minus {partners[0]}", (arm, name, key[:-len(p)] + partners[0])))
        if arm not in ("main", "all 28"):
            against.append((f"arm {arm} minus arm main", ("main", name, key)))
        for what, other in against:
            d = reps - reps_of[other]
            contrasts.append(dict(contrast=what, arm=arm, protocol=name, scoring=key, against=list(other),
                                  diff=auc[(arm, name, key)] - auc[other],
                                  lo=float(np.nanpercentile(d, 2.5)), hi=float(np.nanpercentile(d, 97.5))))
    print(f"window against window: {n} consecutive full-body frames on each side, the depth network + the two-day "
          f"measurements + a silhouette network ({', '.join(partners)}), seeds {seeds}; "
          + ("each fold's own 7 people, every score standardised by all the pairs of its fold" if a.folds
             else "all 28, standardised as winpairs"))
    for r in rows:
        print(f"{r['arm']:6s} {r['protocol']:13s} {r['scoring']:62s} AUROC {r['auroc']:.3f} [{r['lo']:.3f}, "
              f"{r['hi']:.3f}]  EER {100 * r['eer']:5.1f}%  accepted at 1% / 10% false accepts "
              f"{100 * r['tar_far1']:5.1f}% / {100 * r['tar_far10']:5.1f}%")
    for c in contrasts:
        print(f"{c['contrast']}, AUROC, arm {c['arm']}, {c['protocol']}, {c['scoring']}: {c['diff']:+.3f} "
              f"[{c['lo']:+.3f}, {c['hi']:+.3f}]")
    write_result(a.out, f"winpairs_{tag_E(a)}_w{n}_partners" + ("_folds" if a.folds else ""),
                 dict(E=a.E, window=n, partners=partners, folds=a.folds, seeds=seeds, rows=rows, contrasts=contrasts))


# ----------------------------------------------------------------------------- view

FX = 575.816                       # Kinect v1 depth focal length in pixels of the 640-wide frame (hiride_metric)
TORSO = (0.20, 0.50)               # the torso band: rows this share of the mask's height below its top
VIEW_TOL = 0.08                    # a view-matched prototype uses gallery frames within this width ratio
FRONTAL = 0.90                     # a width ratio at or above this faces the camera (or turns its back)


def torso_width(depth, mask):
    """Width of the torso band in millimetres, or nan: the median over the band's rows of the
    mask's span across the row at the row's median depth, pixel j of a W-wide shard being 640 / W
    pixels of the frame. Nan where the band reaches the side of the frame. From depth and the
    mask alone, no skeleton."""
    m = mask > 0
    rows = np.where(m.any(1))[0]
    if len(rows) < 10:
        return np.nan
    top, h = rows[0], rows[-1] - rows[0] + 1
    w = []
    for i in range(top + int(TORSO[0] * h), top + int(TORSO[1] * h) + 1):
        j = np.where(m[i])[0]
        z = depth[i][m[i] & (depth[i] > 0)]
        if len(j) < 3 or len(z) < 3:
            continue
        if j[0] == 0 or j[-1] == m.shape[1] - 1:
            return np.nan
        w.append((j[-1] - j[0] + 1) * 640 / m.shape[1] * float(np.median(z)) / FX)
    return float(np.median(w)) if len(w) >= 5 else np.nan


def view_ratio(a, files):
    """{manifest row: width ratio} for every row of the embedding files: the torso width
    (torso_width) over the 95th percentile of the widths of that person in that sequence, about
    1 facing the camera or turned away from it and about 0.55 side-on. The widths are computed
    once from the depth shards of --prep and kept in view_width.npz in --out."""
    rows, subj, seq = [], [], []
    for f in files:
        d = np.load(f)
        rows.append(d["rows"]); subj.append(d["subject"]); seq.append(d["seq"])
    rows, first = np.unique(np.concatenate(rows), return_index=True)
    subj, seq = np.concatenate(subj)[first], np.concatenate(seq)[first]
    path = os.path.join(a.out, "view_width.npz")
    if not os.path.exists(path):
        from hiride_train import open_shards
        imgs, masks, where = open_shards(a.prep, "depth")
        order = sorted(range(len(rows)), key=lambda k: where[int(rows[k])])     # shard order
        width = np.full(len(rows), np.nan)
        for n, k in enumerate(order):
            tag, pos = where[int(rows[k])]
            width[k] = torso_width(np.asarray(imgs[tag][pos]), np.asarray(masks[tag][pos]))
            if (n + 1) % 5000 == 0:
                print(f"[view] {n + 1}/{len(rows)} frames")
        np.savez(path + ".part.npz", rows=rows, width=width, torso=np.array(TORSO))
        os.replace(path + ".part.npz", path)
    d = np.load(path)
    if not np.allclose(d["torso"], TORSO) or not np.array_equal(d["rows"], rows):
        sys.exit(f"error: {path} was made with another torso band or for other embeddings")
    width, ratio = d["width"], np.full(len(rows), np.nan)
    for s in np.unique(subj):
        for q in np.unique(seq):
            k = (subj == s) & (seq == q) & np.isfinite(width)
            if k.any():
                ratio[k] = width[k] / np.percentile(width[k], 95)
    return dict(zip(rows.tolist(), ratio.tolist()))


def matched_scores(G, gsub, gview, P, pview):
    """(candidates, cosine of each probe to each candidate's prototype of the gallery frames
    whose width ratio is within VIEW_TOL of the probe's rounded to 0.01, share of probe-candidate
    pairs that used the prototype of all frames instead): it is used where the probe has no
    ratio or the candidate no frame in that range."""
    cands = np.array(sorted(set(gsub.tolist())))
    G, P = G.astype(np.float32), P.astype(np.float32)
    M = (gsub[None, :] == cands[:, None]).astype(np.float32)          # candidate x gallery frame
    unit = lambda X: X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    S = P @ unit(M @ G).T                                              # the prototypes of all frames
    key = np.round(pview, 2)
    fell = int(np.isnan(key).sum()) * len(cands)
    for v in np.unique(key[np.isfinite(key)]):
        sel = np.abs(np.nan_to_num(gview, nan=1e9) - v) <= VIEW_TOL + 1e-9
        cnt = M[:, sel].sum(1)
        idx = key == v
        S[idx] = P[idx] @ unit(np.where(cnt[:, None] > 0, M[:, sel] @ G[sel], M @ G)).T
        fell += int(idx.sum()) * int((cnt == 0).sum())
    return cands, S, fell / max(S.size, 1)


def cmd_view(a):
    """Does matching the view help? Each frame's view is its torso width ratio (view_ratio),
    from depth and the mask, no skeleton; it tells how far a person is turned, not whether
    towards or away from the camera. The triplet networks at --E (full frame and normalised
    person, both modalities) score the same probe frames against prototypes of every gallery
    frame, as table does, and against view-matched prototypes (matched_scores). Reported: the
    views of each sequence of the 28 test people, rank-1 of both rules on all probes and on
    the probes facing the camera, and matched minus all on identical probes, with 95% intervals."""
    a.E_siamese = None
    cells = {k: v for k, v in cells_main(a).items() if k[2] == NET and k[1] in INPUTS}
    if not cells:
        sys.exit("error: no main networks at this checkpoint")
    view = view_ratio(a, [f for files in cells.values() for f in files.values()])
    first = load_emb(next(iter(next(iter(cells.values())).values())))
    out = dict(E=a.E, torso=TORSO, view_tol=VIEW_TOL, frontal=FRONTAL, views={}, rows=[], contrasts=[])
    print(f"torso width ratio of the 28 test people's frames (facing the camera at {FRONTAL} or above, "
          f"side-on near 0.55)")
    for seq in (SEQ_A, SEQ_STILL, SEQ_WALK):
        r = np.array([view[int(x)] for x in first["rows"][first["seq"] == seq]])
        f = r[np.isfinite(r)]
        v = out["views"][seq] = dict(frames=len(r), no_ratio=float(np.mean(~np.isfinite(r))),
                                     median=float(np.median(f)), quartiles=[float(q) for q in np.percentile(f, (25, 75))],
                                     facing=float(np.mean(f >= FRONTAL)), turned=float(np.mean(f < 0.7)))
        print(f"  {seq:16s} {len(r):6d} frames  median {v['median']:.2f}  quartiles {v['quartiles'][0]:.2f}-"
              f"{v['quartiles'][1]:.2f}  facing {100 * v['facing']:5.1f}%  below 0.7 {100 * v['turned']:5.1f}%  "
              f"no ratio {100 * v['no_ratio']:.1f}%")
    rules = ("all", "matched", "all, facing probes", "matched, facing probes")
    for (mod, cond, how), files in sorted(cells.items()):
        for name in ("same", "cross"):
            gseq, pseq = PROTOCOLS[name]
            per, fell = {r: {} for r in rules}, []
            for seed, path in sorted(files.items()):
                e = load_emb(path)
                g, p = e["seq"] == gseq, e["seq"] == pseq
                gv = np.array([view[int(x)] for x in e["rows"][g]])
                pv = np.array([view[int(x)] for x in e["rows"][p]])
                psub = e["subject"][p]
                r_all = ranks(e["feats"][g], e["subject"][g], e["feats"][p], psub)
                cands, S, fb = matched_scores(e["feats"][g], e["subject"][g], gv, e["feats"][p], pv)
                r_m = ranks_of(S, cands, psub)
                facing = np.nan_to_num(pv, nan=0.0) >= FRONTAL
                for rule, r, keep in (("all", r_all, slice(None)), ("matched", r_m, slice(None)),
                                      ("all, facing probes", r_all, facing),
                                      ("matched, facing probes", r_m, facing)):
                    per[rule][seed] = ((r[keep] == 1).astype(float), psub[keep])
                fell.append(fb)
            for rule in rules:
                parts = list(per[rule].values())
                if not all(len(x[0]) for x in parts):
                    continue
                lo, hi = interval(parts)
                out["rows"].append(dict(modality=mod, input=cond, protocol=name, rule=rule, seeds=sorted(files),
                                        n_probes=int(len(parts[0][0])), lo=lo, hi=hi,
                                        rank1=float(np.mean([x[0].mean() for x in parts])),
                                        fallback=float(np.mean(fell)) if rule.startswith("matched") else None))
            for probes, base in (("all", "all"), ("facing", "all, facing probes")):
                if all(len(x[0]) for x in per[base].values()):
                    diff, lo, hi, each, _ = paired(per[base.replace("all", "matched")], per[base])
                    out["contrasts"].append(dict(modality=mod, input=cond, protocol=name, probes=probes,
                                                 diff=diff, lo=lo, hi=hi, per_seed=each))
    print(f"{'modality':8s} {'input':14s} {'protocol':8s} {'rule':23s} probes  rank-1 [95% interval]  fallback")
    for r in out["rows"]:
        fb = "" if r["fallback"] is None else f"{100 * r['fallback']:5.1f}%"
        print(f"{r['modality']:8s} {r['input']:14s} {r['protocol']:8s} {r['rule']:23s} {r['n_probes']:6d}  "
              f"{100 * r['rank1']:5.1f} [{100 * r['lo']:5.1f}, {100 * r['hi']:5.1f}]  {fb}")
    for c in out["contrasts"]:
        print(f"matched minus all, {c['modality']}, {c['input']}, {c['protocol']}, {c['probes']} probes: "
              f"{100 * c['diff']:+.1f} [{100 * c['lo']:+.1f}, {100 * c['hi']:+.1f}]  per seed "
              + " ".join(f"{100 * v:+.1f}" for v in c["per_seed"]))
    write_result(a.out, f"view_E{a.E}", out)


# ----------------------------------------------------------------------------- run list

def run_lines(group, net):
    """The run list of a group for one network; the lists of the other networks leave out the
    untrained runs, which have no loss of their own."""
    if group == "inputs":
        L = [f"--kind main --modality {m} --condition {c} --seed {s}"
             for m in MODALITIES for c in MANIP[m] for s in range(5)]
    elif group == "cohort":      # the stranger cohort for rejection, embedded with each main network
        L = [f"--kind main --modality {m} --condition {c} --seed {s} --cohort"
             for m in MODALITIES for c in INPUTS for s in range(5)]
    elif group == "cohortdepth":
        L = [f"--kind main --modality depth --condition {c} --seed {s} --cohort --cohort-e {e}"
             for c in INPUTS for s in range(5) for e in (5, 10)]
    elif group == "depth":
        L = [f"--kind main --modality depth --condition {c} --seed {s}" for c in INPUTS for s in range(5)]
    elif group == "rgbmask":     # colour cut out with a mask from the colour image (paper 2's rgbseg)
        L = [f"--kind main --modality rgb --condition {c} --seed {s} --mask-source rgbseg"
             for c in ("person", "scale_removed", "interior_only") for s in range(5)]
    elif group == "folds":
        L = [f"--kind fold --fold {k} --arm {arm} --modality {m} --condition scale_removed --seed {s}"
             for m in MODALITIES for arm in ("one", "two") for k in range(4) for s in range(5)]
    elif group == "folds43":     # the 21 from both sessions plus the 22 single-session people
        L = [f"--kind fold --fold {k} --arm two22 --modality {m} --condition scale_removed --seed {s}"
             for m in MODALITIES for k in range(4) for s in range(5)]
    elif group == "casia":       # CASIA-B pretraining (after paper3.py casia); ImageNet alone on the silhouettes
        ck = ",".join(str(e) for e in range(1, CASIA_E + 1))
        L = [f"--kind casia --modality depth --condition sil_scaled --seed {s} --init imagenet --epochs {CASIA_E} "
             f"--ckpts {ck}" for s in range(5)]
        L += ["--kind main --modality depth --condition sil_scaled --seed 0 --epochs 0"]
    elif group == "joint":       # CASIA-B's people and the 22 together, every batch drawn from all of them alike
        ck = ",".join(str(e) for e in range(1, CASIA_E + 1))
        L = [f"--kind joint --modality depth --condition sil_scaled --seed {s} --init imagenet --epochs {CASIA_E} "
             f"--ckpts {ck}" for s in range(5)]
    elif group == "casiaft":     # the 22 as the main runs, starting from the CASIA-B network of the same seed
        L = [f"--kind main --modality depth --condition sil_scaled --seed {s} --init casia" for s in range(5)]
    elif group == "scratch":     # paper 2's CNN from scratch: CASIA-B pretraining; and on the 22 alone
        L = [f"--kind casia --modality depth --condition sil_scaled --seed {s} --init scratch "
             f"--epochs {SCRATCH_CASIA_E} --ckpts 2,5,{SCRATCH_CASIA_E}" for s in range(5)]
        L += [f"--kind main --modality depth --condition sil_scaled --seed {s} --init scratch" for s in range(5)]
    elif group == "scratchft":   # the 22, starting from the CASIA-B network from scratch of the same seed
        L = [f"--kind main --modality depth --condition sil_scaled --seed {s} --init scratch-casia" for s in range(5)]
    else:
        L = [f"--kind pilot --fold {k} --modality {m} --condition scale_removed --seed 0"
             for m in MODALITIES for k in range(3)]
        L += [f"--kind main --modality {m} --condition {c} --seed {s}"
              for m in MODALITIES for c in INPUTS for s in range(5)]
        L += [f"--kind main --modality {m} --condition {c} --seed 0 --epochs 0"
              for m in MODALITIES for c in INPUTS]
    if group in ("casia", "casiaft", "scratch", "scratchft", "joint") and net != "triplet":
        return []                # the CASIA-B runs are triplet runs
    return [f"{l} --net {net}" for l in L if net == "triplet" or "--epochs 0" not in l]


def calls(F, subj, seq, gseq, pseq):
    """(candidates, best candidate per probe frame, probe people, best candidate per probe
    recording) under the cosine."""
    g, p = seq == gseq, seq == pseq
    cands, S = scores(F[g], subj[g], F[p])
    who = np.unique(subj[p])
    return cands, S.argmax(1), who, np.stack([S[subj[p] == c].mean(0) for c in who]).argmax(1)


def cmd_relief(a):
    """Does the trained depth network on the normalised person use the depth inside the outline?
    Its saved networks at --E embed the 28 test people's frames (every --every-th) three ways: as
    trained; with every person pixel of valid depth set to the person's median depth (the relief
    removed, the sensor's dropouts inside the outline kept); and with the whole outline at the
    median depth (the silhouette at the body's level). Reported per protocol: rank-1 per frame and
    per recording, the edited minus as trained, and how far the embeddings move (cosine to the
    frame as trained, beside the cosine of a frame to its own recording's mean). Also how much of
    the input the relief spans, and how often the depth network and the silhouette network
    (sil_scaled) name the same person, beside two seeds of the depth network."""
    import types
    import tensorflow as tf
    from hiride_train import open_shards
    a.E_siamese = None
    cells = cells_main(a)
    dep, sil = cells.get(("depth", "scale_removed", NET), {}), cells.get(("depth", "sil_scaled", NET), {})
    wpath = lambda f: f.replace(os.sep + "emb_", os.sep + "w_").replace(".npz", ".weights.h5")
    seeds = [s for s in sorted(dep) if os.path.exists(wpath(dep[s]))][:a.seeds]
    if not seeds:
        sys.exit(f"error: no saved depth scale_removed network at E{a.E}")
    if a.mixed:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    man, _ = load_prep(a.prep)
    e0 = load_emb(dep[seeds[0]])
    k = np.arange(0, len(e0["rows"]), a.every)
    rows, subj, seq = e0["rows"][k], e0["subject"][k].astype(str), e0["seq"][k].astype(str)
    shards = open_shards(a.prep, "depth")
    img = lambda c: load_images(shards, None, man, rows, types.SimpleNamespace(modality="depth", condition=c),
                                dtype=np.float16)
    X, M = img("scale_removed"), img("sil_scaled") > -0.999          # the outline as scale_removed cuts it
    valid = M & (X > -0.999)                                          # depth 0 (a dropout) stays at -1
    zero, off = np.float16(0), np.float16(-1)
    versions = {"as trained": X, "relief removed": np.where(valid, zero, X),
                "silhouette at body level": np.where(M, zero, off)}
    ext = [3000 * float(np.subtract(*np.percentile(x[v], [99, 1]))) for x, v in zip(X[..., 0], valid[..., 0])]
    hole = [1 - v.sum() / max(m.sum(), 1) for v, m in zip(valid[..., 0], M[..., 0])]
    out = dict(E=a.E, seeds=seeds, every=a.every, frames=len(rows), input=dict(
        outline_step=1.0, relief_p1_p99_mm_median=float(np.median(ext)),
        relief_p1_p99_in_input_units=float(np.median(ext)) / 3000, dropout_share_inside_outline=float(np.mean(hole))),
        rows=[], moves={})
    print(f"input: outline step 1.0; relief p1-p99 {np.median(ext):.0f} mm = {np.median(ext) / 3000:.3f} input units "
          f"(median frame); dropouts {100 * np.mean(hole):.1f}% of the outline")
    ok = {(v, p, u): [] for v in versions for p in PROTOCOLS for u in ("frame", "recording")}
    moves = {v: [] for v in versions}
    for s in seeds:
        model, _, _ = build(1, X.shape[1], len(people(man)[0]), pretrained=False, net="triplet")
        model.load_weights(wpath(dep[s]))
        F = {v: embed(match_features(model), x) for v, x in versions.items()}
        saved = load_emb(dep[s])["feats"][k].astype(np.float32)
        out.setdefault("reproduced_cosine_min", []).append(float((F["as trained"] * saved).sum(1).min()))
        for v in versions:
            own = np.zeros(len(rows))
            for (p, q) in {(x, y) for x, y in zip(subj, seq)}:
                i = (subj == p) & (seq == q)
                c = F["as trained"][i].mean(0)
                own[i] = F["as trained"][i] @ (c / np.linalg.norm(c))
            moves[v].append([float((F[v] * F["as trained"]).sum(1).mean()), float(own.mean())])
            for name, (gq, pq) in PROTOCOLS.items():
                cands, cf, who, cr = calls(F[v], subj, seq, gq, pq)
                psub = subj[seq == pq]
                ok[v, name, "frame"].append((cands[cf] == psub, psub))
                ok[v, name, "recording"].append((cands[cr] == who, who))
        tf.keras.backend.clear_session()
    for (v, name, u), parts in ok.items():
        people_, R = person_rates(parts)
        row = dict(version=v, protocol=name, unit=u, rank1=people_seeds_interval(R))
        if v != "as trained":
            row["minus_as_trained"] = people_seeds_interval(R - person_rates(ok["as trained", name, u])[1])
        out["rows"].append(row)
        print(f"  {v:26s} {name:14s} {u:9s} rank-1 {100 * row['rank1'][0]:5.1f} [{100 * row['rank1'][1]:5.1f}, "
              f"{100 * row['rank1'][2]:5.1f}]" + (f"  minus as trained {100 * row['minus_as_trained'][0]:+5.1f} "
                                                   f"[{100 * row['minus_as_trained'][1]:+5.1f}, {100 * row['minus_as_trained'][2]:+5.1f}]"
                                                   if "minus_as_trained" in row else ""))
    for v, m in moves.items():
        out["moves"][v] = dict(cosine_to_as_trained=float(np.mean([x[0] for x in m])),
                               cosine_to_own_recording_mean=float(np.mean([x[1] for x in m])))
        print(f"  {v:26s} cosine to the frame as trained {out['moves'][v]['cosine_to_as_trained']:.3f} "
              f"(a frame to its own recording's mean {out['moves'][v]['cosine_to_own_recording_mean']:.3f})")
    pairs = [("depth~silhouette", dep[s], sil[s]) for s in seeds if s in sil]
    pairs += [("depth~depth", dep[s], dep[t]) for s, t in zip(seeds, seeds[1:] + seeds[:1]) if s != t]
    agree = {}
    for kind, f1, f2 in pairs:
        e1, e2 = load_emb(f1), load_emb(f2)
        if not np.array_equal(e1["rows"], e2["rows"]):
            sys.exit(f"error: {f1} and {f2} embed different frames")
        for name, (gq, pq) in PROTOCOLS.items():
            sj, sq = e1["subject"].astype(str), e1["seq"].astype(str)
            c1 = calls(e1["feats"].astype(np.float32), sj, sq, gq, pq)
            c2 = calls(e2["feats"].astype(np.float32), sj, sq, gq, pq)
            truth = sj[sq == pq]
            wrong = (c1[0][c1[1]] != truth) & (c2[0][c2[1]] != truth)
            agree.setdefault((kind, name), []).append(
                [float(np.mean(c1[1] == c2[1])), float(np.mean(c1[1][wrong] == c2[1][wrong])) if wrong.any() else np.nan,
                 float(np.mean(c1[3] == c2[3]))])
    out["agreement"] = []
    for (kind, name), v in agree.items():
        m = np.nanmean(np.array(v, float), 0)
        out["agreement"].append(dict(pair=kind, protocol=name, frame=m[0], frame_both_wrong=m[1], recording=m[2], n=len(v)))
        print(f"  same call {kind:17s} {name:14s} frame {100 * m[0]:5.1f}%  when both wrong {100 * m[1]:5.1f}%  "
              f"recording {100 * m[2]:5.1f}%  ({len(v)} pairs)")
    write_result(a.out, f"relief_E{a.E}", out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("runs", help="print a run list")
    r.add_argument("group", nargs="?", default="all",
                   choices=("all", "inputs", "folds", "folds43", "rgbmask", "cohort", "cohortdepth", "depth",
                            "casia", "casiaft", "scratch", "scratchft", "joint"))
    r.add_argument("--net", choices=("triplet",) + OTHER_NETS, required=True)
    t = sub.add_parser("train", help="one run")
    t.add_argument("--prep", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--net", choices=("triplet",) + OTHER_NETS, required=True)
    t.add_argument("--kind", choices=("pilot", "main", "fold", "casia", "joint"), required=True,
                   help="casia: train on CASIA-B's people (paper3.py casia first), embed the 28 as main; joint: "
                        "CASIA-B's people and the 22 together, every batch drawn from all of them alike")
    t.add_argument("--fold", type=int, default=0, choices=(0, 1, 2, 3, 4))
    t.add_argument("--arm", choices=("one", "two", "two22"), default="one")
    t.add_argument("--modality", choices=MODALITIES, required=True)
    t.add_argument("--condition", choices=ALL_INPUTS, required=True)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--ckpts", type=lambda s: tuple(int(x) for x in s.split(",")), default=CKPTS)
    t.add_argument("--init", choices=("imagenet", "random", "casia", "scratch", "scratch-casia"), default="imagenet",
                   help="casia: start from the CASIA-B network of the same seed; scratch: paper 2's CNN "
                        "trained from scratch; scratch-casia: start from its CASIA-B network of the same seed")
    t.add_argument("--cohort", action="store_true",
                   help="instead of training: embed the 22 training people with this run's saved network")
    t.add_argument("--cohort-e", type=int, default=5, help="the checkpoint the cohort is embedded with")
    t.add_argument("--mask-source", choices=("user", "rgbseg"), default="user",
                   help="rgbseg: cut colour out with the mask computed from the colour image")
    t.add_argument("--no-mixed", dest="mixed", action="store_false", help="float32 (for CPU tests)")
    p = sub.add_parser("pilot")
    p.add_argument("--out", required=True)
    p = sub.add_parser("casia", help="CASIA-B's silhouettes as one file, from the zip")
    p.add_argument("--zip", required=True, help="GaitDatasetB-silh.zip")
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, default=256, help="the image size of the prep")
    p = sub.add_parser("grid", help="every scoring option on the same networks, per person")
    p.add_argument("--out", required=True)
    p.add_argument("--prep", required=True, help="the full-body flags and the body measurements")
    p.add_argument("--E", type=int, required=True, choices=CKPTS, help="checkpoint of the triplet networks")
    p.add_argument("--E-siamese", type=int, choices=CKPTS,
                   help="checkpoint of the other networks; without it they are not scored")
    p = sub.add_parser("view", help="does matching the view help")
    p.add_argument("--out", required=True)
    p.add_argument("--prep", required=True, help="the depth and mask shards the views come from")
    p.add_argument("--E", type=int, required=True, choices=CKPTS, help="checkpoint of the triplet networks")
    p = sub.add_parser("relief", help="does the depth network use the depth inside the outline")
    p.add_argument("--out", required=True)
    p.add_argument("--prep", required=True, help="the depth and mask shards")
    p.add_argument("--E", type=int, required=True, choices=CKPTS, help="checkpoint of the triplet networks")
    p.add_argument("--seeds", type=int, default=5, help="how many saved depth networks")
    p.add_argument("--every", type=int, default=1, help="every n-th frame of the 28")
    p.add_argument("--no-mixed", dest="mixed", action="store_false", help="float32 (for CPU tests)")
    for name in ("table", "folds", "reject", "pairs", "ensemble"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--E", type=int, required=True, choices=CKPTS, help="checkpoint of the triplet networks")
        p.add_argument("--E-siamese", type=int, choices=CKPTS,
                       help="checkpoint of the other networks; without it they are not scored")
        if name == "pairs":
            p.add_argument("--folds", action="store_true",
                           help="the fold networks of arms one, two and two22, each on pairs of its fold's 7")
            continue
        p.add_argument("--prep", default=None, help="needed by --full-body and --measure")
        p.add_argument("--unit", choices=("frame", "window", "recording"), default="frame")
        p.add_argument("--full-body", action="store_true")
        p.add_argument("--measure", action="store_true", help="add the body measurements to every network")
        p.add_argument("--measure-only", action="store_true", help="score the body measurements alone")
        p.add_argument("--measure-on", choices=("all", "full-body", "clip"), default="all",
                       help="full-body: the measurements only from frames with the whole body in view (gallery "
                            "and probes); the other probe frames keep the network's score alone. clip: " + CLIP_SENTENCE)
        p.add_argument("--measure-match", choices=("median", "nearest"), default="median",
                       help="nearest: each probe frame against the mean distance to a candidate's NEAREST_K "
                            "closest enrolment frames instead of their median")
        if name in ("table", "ensemble"):
            p.add_argument("--net-weights", choices=("equal", "two-day"), default="equal",
                           help="two-day: each of the network's features weighted by one over its spread between "
                                "sessions in the two-session people outside the probe person's fold "
                                "(net_two_day_weights), then the cosine")
            p.add_argument("--net-project", choices=("none", "two-day"), default="none",
                           help="two-day: remove the main day-change directions of the network's features, learnt "
                                "from the two-session people outside the probe person's fold, how many chosen "
                                "inside those people (nap_choice), then the cosine")
        if name != "reject":     # reject: one split's never-enrolled people would shape the others' weights
            p.add_argument("--measure-weights", choices=("equal", "two-day"), default="equal",
                           help="two-day (with --measure-on full-body): each measurement weighted by one over its "
                                "spread between sessions in the two-session people outside the probe person's "
                                "fold (two_day_weights)")
        if name == "folds":
            p.add_argument("--gallery7", action="store_true", help="only the fold's 7 test people in the gallery")
        if name == "reject":
            p.add_argument("--folds", action="store_true", help="the two-session fold networks")
            p.add_argument("--diagnose", action="store_true", help="print why rejection works or not")
            p.add_argument("--ensemble", action="store_true",
                           help="each complete seed group (SEED_GROUPS) of the triplet network as one network; "
                                "needs --rule tnorm")
            p.add_argument("--rule", choices=("best", "tnorm", "consistency"), default="best",
                           help="best: the best score; tnorm: each score against the probe's scores with "
                                "the 22 training people (known strangers); consistency: the share of a "
                                "window's or walk's frames that point to the same person")
    p = sub.add_parser("winpairs")
    p.add_argument("--out", required=True)
    p.add_argument("--E", type=int, required=True, choices=CKPTS, help="checkpoint of the triplet networks")
    p.add_argument("--E-siamese", type=int, choices=CKPTS,
                   help="checkpoint of the other networks; without it they are not scored")
    p.add_argument("--prep", required=True, help="the full-body frames and the body measurements")
    p.add_argument("--window", type=int, help="frames per window (default WINDOW)")
    p.add_argument("--folds", action="store_true", help="the fold networks of arms one, two and two22")
    p.add_argument("--partners", help="comma-separated silhouette networks (e.g. casia-only,casia-joint), each "
                                      "added to the depth network + the two-day measurements (winpairs_partners)")
    a = ap.parse_args(argv)
    if a.cmd == "runs":
        print("\n".join(run_lines(a.group, a.net)))
    elif a.cmd == "train":
        if a.modality == "rgb" and a.condition in ("silhouette", "sil_scaled"):
            sys.exit("error: the silhouettes come from the mask alone and run with --modality depth")
        if a.kind == "fold" and a.fold > 3:
            sys.exit("error: the fold experiment has folds 0 to 3")
        if a.mask_source == "rgbseg" and (a.modality != "rgb" or a.condition in ("full", "bg_plate")):
            sys.exit("error: --mask-source rgbseg is for colour inputs that use the person mask")
        if a.net != "triplet" and not a.epochs:
            sys.exit("error: an untrained network has no loss of its own; the untrained runs use --net triplet")
        from_casia, with_casia = a.init in ("casia", "scratch-casia"), a.kind in ("casia", "joint")
        if (with_casia or from_casia) and (a.modality, a.condition, a.net, a.mask_source) != (
                "depth", "sil_scaled", "triplet", "user"):
            sys.exit("error: the CASIA-B runs are --modality depth --condition sil_scaled --net triplet")
        if (from_casia and a.kind != "main") or ((with_casia or from_casia) and not a.epochs):
            sys.exit("error: CASIA-B pretraining is --kind casia and trains; --init casia and scratch-casia are "
                     "for trained --kind main runs")
        if a.kind == "casia" and a.init not in ("imagenet", "scratch"):
            sys.exit("error: CASIA-B pretraining starts from ImageNet (--init imagenet) or from scratch "
                     "(--init scratch)")
        if a.kind == "joint" and a.init != "imagenet":
            sys.exit("error: the joint training of CASIA-B's people and the 22 starts from ImageNet (--init imagenet)")
        train(a)
    else:
        nw, npj = getattr(a, "net_weights", "equal") == "two-day", getattr(a, "net_project", "none") == "two-day"
        if (nw or npj) and (a.E_siamese is not None or a.measure_only or (nw and npj)):
            sys.exit("error: --net-weights two-day and --net-project two-day change the cosine networks' scores: "
                     "one at a time, not with --E-siamese (the Siamese head) or --measure-only (no network score)")
        {"pilot": cmd_pilot, "table": cmd_table, "folds": cmd_folds, "reject": cmd_reject,
         "pairs": cmd_pairs, "view": cmd_view, "casia": cmd_casia, "grid": cmd_grid,
         "ensemble": cmd_ensemble, "relief": cmd_relief, "winpairs": cmd_winpairs}[a.cmd](a)


if __name__ == "__main__":
    main()
