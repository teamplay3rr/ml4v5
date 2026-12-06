"""Two-way tracking: run the tracker forward AND backward in time over the cached detections,
then fuse the two, and repair same-alliance identity swaps over the whole match.

Why: a forward tracker is good right after it has seen a robot and bad when it re-acquires one
after a gap (that's where identity mix-ups happen). Running backward from later known positions
has the opposite strengths. For each detection the pass that saw that robot most
recently in its own direction of travel (smallest "unseen" time) wins, so every re-acquisition is
decided by the side that was tracking continuously.

After fusing, `repair_identities` looks at each alliance's two robots across the match. Between
risky moments (camera cut, a robot unseen, the two robots close together) identities are
trusted; at each risky moment it decides keep-or-swap with a small Viterbi over appearance
(colour histograms vs each robot's match-wide look) and motion plausibility.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .track import MAX_SPEED, RobotDet, Tracker, hist_distance

RISK_UNSEEN_S = 0.5
FP_HARD = __import__("os").environ.get("VEX_FP_HARD", "1") == "1"   # fingerprint colour = hard constraint
RISK_CLOSE_MM = 550.0
BACKWARD_MARGIN_S = RISK_UNSEEN_S     # backward wins a dispute only if forward was blind this much longer


def to_det(d: dict) -> RobotDet:
    emb = None
    if d.get("emb") is not None:
        emb = np.asarray(d["emb"], np.float32)
        emb /= max(float(np.linalg.norm(emb)), 1e-9)
    fp = d.get("ally_src") == "fingerprint" and not FP_HARD
    return RobotDet(np.array(d["xy"], float), d["conf"], None if fp else d.get("ally"),
                    None if d.get("hist") is None else np.array(d["hist"], np.float32), tuple(d.get("px") or (0, 0)), emb,
                    d.get("ally") if fp else None, d.get("sam"))


@dataclass
class PassResult:
    assign: list[dict[int, tuple[int, float]]]   # per frame: det index -> (track id, unseen-before s)


def run_pass(frames: list[dict], teams: list[str], reverse: bool) -> PassResult:
    tr = Tracker(teams)
    order = range(len(frames) - 1, -1, -1) if reverse else range(len(frames))
    assign: list[dict] = [dict() for _ in frames]
    for fi in order:
        f = frames[fi]
        t = -f["t"] if reverse else f["t"]
        if f["dets"] is None:
            tr.predict(t)
            continue
        dets = [to_det(d) for d in f["dets"]]
        before = [t - x.last_seen if x.started else np.inf for x in tr.tracks]
        for i, j in tr.step(t, dets, f["auto"]):
            assign[fi][j] = (i, float(before[i]))
    return PassResult(assign)


def align_backward(fwd: PassResult, bwd: PassResult, alliance: list[str]) -> list[int]:
    """Backward-pass track ids -> forward ids (they started from opposite ends of the match)."""
    n = len(alliance)
    co = np.zeros((n, n))
    for fa, ba in zip(fwd.assign, bwd.assign):
        for j, (i, _) in fa.items():
            if j in ba:
                co[i, ba[j][0]] += 1
    big = 1e9
    C = -co + np.array([[0 if alliance[a] == alliance[b] else big for b in range(n)] for a in range(n)])
    r, c = linear_sum_assignment(C)
    m = [0] * n
    for a, b in zip(r, c):
        m[b] = a
    return m


def risky_segments(frames: list[dict], labelings: list[list], ka: int, kb: int) -> list[int]:
    """Segment id per frame for one alliance (-1 = camera cut). A new segment starts wherever any
    labeling (forward / backward) re-acquires one of the two robots after > RISK_UNSEEN_S, or the
    two robots come close - the only moments either pass can have swapped them."""
    seg, sid, cur_open = [], -1, False
    last = [{ka: -np.inf, kb: -np.inf} for _ in labelings]
    for fi, f in enumerate(frames):
        if f["dets"] is None:
            seg.append(-1); cur_open = False
            continue
        t, risky = f["t"], not cur_open
        for li, lab in enumerate(labelings):
            got = lab[fi]
            xs = []
            for k in (ka, kb):
                j = got.get(k)
                if j is None:
                    continue
                if t - last[li][k] > RISK_UNSEEN_S:
                    risky = True
                last[li][k] = t
                xs.append(np.array(f["dets"][j]["xy"]))
            if len(xs) == 2 and np.linalg.norm(xs[0] - xs[1]) < RISK_CLOSE_MM:
                risky = True
        if risky:
            sid += 1; cur_open = True
        seg.append(sid)
    return seg


def fuse(frames: list[dict], fwd: PassResult, bwd: PassResult, bmap: list[int], alliance: list[str]):
    """Per frame: robot -> det index, in the forward pass's labels. Returns (assignments, stats).

    1. per alliance, cut the match into segments at every moment either pass could have swapped
       the two robots; inside a segment the backward labels are permuted to agree with forward
       (majority vote) - which robot is which is decided later by repair_identities
    2. per detection: if the passes still disagree, the pass that saw that robot most recently in
       its own direction of travel wins (it didn't just re-acquire it); forward keeps steady tracks,
       backward has to beat it by BACKWARD_MARGIN_S so near-ties can't flip identities frame to frame"""
    f_lab = [{i: j for j, (i, _) in a.items()} for a in fwd.assign]
    b_lab = [{bmap[i]: j for j, (i, _) in a.items()} for a in bwd.assign]
    perm = [dict() for _ in frames]          # per frame: backward robot -> forward robot
    for ally in ("red", "blue"):
        ka, kb = [k for k, a in enumerate(alliance) if a == ally]
        seg = risky_segments(frames, [f_lab, b_lab], ka, kb)
        votes: dict[int, list] = {}
        for fi, sid in enumerate(seg):
            if sid < 0:
                continue
            v = votes.setdefault(sid, [0, 0])
            for k, o in ((ka, kb), (kb, ka)):
                j = b_lab[fi].get(k)
                if j is not None and f_lab[fi].get(k) == j:
                    v[0] += 1
                elif j is not None and f_lab[fi].get(o) == j:
                    v[1] += 1
        for fi, sid in enumerate(seg):
            swap = sid >= 0 and votes[sid][1] > votes[sid][0]
            perm[fi][ka], perm[fi][kb] = (kb, ka) if swap else (ka, kb)
    out, agree, won_f, won_b = [], 0, 0, 0
    for fi, (f, fa, ba) in enumerate(zip(frames, fwd.assign, bwd.assign)):
        if f["dets"] is None:
            out.append(None)
            continue
        claims = []
        for j in range(len(f["dets"])):
            a = fa.get(j)
            b = ba.get(j)
            b = (perm[fi][bmap[b[0]]], b[1]) if b else None
            if a and b and a[0] == b[0]:
                agree += 1
                claims.append((-1e3, j, a[0], ""))
            else:
                if a:
                    claims.append((a[1], j, a[0], "f"))
                if b:   # backward only overrides a forward re-acquisition, never a steady track
                    claims.append((b[1] + BACKWARD_MARGIN_S, j, b[0], "b"))
        got, used = {}, set()
        for unseen, j, k, src in sorted(claims):
            if k in got or j in used:
                continue
            got[k] = j; used.add(j)
            won_f += src == "f"; won_b += src == "b"
        out.append(got)
    return out, {"agree": agree, "disputed_won_by_forward": won_f, "disputed_won_by_backward": won_b}


W_FORWARD = 1.0       # cost of overruling the forward pass's link at a risky moment
W_BACKWARD = 1.0      # ... or the backward pass's link
W_APPEAR = 4.0
W_SWITCH = 0.3
W_KNN = float(__import__("os").environ.get("VEX_W_KNN", 6.0))   # fingerprint evidence (nats per sighting, mean)
KNN_ITERS = 6


def _segments(frames, assign, ka, kb):
    seg_id = risky_segments(frames, [assign], ka, kb)
    segs: dict[int, dict] = {}
    for fi, sid in enumerate(seg_id):
        if sid < 0:
            continue
        sg = segs.setdefault(sid, {"frames": [], "h": {ka: [], kb: []}, "e": {ka: [], kb: []}, "first": {}, "last": {}})
        sg["frames"].append(fi)
        for k in (ka, kb):
            j = assign[fi].get(k)
            if j is None:
                continue
            d = frames[fi]["dets"][j]
            if d.get("hist") is not None:
                sg["h"][k].append(np.array(d["hist"], np.float32))
            if d.get("emb") is not None:
                sg["e"][k].append((d["emb"], frames[fi]["t"]))
            sg["first"].setdefault(k, (frames[fi]["t"], np.array(d["xy"]), fi, j))
            sg["last"][k] = (frames[fi]["t"], np.array(d["xy"]), fi, j)
    return [segs[k] for k in sorted(segs)]


KNN = 7               # neighbours that vote on each sighting's identity
KNN_MIN_DT = float(__import__("os").environ.get("VEX_KNN_DT", 3.0))   # neighbours taken this far away in time, from other segments
KNN_FULL_N = 30       # a segment with this many fingerprints gets full appearance weight


class KnnAppearance:
    """Which of an alliance's two robots is each sighting? Every fingerprint is compared with all
    fingerprints from OTHER segments >= 3 s away; its K nearest vote with their current identity.
    One pair of crops says little (camera angle dominates), but among hundreds of sightings the
    nearest ones are the same robot at a similar angle."""

    def __init__(self, segs, ka, kb):
        E, self.seg, self.lab, T = [], [], [], []
        for si, sg in enumerate(segs):
            for li, k in enumerate((ka, kb)):
                for e, t in sg["e"][k]:
                    E.append(e); self.seg.append(si); self.lab.append(li); T.append(t)
        self.ok = len(E) >= 4 * KNN
        if not self.ok:
            return
        E = np.asarray(E, np.float32)
        E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
        self.seg, self.lab, T = np.array(self.seg), np.array(self.lab), np.array(T)
        S = E @ E.T
        S[(self.seg[:, None] == self.seg[None, :]) | (np.abs(T[:, None] - T[None, :]) < KNN_MIN_DT)] = -9
        k = min(KNN, len(E) - 1)
        self.nn = np.argpartition(-S, k, axis=1)[:, :k]
        self.valid = np.take_along_axis(S, self.nn, 1) > -9
        self.n_seg = np.bincount(self.seg, minlength=len(segs))

    def emissions(self, state: np.ndarray) -> np.ndarray:
        """[segments, 2]: mean -log P(sighting identities | segment state), weighted by evidence."""
        ident = self.lab ^ state[self.seg]                     # identity of every sighting now
        votes1 = (ident[self.nn] * self.valid).sum(1)
        n = self.valid.sum(1)
        p1 = (votes1 + 0.5) / (n + 1.0)                        # P(sighting is robot 1)
        out = np.zeros((len(self.n_seg), 2))
        for st in (0, 1):
            me = self.lab ^ st                                 # identity under this segment state
            nll = -np.log(np.where(me == 1, p1, 1 - p1))
            out[:, st] = np.bincount(self.seg, nll, len(self.n_seg)) / np.maximum(self.n_seg, 1)
        w = np.minimum(self.n_seg, KNN_FULL_N) / KNN_FULL_N
        return out * w[:, None]


def backward_opinion(prev, cur, bwd_lab, ka, kb) -> int | None:
    """Does the backward pass link the two segments straight (0) or crossed (1)? None = no idea."""
    votes = [0, 0]
    for k in (ka, kb):
        end = prev["last"].get(k)
        if end is None:
            continue
        b_end = bwd_lab[end[2]].get(end[3])
        if b_end is None:
            continue
        for k2 in (ka, kb):
            st = cur["first"].get(k2)
            if st is None:
                continue
            if bwd_lab[st[2]].get(st[3]) == b_end:
                votes[0 if k2 == k else 1] += 1
    if votes[0] == votes[1]:
        return None
    return int(votes[1] > votes[0])


def repair_identities(frames: list[dict], assign: list, alliance: list[str], bwd_lab: list | None = None):
    """Decide keep / swap for each alliance at every risky moment, using
      * the forward pass's link (assign already follows it)  - cost W_FORWARD to overrule
      * the backward pass's link (bwd_lab: per frame det -> backward track id) - W_BACKWARD
      * appearance: each segment's colour histograms vs each robot's match-wide look
      * motion: a link that needs faster-than-possible driving is penalised
    Solved exactly with a 2-state Viterbi per alliance, appearance refined by EM.
    Returns (assign, stats)."""
    stats = {"links": 0, "forward_backward_agree": 0, "disagree": 0, "swaps_applied": 0}
    for ally in ("red", "blue"):
        ka, kb = [k for k, a in enumerate(alliance) if a == ally]
        segs = _segments(frames, assign, ka, kb)
        if len(segs) < 2:
            continue
        opin = [None] + [backward_opinion(segs[i - 1], segs[i], bwd_lab, ka, kb) if bwd_lab else None
                         for i in range(1, len(segs))]
        stats["links"] += len(segs) - 1
        stats["forward_backward_agree"] += sum(o == 0 for o in opin[1:])
        stats["disagree"] += sum(o == 1 for o in opin[1:])
        mean_h = [{k: (np.mean(v, 0) if v else None) for k, v in sg["h"].items()} for sg in segs]
        weight = [{k: len(v) for k, v in sg["h"].items()} for sg in segs]
        seed = next((i for i, mh in enumerate(mean_h) if mh[ka] is not None and mh[kb] is not None), 0)
        knn = KnnAppearance(segs, ka, kb)
        if __import__("os").environ.get("VEX_KNN", "0") == "0":   # experimental, off by default
            knn.ok = False
        stats["appearance"] = "dinov2-knn" if knn.ok else "colour-histogram"
        state = np.zeros(len(segs), int)       # 1 = this segment's two labels are swapped
        best = None
        for it in range(KNN_ITERS if knn.ok else 4):
            proto = {}
            em_knn = knn.emissions(state) if knn.ok else None
            for k, o in ((ka, kb), (kb, ka)):
                acc, w = 0, 0
                for si, (st, mh, wt) in enumerate(zip(state, mean_h, weight)):
                    if it == 0 and si != seed:
                        continue
                    src = o if st else k
                    if mh[src] is not None:
                        acc = acc + mh[src] * wt[src]; w += wt[src]
                proto[k] = acc / w if w else None

            def emit(si, st):
                if em_knn is not None:
                    return W_KNN * em_knn[si, st]
                c = 0.0
                for k, o in ((ka, kb), (kb, ka)):
                    src = o if st else k
                    if mean_h[si][src] is not None and proto[k] is not None:
                        c += min(weight[si][src], 30) / 30 * W_APPEAR * hist_distance(proto[k], mean_h[si][src])
                return c

            def trans(si, sp, st):
                a, b = segs[si - 1], segs[si]
                c = 0.0
                for k, o in ((ka, kb), (kb, ka)):
                    e, f = a["last"].get(o if sp else k), b["first"].get(o if st else k)
                    if e and f:
                        need = np.linalg.norm(f[1] - e[1]) / max(f[0] - e[0], 1e-3)
                        c += max(0.0, need / MAX_SPEED - 0.6) * 3.0
                link = sp ^ st                     # 1 = this link crosses the forward pass's labels
                c += W_FORWARD * link + W_SWITCH * link
                if opin[si] is not None:
                    c += W_BACKWARD * (link != opin[si])
                return c

            cost = np.array([emit(0, 0), emit(0, 1) + 5.0])
            back = []
            for si in range(1, len(segs)):
                new, bp = np.zeros(2), np.zeros(2, int)
                for st in (0, 1):
                    opts = [cost[sp] + trans(si, sp, st) for sp in (0, 1)]
                    bp[st] = int(np.argmin(opts)); new[st] = min(opts) + emit(si, st)
                cost = new; back.append(bp)
            st = int(np.argmin(cost)); path = [st]
            for bp in reversed(back):
                st = int(bp[st]); path.append(st)
            state = np.array(path[::-1])
            if knn.ok:
                # EM on a labeling can flip-flop (a swapped block's sightings vote for each other):
                # score each candidate on whole-match consistency and keep the best one seen
                def score(stt):
                    e = knn.emissions(stt)
                    return W_KNN * e[np.arange(len(segs)), stt].sum() + 5.0 * stt[0] + sum(
                        trans(si, stt[si - 1], stt[si]) for si in range(1, len(segs)))
                if it == 0:
                    zero = np.zeros(len(segs), int)
                    best = (score(zero), zero)          # "trust the tracker" baseline
                J = score(state)
                if J < best[0] - 1e-9:
                    best = (J, state.copy())
            if __import__("os").environ.get("VEX_DEBUG_REPAIR"):
                print(ally, "iter", it, "swapped segs", np.flatnonzero(state).tolist(), "final cost", cost.round(2).tolist())
                for si in range(1, len(segs)):
                    t0 = frames[segs[si]["frames"][0]]["t"]
                    if 40 <= t0 <= 95:
                        print(f"   link {si-1}->{si} t={t0:.1f} cross-cost {trans(si, 0, 1):.2f} (stay {trans(si, 0, 0):.2f}) opin {opin[si]}"
                              f" emit keep/swap {emit(si, 0):.2f}/{emit(si, 1):.2f}")
        if best is not None:
            state = best[1]
            stats.setdefault("consistency", {})[ally] = round(float(best[0]), 1)
        stats["swaps_applied"] += int(np.abs(np.diff(np.r_[0, state])).sum())
        for sg, st in zip(segs, state):
            if st:
                for fi in sg["frames"]:
                    got = assign[fi]
                    x, y = got.pop(ka, None), got.pop(kb, None)
                    if y is not None:
                        got[ka] = y
                    if x is not None:
                        got[kb] = x
    return assign, stats


def track_two_way(frames: list[dict], teams: list[str]):
    """Forward association inside steady stretches; forward + backward links (plus appearance and
    motion) decide identities at every risky moment."""
    alliance = ["red", "red", "blue", "blue"]
    fwd = run_pass(frames, teams, reverse=False)
    bwd = run_pass(frames, teams, reverse=True)
    assign = [None if f["dets"] is None else {i: j for j, (i, _) in a.items()} for f, a in zip(frames, fwd.assign)]
    bwd_lab = [{j: i for j, (i, _) in a.items()} for a in bwd.assign]
    assign, stats = repair_identities(frames, assign, alliance, bwd_lab)
    return assign, stats


def forward_only(frames: list[dict], teams: list[str]):
    fwd = run_pass(frames, teams, reverse=False)
    return [None if f["dets"] is None else {i: j for j, (i, _) in a.items()} for f, a in zip(frames, fwd.assign)]
