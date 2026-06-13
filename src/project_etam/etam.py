"""ETAM' -- Error-Tolerant Associative Memory (Liou & Yuan, 1999).

Faithful re-implementation of the per-neuron max-margin training rule used in
Prof. Liou's reference code (csie.ntu.edu.tw/~cyliou/red/demo/hairy/, files
ETAM_train.m and MY_EX1.cpp). Eq. (7-12) of Chapter 6 correspond to:

  (7)  net input      u_i(p) = sum_j w_ij x^p_j  -  theta_i
  (8)  output         s_i(p) = sgn(u_i(p))            (ties -> +1)
  (9)  closest +      d_i^+ = min_{p: x^p_i = +1}  u_i(p)
  (10) closest -      d_i^- = max_{p: x^p_i = -1}  u_i(p)
  (11) threshold      theta_i <- theta_i - (d_i^+ + d_i^-)/2     (midpoint)
  (12) weight rotate  w_i <- w_i + alpha (x^{p+} x^{p+}_i + x^{p-} x^{p-}_i),
                      then renormalise ||w_i|| = 1,
       where p+ = argmin (closest correct +), p- = argmax (closest correct -).

The per-neuron basin radius is r_i = (d_i^+ - d_i^-)/2 ; the loop rotates the
hyperplane and re-centres the threshold to grow it until every stored pattern
is on its correct side or the radius stops improving. This is the SAME
geometric primitive as Homework 1 (fit a separating plane, then shift it to
the midpoint between the closest friend and the closest enemy).

Weights are asymmetric (w_ij != w_ji) and self-feedback is kept (w_ii != 0),
exactly as the assignment requires; an optional connectivity mask restricts
each neuron to its allowed inputs (the 5x5 window in Part I).
"""
from __future__ import annotations

import time

import numpy as np

ALPHA = 0.005             # learning rate from the reference code
BIG = 100.0               # saturating threshold for trivial neurons


def hebbian_init(X, mask=None):
    """Row-normalised Hebbian outer-product init.  X: (P, N) bipolar."""
    W = X.T @ X                                   # (N, N)  sum_p x_i x_j
    if mask is not None:
        W = W * mask
    norms = np.linalg.norm(W, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (W / norms).astype(np.float64)


def train_neuron(xi_col, X, w, support, alpha, max_iter):
    """Train one neuron's weights/threshold (Eq. 9-12).

    xi_col : (P,) target output x^p_i for this neuron over the P patterns.
    X      : (P, N) all patterns.  w : (N,) this neuron's weight row.
    support: index array of allowed input neurons j (the masked connections).
    Returns (w, theta).
    """
    Cp = np.flatnonzero(xi_col == 1)
    Cn = np.flatnonzero(xi_col == -1)
    if Cp.size == 0:
        return w, BIG          # never fires +  ->  always -1
    if Cn.size == 0:
        return w, -BIG         # always fires +

    Xs = X[:, support]                            # (P, |support|)
    ws = w[support].copy()
    theta = 0.0
    net = Xs @ ws - theta
    dp, pid = net[Cp].min(), Cp[net[Cp].argmin()]
    dn, nid = net[Cn].max(), Cn[net[Cn].argmax()]

    def score(net):
        # (#correct, margin) -- prefer fewer sign errors, then larger basin
        err = int(np.sum(net[Cp] < 0) + np.sum(net[Cn] >= 0))
        return (-err, (net[Cp].min() - net[Cn].max()) / 2.0)

    best = (ws.copy(), 0.0)
    best_key = score(net)
    prev_r = -BIG
    done = False
    for _ in range(max_iter):
        if (dp - dn) / 2 <= prev_r and done:
            break
        done = True
        # (11) re-centre threshold to the midpoint of the closest pair
        theta = theta + (dp + dn) / 2.0
        # (12) rotate the hyperplane toward the two critical patterns
        ws = ws + alpha * (Xs[pid] * xi_col[pid] + Xs[nid] * xi_col[nid])
        n = np.linalg.norm(ws)
        if n > 0:
            ws = ws / n
        prev_r = (dp - dn) / 2.0

        net = Xs @ ws - theta
        key = score(net)
        if key > best_key:
            best_key, best = key, (ws.copy(), theta)
        if np.any(net[Cp] < 0) or np.any(net[Cn] >= 0):
            done = False
        dp, pid = net[Cp].min(), Cp[net[Cp].argmin()]
        dn, nid = net[Cn].max(), Cn[net[Cn].argmax()]

    ws_final, theta_final = best
    w_out = np.zeros_like(w)
    w_out[support] = ws_final
    return w_out, theta_final


def etam_train(X, mask=None, alpha=ALPHA, max_iter=300, verbose=False,
               X_input=None):
    """Train an ETAM' network on bipolar patterns X (P, N).

    mask : (N, N) bool connectivity (mask[i,j]=True if neuron i reads j).
           None => fully connected.  Diagonal True keeps self-feedback.
    X_input : optional (P, N) matrix giving the INPUTS each neuron reads,
           while X gives the TARGET output of every neuron. Used in Part II
           to train under the test-time observation model (the standard-digit
           block is unobserved -> zeroed in the input) so the cross weights,
           not the leak-prone template-to-template weights, carry the recall.
           Defaults to X (the usual autoassociative case).
    Returns W (N, N), theta (N,).
    """
    P, N = X.shape
    Xin = X if X_input is None else X_input
    W = hebbian_init(X, mask)
    theta = np.zeros(N)
    t0 = time.perf_counter()
    for i in range(N):
        support = (np.flatnonzero(mask[i]) if mask is not None
                   else np.arange(N))
        if support.size == 0:
            theta[i] = BIG
            continue
        wi, th = train_neuron(X[:, i], Xin, W[i], support, alpha, max_iter)
        W[i] = wi
        theta[i] = th
        if verbose and (i + 1) % 200 == 0:
            print(f"   neuron {i+1}/{N}  {time.perf_counter()-t0:.1f}s",
                  flush=True)
    return W, theta


def recall(W, theta, state, steps=30, clamp=None, order="async", rng=None):
    """Iterate the network to a fixed point.

    state : (N,) bipolar initial state. clamp : index array held fixed.
    Returns the converged bipolar state.
    """
    s = state.astype(np.float64).copy()
    N = len(s)
    free = (np.setdiff1d(np.arange(N), clamp) if clamp is not None
            else np.arange(N))
    rng = rng or np.random.default_rng(0)
    for _ in range(steps):
        prev = s.copy()
        if order == "async":
            for i in rng.permutation(free):
                u = W[i] @ s - theta[i]
                s[i] = 1.0 if u >= 0 else -1.0
        else:                                     # synchronous
            u = W[free] @ s - theta[free]
            s[free] = np.where(u >= 0, 1.0, -1.0)
        if np.array_equal(s, prev):
            break
    return s.astype(np.int8)


def _toy_validation():
    """Validate correctness: store P random patterns, check perfect recall
    (every pattern is a fixed point) and 1-bit-flip basin recovery."""
    rng = np.random.default_rng(1)
    N, P = 10, 5
    X = rng.choice([-1, 1], size=(P, N)).astype(np.int8)
    W, theta = etam_train(X)

    # perfect recall: each stored pattern is a fixed point
    fixed = sum(np.array_equal(recall(W, theta, X[k], steps=1), X[k])
                for k in range(P))
    # basin: flip each single bit, recall, count returns to original
    rec, tot = 0, 0
    for k in range(P):
        for b in range(N):
            v = X[k].copy()
            v[b] = -v[b]
            tot += 1
            if np.array_equal(recall(W, theta, v, steps=30), X[k]):
                rec += 1
    print(f"[toy ] N={N} P={P}: perfect recall {fixed}/{P}, "
          f"1-bit basin recovery {rec}/{tot} = {100*rec/tot:.1f}%")
    return fixed, rec, tot


if __name__ == "__main__":
    _toy_validation()
