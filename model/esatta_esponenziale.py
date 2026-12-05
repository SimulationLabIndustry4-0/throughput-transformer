"""Throughput ESATTO di linee seriali esponenziali con buffer finiti BAS (catena di Markov completa, risolta sparsa).
Serve a validare model/baseline_bas.py. Uso: python model/esatta_esponenziale.py
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
def step(state, j, N, buf):
    q, busy, blk = map(list, state)
    out = 0
    if j == N-1: out = 1; busy[j] = False
    else:
        if not busy[j+1]: busy[j+1] = True; busy[j] = False
        elif q[j+1] < buf[j]: q[j+1] += 1; busy[j] = False
        else: blk[j] = True; return (tuple(q), tuple(busy), tuple(blk)), 0
    k = j
    while True:
        if k == 0: busy[0] = True; break
        if q[k] > 0:
            q[k] -= 1; busy[k] = True
            if blk[k-1]: blk[k-1] = False; q[k] += 1; busy[k-1] = False; k -= 1; continue
            break
        elif blk[k-1]: blk[k-1] = False; busy[k] = True; busy[k-1] = False; k -= 1; continue
        break
    return (tuple(q), tuple(busy), tuple(blk)), out
def exact_th(mu, buf):
    N = len(mu); s0 = (tuple([0]*N), tuple([True]+[False]*(N-1)), tuple([False]*N))
    idx = {s0: 0}; todo = [s0]; rows=[]; cols=[]; vals=[]; outr = {}
    while todo:
        s = todo.pop(); i = idx[s]
        for j in range(N):
            if s[1][j] and not s[2][j]:
                t, o = step(s, j, N, buf)
                if t not in idx: idx[t] = len(idx); todo.append(t)
                rows.append(i); cols.append(idx[t]); vals.append(mu[j])
                if o: outr[i] = outr.get(i, 0) + mu[j]
    n = len(idx); Q = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    Q = Q - sp.diags(np.asarray(Q.sum(1)).ravel())
    M = Q.T.tolil(); M[0, :] = np.ones(n); r = np.zeros(n); r[0] = 1
    pi = spla.spsolve(M.tocsc(), r)
    return sum(pi[i]*v for i, v in outr.items()), n
if __name__ == "__main__":
    import sys; sys.path.insert(0, 'model'); import baseline_bas as B
    for N, b in [(3,0),(3,1),(3,5),(4,2),(5,3),(6,1)]:
        th, n = exact_th([1.0]*N, [b]*(N-1)); d, it = B.tandem_th([1.0]*N, [1]*N, [b]*(N-1))
        print(N, b, "esatto", round(th,4), "dec", round(d,4), f"err {100*(d/th-1):+.2f}%", n)
