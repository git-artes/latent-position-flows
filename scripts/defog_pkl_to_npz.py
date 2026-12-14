"""Convert DeFoG's generated_samples_rank0.pkl (list of [X (n,), E (n, n) edge types]) to our npz (A: uint8 (num, n, n),
symmetric, zero diagonal; edge = type > 0). Run with DeFoG's python (the pickle holds torch tensors):
    external/DeFoG/.venv/bin/python scripts/defog_pkl_to_npz.py <pkl> <out.npz>"""
import pickle, sys
import numpy as np
s = pickle.load(open(sys.argv[1], "rb"))
A = []
for X, E in s:
    a = (E.cpu().numpy() > 0).astype(np.uint8); a = a | a.T; np.fill_diagonal(a, 0); A.append(a)
A = np.stack(A); np.savez_compressed(sys.argv[2], A=A); print(sys.argv[2], A.shape, "mean density", A.mean())
