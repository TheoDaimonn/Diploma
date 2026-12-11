"""Тот же сид с большим L: дает ли поиск улучшение, если не обрывать его на L = 2000.

    python run_longL.py SEED L J_OLD OUT
"""
import json
import sys
import time

import mamrs_teacher as mt

seed, L, J_old, out = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
t0 = time.time()
m = mt.train(mode="incomplete", meas=("r", "p"), d=27, seed=seed, Bmax=1, Smax=1, M=15, R=8e-5, L=L, r_init=5)
mt.save_model(m, out + ".npz")
json.dump({"seed": seed, "L": L, "J_L2000": J_old, "J": m["J_full"], "t": time.time() - t0}, open(out + ".json", "w"))
print(seed, "L2000", round(J_old, 2), "L" + str(L), round(m["J_full"], 2), "t", round(time.time() - t0), flush=True)
