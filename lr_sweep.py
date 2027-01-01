import sys, anc
arch, lr, seed, steps = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
anc.train('aa', seed, steps, 128, lr=lr, arch=arch, tag=f'{arch}aa_lr{sys.argv[2]}', log_every=1000)
