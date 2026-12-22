band = H.align_up(H.ceildiv(N, nworkers), 2)
first, last = H.min(tid * band, N), H.min((tid + 1) * band, N)
