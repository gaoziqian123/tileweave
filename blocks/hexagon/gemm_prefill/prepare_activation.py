@H.worker
def prepare_activation(tid, nworkers, X, staging, A, first_row, rows, k0, valid_k):
    for task in H.serial(tid * 2, rows, nworkers * 2):
        count = H.min(2, rows - task)
        ready = H.alloc_ticket_array(2, engine="dma")
        ready[0] = H.dma_submit(
            dst=staging[tid, 0, :count, :valid_k],
            src=X[first_row + task:first_row + task + count, k0:k0 + valid_k],
        )
        H.wait_dma(ready[0])
        H.convert_layout(
            src=staging[tid, 0, :, :],
            dst=A[task:task + count, :valid_k],
            layout=A32, valid_rows=count, fill=0,
        )
