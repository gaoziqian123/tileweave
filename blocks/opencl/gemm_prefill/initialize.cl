    // Allocate register space
    COMPUTE_FLOAT sum[OPTM][OPTN];

    // Initialise the accumulation registers
    for (int wm=0; wm<OPTM; wm++) {
        for (int wn=0; wn<OPTN; wn++) {
            sum[wm][wn] = 0.0f;
        }
    }
