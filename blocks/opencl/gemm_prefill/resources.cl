    // Local thread id
    const int lidm = get_local_id(0); // Local row ID
    const int lidn = get_local_id(1); // Local col ID
    // group id
    const int offsetM = get_group_id(0) * OPWM; // Work-group offset M
    const int offsetN = get_group_id(1) * OPWN; // Work-group offset N

    // Local memory for work-group cache of A and B
    __local FLOAT Alocal[CPWK][OPWM];
    __local FLOAT Blocal[OPWN][CPWK+2];
