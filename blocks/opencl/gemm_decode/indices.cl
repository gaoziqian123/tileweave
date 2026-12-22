    int2 pos = (int2)(get_global_id(0), get_global_id(1)); // N M

    DEAL_NON_UNIFORM_DIM2(pos.x, pos.y);
    const int idn = pos.x << 2;
    const int idm = pos.y << 2;
    
