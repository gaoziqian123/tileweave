# Winning six launches, same stream. Full ABI, including constants and scratch.
STAGES = {
    'cumsum': ('cumsum', 'AIV', 'g gs'),
    'kkt': ('kkt', 'AIC+AIV', 'k beta gs lower kkt_tmp a'),
    'solve': ('solve', 'AIC', 'a i16 neg16 pow inverse'),
    'wy': ('wy', 'AIC+AIV', 'k v beta gs inverse wy_tmp1 wy_tmp2 w u'),
    'h': ('h', 'AIC+AIV', 'k w u gs h_tmp1 h_tmp2 state h_tmp4 history nv fs'),
    'output': ('o', 'AIC+AIV', 'q k nv history gs incl o_tmp1 o_tmp2 o_tmp3 o'),
}
