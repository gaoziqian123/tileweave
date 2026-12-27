# [domain, workspace, publication flag, return flag]
STAGES = {'qk': ('AIC', 'score', 0, 1),
          'softmax': ('AIV', 'p', 2, 3),
          'pv': ('AIC', 'partial', 4, 5),
          'merge': ('AIV', None, None, None)}
