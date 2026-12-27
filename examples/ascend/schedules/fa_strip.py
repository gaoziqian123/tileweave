ROUTES = dict(load='gm_to_ub', unpack='vector', body='vector', sum='vector',
              pack='vector', store='ub_to_gm')
# Values sharing a physical allocation in one strip.
BUFFERS = dict(input_ub=(('x',), {'UB':16384}, 2),
               score=(('score','prob'), {'UB':32768}, 1),
               output_ub=(('y',), {'UB':16384}, 2))
FIXED_SLOTS = True
MAX_LAG = 2
