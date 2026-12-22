"""How sensitive is the FP64 criterion (atol 0.002 + rtol 0.02) on compiler_run/prepare.py's own inputs?
For each of the six entries at the headline shape: generate the request inputs exactly as prepare.py does
(seed 1234, uniform(0.03, 0.12) * sign, gates -|x|, betas |x|, mask -|x|), compute prepare.py's oracle (imported,
file unmodified), and report output rms and the median / 10th-percentile relative error an element can carry and
still pass: (atol + rtol|ref|) / |ref|.  usage: python sensitivity.py OUT.json"""
import importlib.util, json, sys, math
import numpy as np
spec = importlib.util.spec_from_file_location('prep', '${PROJECT_ROOT}/hexagon/compiler_run/prepare.py')
prep = importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)
SPECS = {
 'gemm_prefill': {'X': ([960, 4096], 'float16'), 'W': ([4096, 4096], 'float16'), 'Y': ([960, 4096], 'float32')},
 'gemm_decode': {'X': ([4096], 'float16'), 'W': ([4096, 4096], 'float16'), 'Y': ([4096], 'float32')},
 'fa_prefill': {'Q': ([32, 960, 128], 'float16'), 'K': ([8, 960, 128], 'float16'), 'V': ([8, 960, 128], 'float16'), 'mask': ([960, 960], 'float16'), 'output': ([32, 960, 128], 'float32')},
 'fa_decode': {'Q': ([32, 128], 'float16'), 'K': ([8, 960, 128], 'float16'), 'V': ([8, 960, 128], 'float16'), 'mask': ([960], 'float16'), 'output': ([32, 128], 'float32')},
 'gdn_prefill': {'Q': ([960, 16, 128], 'float32'), 'K': ([960, 16, 128], 'float32'), 'V': ([960, 32, 128], 'float32'), 'gates': ([960, 32], 'float32'), 'betas': ([960, 32], 'float32'), 'S0': ([32, 128, 128], 'float32'), 'S1': ([32, 128, 128], 'float32'), 'output': ([960, 32, 128], 'float32')},
 'gdn_decode': {'Q': ([16, 1, 128], 'float16'), 'K': ([16, 1, 128], 'float16'), 'V': ([32, 1, 128], 'float16'), 'gates': ([32, 1], 'float16'), 'betas': ([32, 1], 'float16'), 'S0': ([32, 128, 128], 'float32'), 'S1': ([32, 128, 128], 'float32'), 'output': ([32, 1, 128], 'float16')},
}
rows = {}
for name, specs in SPECS.items():
    if len(sys.argv) > 2 and name not in sys.argv[2:]: continue
    rng = np.random.default_rng(1234); arrays = {}
    for role, (shape, dt) in specs.items():
        x = rng.uniform(0.03, 0.12, shape) * rng.choice([-1, 1], shape)
        if role == 'gates': x = -np.abs(x)
        if role in ('betas',): x = np.abs(x)
        if role == 'mask': x = -np.abs(x)
        if role in ('Y', 'output', 'S1'): x = np.full(shape, np.nan)
        arrays[role] = x.astype(dt)
        if name == 'gdn_prefill' and dt == 'float32' and role not in ('output', 'S1', 'S0'):
            arrays[role] = x.astype('float16').astype('float32')
    ref = prep.oracle(name, arrays)
    for role, r in ref.items():
        r = np.asarray(r, np.float64); a = np.abs(r)
        tol = (0.002 + 0.02 * a) / np.maximum(a, 1e-30)
        rows[f'{name}.{role}'] = dict(ref_rms=float(np.sqrt(np.mean(r * r))), ref_absmax=float(a.max()),
            pass_rel_err_median=float(np.median(tol)), pass_rel_err_p10=float(np.percentile(tol, 10)),
            frac_elements_atol_dominated=float(np.mean(0.002 > 0.02 * a)),
            frac_pass_if_output_all_zero=float(np.mean(a <= 0.002 + 0.02 * a)))
        print(name, role, json.dumps(rows[f'{name}.{role}']), flush=True)
json.dump(rows, open(sys.argv[1], 'w'), indent=1)
