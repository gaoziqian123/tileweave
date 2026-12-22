"""GDN prefill serial program, DERIVED-BLOCK form (2026-12-21 derive-allops3).  Opt-in: the default program gdn_serial.py and its blocks/gdn are
unchanged; this file is used only when it is passed to generate.py instead of gdn_serial.py.

Same blocks, buffers, reads / writes, prices and schedule data as gdn_serial.py (imported from BASE / gdn_serial.py); differences:
  BLOCK_DIR = blocks/gdn_d3: the vector blocks whose in-block code is derived from equations (tileweave/tw_derive -> tw_gen, problems.py gdn_o5,
             gdn_s6, gdn_d4, gdn_sp, gdn_pk, gdn_pq, tr_rt16, gdn_dc) call the rendered picks; see blocks/gdn_d3/sources.json for origin and pick per site.
             All vector blocks are inlined into ONE worker (WORKER_PROLOGUE H.stack_budget(16384)); the sites and variants written here are the
             largest set that fits that budget (rule R33 of dev-derive-allops3: compiler storage-plan cost per site, budget_pick.py); a site that
             does not fit (p1b packing, gdn_pq) keeps its block of blocks/gdn;
  hx       one more per-worker temporary (float16 rows, 64 x 128 per worker): the float16 rows that a derived map block writes and the derived
             transpose block reads (p4, p6, p_state_pack); written and read by the same worker inside one block, like kh.
The serial meaning, the reads / writes of every block and therefore every schedule check are those of gdn_serial.py."""
import importlib.util
from pathlib import Path

BASE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("gdn_serial_base_d3", BASE / "gdn_serial.py")
_m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m)
for _k in dir(_m):
    if _k.isupper():
        globals()[_k] = getattr(_m, _k)

BLOCK_DIR = "blocks/gdn_d3"
BUFFERS = dict(_m.BUFFERS, hx=dict(shape="(GROUP, 64, 128)", dtype="float16", layout="ROW", temp=True))
