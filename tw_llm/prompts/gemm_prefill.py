"""Descriptions of the blocks of examples/gemm_prefill.py for the LLM path: the prompt of a block when an LLM fills its code.  tw_llm/common.py
parse puts them, cleaned with inspect.cleandoc, into Block.prompt.  Literals only, read with ast, not run."""
PROMPTS = {
    "layout_x": """Rearrange this range of tokens of X (K float16 per row) into the left matrix of the matrix engine, tiles in row-major order.  Pad
        with zeros when the row count is not a multiple of the tile.  Every thread fetches 2 rows at a time from DDR into its own scratch and
        rearranges them.""",
    "fetch_w": """Copy the rows of W for this range of output columns (K float16 per row) from DDR to on-chip memory, format unchanged.""",
    "layout_w": """Rearrange these rows of W into the right matrix of the matrix engine (tiles of W^T), split over the threads by tiles.""",
    "multiply": """Compute this block of X W^T over the whole inner length K.  The result is float16 tiles, one row per token, one column per output
        column.""",
    "store_y": """Convert this block of the result from float16 tiles to plain float32 rows and write them straight to the output tensor in DDR from the
        threads.  2 rows at a time; an odd last row by thread 0.""",
}
