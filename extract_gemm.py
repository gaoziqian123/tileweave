"""Compatibility entry point for extracting the GEMM prefill example."""

from extract import SECTIONS, extract


if __name__ == "__main__":
    extract("gemm_prefill", SECTIONS["gemm_prefill"])
