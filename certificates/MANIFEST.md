# Certified $\{C_4, C_8, C_{16}\}$-Free Cubic Graphs — Manifest

All 5 graphs in this directory are finite, simple, connected, strictly 3-regular (cubic) graphs independently verified to contain **zero cycles of lengths 4, 8, and 16** (using both the Rust verifier `eg_core::verifier` and the standalone NetworkX verifier [`scripts/verify_certificates.py`](../scripts/verify_certificates.py)).

Each certificate is provided in both canonical `graph6` (`.g6`) and full JSON metadata (`.json`) formats.

## Exact Invariants Summary

| Certificate (`.g6`) | Order $n$ | Edges $m$ | Girth $g$ | Edge Conn. $\lambda(G)$ | Bridges | Exact $\lambda_2(L)$ | Triangles $C_3$ | Exoo $H_7$ Gadgets | Forbidden Cycles | Smallest $2^k$ Cycle | Origin / Construction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| [`reference_exoo_g78.g6`](reference_exoo_g78.g6) | 78 | 117 | 3 | 3 | 0 | `0.078717` | 22 | 11 | $C_4 = C_8 = C_{16} = 0$ | $C_{32}$ | Exact reconstruction of Exoo's $G_{78}$ (minimal-$\lambda_2$ orientation among 16 valid orientations; $11 \times 7 + 1 = 78$) |
| [`free_cubic_n82_C4_C8_C16_free.g6`](free_cubic_n82_C4_C8_C16_free.g6) | 82 | 123 | 3 | 3 | 0 | `0.076229` | 23 | 11 | $C_4 = C_8 = C_{16} = 0$ | $C_{32}$ | Blind SA+GLS + `shrink_cubic` descent (Phase 7); spontaneously rediscovered 11 exact copies of $H_7$ ($11 \times 7 + 5 = 82$) |
| [`truncated_pentagonal_n138_C4_C8_C16_free.g6`](truncated_pentagonal_n138_C4_C8_C16_free.g6) | 138 | 207 | 3 | 3 | 0 | `0.122220` | 46 | 0 | $C_4 = C_8 = C_{16} = 0$ | $C_{32}$ | Y–$\Delta$ vertex truncation of a 46-vertex base graph with 8 vertex-disjoint pentagons (Phase 4 sharp empirical feasibility threshold, $3 \times 46 = 138$) |
| [`truncated_cage_n174_C4_C8_C16_free.g6`](truncated_cage_n174_C4_C8_C16_free.g6) | 174 | 261 | 3 | 3 | 0 | `0.118287` | 58 | 0 | $C_4 = C_8 = C_{16} = 0$ | $C_{32}$ | Y–$\Delta$ vertex truncation of a $(3, 9)$-cage ($n_0 = 58 \to n = 174$); zero cycles of lengths $4 \dots 17$ |
| [`bridge_block_nb87_n174_C4_C8_C16_free.g6`](bridge_block_nb87_n174_C4_C8_C16_free.g6) | 174 | 261 | 3 | 1 | 1 | `0.006290` | 46 | 16 | $C_4 = C_8 = C_{16} = C_{128} = 0$ | $C_{32}$ | Free (non-truncated) `BridgeBlock` ($n_b = 87$, doubled across a bridge to $n = 174$); $C_{128} = 0$ guaranteed by construction; 8 emergent $H_7$ gadgets per block |

## Short Cycle Spectra ($C_3 \dots C_{12}$)

| Certificate | Non-zero Short Cycles ($C_3 \dots C_{12}$) |
|---|---|
| `reference_exoo_g78.g6` | `C3=22, C5=11, C6=22, C7=11, C9=1, C10=6, C11=15, C12=20` |
| `free_cubic_n82_C4_C8_C16_free.g6` | `C3=23, C5=11, C6=22, C7=11, C9=2, C10=12, C11=30, C12=40` |
| `truncated_pentagonal_n138_C4_C8_C16_free.g6` | `C3=46, C10=8, C11=40, C12=80` |
| `truncated_cage_n174_C4_C8_C16_free.g6` | `C3=58` *(no cycles of lengths 4..17; next cycle length is 18)* |
| `bridge_block_nb87_n174_C4_C8_C16_free.g6` | `C3=46, C5=22, C6=38, C7=16, C9=6, C10=30, C11=72, C12=100` |

## Independent Verification

Run the standalone NetworkX verifier (zero dependency on `eg_core`):

```bash
python scripts/verify_certificates.py
```
