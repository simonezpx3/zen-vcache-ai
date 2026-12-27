# llama.cpp Patches

| Directory / File | Target Base | Status | Notes |
| :--- | :--- | :--- | :--- |
| `patches/v1.0.0/ggml-moe-nta.patch` | `llama.cpp >= v1.0.0` / `b13068` / `b13729` | **Active** | Verified via `git apply --check` against `b13068` and `b13729` (`a730967`). Guards loop body (`if (ith < eff_nth)`) instead of early-returning so all `nth` threads reach trailing `ggml_barrier()`. Includes `86da440` fixes (`val > 0`, `ids->ne[1] <= 4`, `nth * 4`, `ir0/ir1` UB guard) using portable `__atomic_*` builtins. |
| `patches/v1.0.0/ggml-mmap-thp.patch` | `llama.cpp >= v1.0.0` / `b13068` / `b13729` | **Active** | Verified clean on `b13068` and `b13729` (`a730967`). Adds `madvise(..., MADV_HUGEPAGE)` when `lazy_ranges.empty()`. Note: on `btrfs` without `CONFIG_READ_ONLY_THP_FOR_FS=y`, file-backed GGUF mmaps report `FilePmdMapped: 0 kB` (harmless hint). |
| `patches/ggml-moe-nta.patch` | Older pre-`v1.0.0` trees (no `mul_mat_id_scale`) | **Legacy** | Historical snapshot only; unified diff hunk counts are valid (`10/10`), and `86da440` safety guards are ported, but will not apply cleanly onto `v1.0.0+` or `b13068`. |
| `patches/ggml-mmap-thp.patch` | Older pre-`v1.0.0` trees | **Legacy** | Historical snapshot superseded by `patches/v1.0.0/ggml-mmap-thp.patch`. |
