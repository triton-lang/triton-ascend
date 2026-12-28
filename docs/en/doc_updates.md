# Triton Ascend Latest Updates

This page describes the latest additions and changes to the official Triton Ascend documentation, helping you stay up to date with documentation updates.

Release plans, maintenance policies, and version compatibility information are out of scope for this page; see the [Release Notes](./release_note.md).

## December 2026

| No. | Category | Description | Related Document |
| --- | --- | --- | --- |
| 1 | Added | Added the Proton user guide for profiling and linked it from the documentation site navigation. | [Proton User Guide](./debug_guide/proton_guide.md) |
| 2 | Updated | Adapted to the 3.6.0.post3 software stack (CANN 9.3.0, torch_npu 2.10.0.post8/2.13.0.post1) and updated the release schedule, version compatibility matrix, and quick start guide. | [Installation Guide](./installation_guide.md) |
| 3 | Updated | Added the 3.6.0.post4 release: release plan, recommended software stack and compatibility matrices. | [Release Notes](./release_note.md) |

## October 2026

| No. | Category | Description | Related Document |
| --- | --- | --- | --- |
| 1 | Added | Added the msDebug debugging tool user guide and integrated it into the documentation site navigation. | [msDebug User Guide](./debug_guide/triton_msdebug_user_guide.md) |
| 2 | Added | Added a guide to the `kernel.warmup` pre-compilation behavior and integrated it into the documentation site navigation. | [Warmup User Guide](./debug_guide/warmup_guide.md) |
| 3 | Updated | Added new sections such as "What Triton Ascend Adds Beyond Community Autotune" (parallel compilation of multiple candidate configs, profiler-based kernel performance collection) and "Scope and Behavior of Automatic Tiling Generation". | [Autotune Guide](./autotune_guide.md) |
| 4 | Updated | Adapted to the 3.6.0 software stack (CANN 9.2.0, torch_npu 2.10.0) and added a `--no-build-isolation` tip for faster builds. | [Installation Guide](./installation_guide.md) |
| 5 | Updated | Unified the precision assertions in libdevice examples to 1e-4 and removed the `TRITON_ENABLE_LIBDEVICE_SIMT` boilerplate from the examples to improve consistency. | [libdevice API](https://triton-ascend.readthedocs.io/en/latest/python-api/triton.language.extra.cann.libdevice.html) |
| 6 | Updated | Added a `triton.knobs` interface section and updated the mappings between legacy and new compiler options as well as the migration notes. | [Environment Variables and Compiler Options](./environment_variable_and_compiler_options_reference.md) |
