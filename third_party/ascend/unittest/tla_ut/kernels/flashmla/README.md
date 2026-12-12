# FlashMLA sparse prefill on Ascend 950

The BF16 kernel uses one Cube and two Vector sub-blocks. Q has shape
[SQ, H, 512] with H = 64 or 128. KV is contiguous [SKV, 1, 512].
INT32 indices have shape [SQ, 1, TopK] with TopK a positive multiple of
64. The optional FP32 sink has one element per head. It contributes to
the output denominator only. Maximum logits and log-sum-exp exclude it.

Build Triton with native TLA SSBUF, DCCI and dual-result VLD2 support.
Run from the repository root. The IR tests need no device. The numerical
tests compare all three outputs against a PyTorch reference on Ascend 950.

    tests=third_party/ascend/unittest/tla_ut/kernels/flashmla
    TLA_TEST_STAGE=ir pytest -q "$tests/test_flashmla.py" -k test_ir
    TLA_TEST_STAGE=run pytest -q "$tests/test_flashmla.py" -k test_run

For a paired benchmark, build the Ascend C reference from
deepseek-ai/FlashMLA at 98cea922 and make its test dependencies available.
The script checks the upstream tolerances before reporting paired timings.

    python "$tests/run_ascendc_ab.py" --upstream /path/to/FlashMLA \
        --sq 4096 --kv 4096 --heads 64 --topk 640 --samples 15 \
        --full-check --mask-check --output results/flashmla.json
