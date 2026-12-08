# NPU高性能编程指南

本文档介绍NPU高性能编程，涵盖合并Grid分核、指令并行优化、数据类型优化三类优化原则，并给出指令并行和数据类型优化的Triton代码示例，适用于将Triton算子从GPU迁移至NPU并进行性能调优的开发者。

## 合并Grid分核

部分场景需要将Triton算子从GPU迁移到NPU。由于体系结构差异，基于GPU开发的Triton算子通常具有较大的逻辑grid，无法在NPU上一次全部调度。昇腾后端会自动把符合条件且逻辑核相互独立的任务映射到可用物理核，并根据IR安全分析跳过不适用的Kernel。性能调优时应先检查grid大小和编译告警；如果自动mapping被跳过，需要通过显式分块（Tiling，将数据划分为适合每次计算的小块）或内层循环减小逻辑grid。

## 指令并行优化

### 一、指令并行优化核心原则

Triton算子在NPU上执行时，为了提升性能，NPU底层提供多缓冲（multi buffer，通过不同缓冲区重叠数据搬运与计算）、指令并行等并行机制，将“数据搬入/数据计算/数据搬出”并行起来；但是某些场景下存在multi buffer无法使能问题，影响并行度，导致算子执行性能降低；在性能优化过程中，存在此类问题时，可以参考以下几点做排查，并按照代码示例优化：\
1、数据搬运和计算存在数据依赖，产生同步，必须依赖Vector运算后，才能触发MTE搬运，导致并行度低；\
2、算子内，无多个数据加载或者单次执行完成无Tiling切分，该场景下无法使能multi buffer；\
3、multi buffer需要额外增加UB空间的使用量，计算过程中UB空间不足，无法使能multi buffer。

### 二、指令并行代码示例

- 示例1：在Triton算子内，使用for循环，增加Tiling，提升并行度

    当Triton算子内逻辑是单次顺序执行，开始->数据搬入->计算->数据搬出->结束，指令无法并行，执行效率低；可以通过在算子内使用for循环增加Tiling，将单次处理量减少，多次处理，能够让“数据搬入/计算/数据搬出”并行起来，减少串行的等待时间，提升整体性能；同时使用for循环增加Tiling，也能降低单次处理消耗的UB空间。
    需要注意：增加数据Tiling同时也需要考虑改变数据切块后的数学运算是否等价。

    ```python
    @triton.jit
    def alloc_extend_kernel(
            pre_lens_ptr,     # [Tensor] Pointer to the completed token count for each request.
            seq_lens_ptr,    # [Tensor] Pointer to the current total token count for each request.
            free_page_ptr,    # [Tensor] Pointer to the free page index table.
            out_indices,         # [Tensor] Output indices mapping tokens to pages.
            bs_upper: tl.constexpr,  # [Scalar] Upper bound on the batch size, used in the mask.
            page_size: tl.constexpr,         # [Scalar] Number of tokens per page.
            max_num_extend_tokens: tl.constexpr,  # [Scalar] Maximum number of extension tokens.
            BLOCK_SIZE: tl.constexpr = 1024, # Add Param BLOCK_SIZE
    ):
        pid = tl.program_id(0)

        load_offset = tl.arange(0, bs_upper)
        seq_lens = tl.load(seq_lens_ptr + load_offset, mask=load_offset <= pid)
        pre_lens = tl.load(pre_lens_ptr + load_offset, mask=load_offset <= pid)
        extend_lens = seq_lens - pre_lens

        seq_len = tl.load(seq_lens_ptr + pid)
        pre_len = tl.load(pre_lens_ptr + pid)
        extend_len = seq_len - pre_len

        sum_extend_lens = tl.sum(extend_lens)
        output_start_loc = sum_extend_lens - extend_len

        num_pages_after = (seq_lens + page_size - 1) // page_size
        num_pages_before = (pre_lens + page_size - 1) // page_size
        num_new_pages = num_pages_after - num_pages_before

        num_page_start_loc_self = (seq_len + page_size - 1) // page_size - (
                pre_len + page_size - 1
        ) // page_size
        sum_num_new_pages = tl.sum(num_new_pages)
        new_page_start_loc = sum_num_new_pages - num_page_start_loc_self

        # Part 2: fill the new full pages
        num_part2 = (
                seq_len // page_size * page_size
                - (pre_len + page_size - 1) // page_size * page_size
        )

        # load data at once
        # offset_many_page = tl.arange(0, max_num_extend_tokens)
        # page_start = tl.load(
        #     free_page_ptr + new_page_start_loc + offset_many_page // page_size,
        #     mask=offset_many_page < num_part2,
        # )
        # tl.store(
        #     out_indices + output_start_loc + offset_many_page,
        #     page_start * page_size + offset_many_page % page_size,
        #     mask=offset_many_page < num_part2,
        # )

        # load data using loop
        num_loop = tl.cdiv(max_num_extend_tokens, BLOCK_SIZE)
        blk_offset = tl.arange(0, BLOCK_SIZE)
        for i in range(num_loop):
            offset_many_page = blk_offset + i * BLOCK_SIZE
            page_start = tl.load(
                free_page_ptr + new_page_start_loc + offset_many_page // page_size,
                mask=offset_many_page < num_part2,
            )
            tl.store(
                out_indices + output_start_loc + offset_many_page,
                page_start * page_size + offset_many_page % page_size,
                mask=offset_many_page < num_part2,
            )
    ```

## 数据类型优化

### 一、数据类型优化核心原则

Atlas A2系列产品、Atlas A3系列产品向量运算单元的部分运算操作不支持某些数据类型，这种场景下，对应的向量运算会退化为标量运算，影响性能。在确保不影响整体算子精度的情况下，建议使用支持的数据类型，提升性能。
主要涉及以下操作：

|  **OP名称**  |  **不支持的数据类型**  |
|---|---|
| Vector Add | int64 |
| Vector Cmp | int64/int32 |

### 二、数据类型代码示例

- Vector Add Triton算子示例代码

    如下Triton算子，当x、y两个input tensor使用int64数据类型时，x1+y1运算会展开为标量运算，从而降低性能。在不影响精度的情况下，建议使用int32数据类型。

    ```python
    @triton.jit
    def npu_vector_add_kernel(
        x,                          # [Tensor] input tensor (1 x col)
        y,                          # [Tensor] input tensor (1 x col)
        z,                          # [Tensor] output tensor (1 x col)
        vector_len: tl.constexpr,   # len of the vector
        BLOCK_SIZE: tl.constexpr
    ):
        pid = tl.program_id(axis=0)
        offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        len_mask = offset < vector_len
        x1 = tl.load(x + offset, mask=len_mask)
        y1 = tl.load(y + offset, mask=len_mask)
        z1 = x1 + y1
        tl.store(z + offset, z1, mask=len_mask)
    ```

- Vector Cmp Triton算子示例代码

    如下Triton算子，做Mask运算时，使用到了Cmp操作，Cmp不支持int64/int32数据类型，会导致cols < N运算展开为标量运算，降低性能。在不影响精度的情况下，建议使用FP32数据类型。
    在Triton算子编程中，Mask运算经常运用在load/store/where等语法中，在性能优化过程中，需要特别注意这类运算导致的性能下降。

    ```python
    @triton.jit
    def npu_vector_cmp_kernel(
        X,                 # [Tensor] input tensor (row x col)
        Out,               # [Tensor] output tensor (row x col)
        Mean,              # [Vector] mean tensor (row, ) of X
        Rstd,              # [Vector] std tensor (row, ) of X
        stride_x_row,      # [Scalar] stride of row of x
        stride_out_row,    # [Scalar] stride of row of out, normally equals to stride_x_row
        M,                 # [Scalar] row number
        N,                 # [Scalar] col number
        eps,               # [Scalar] epsilon to avoid division by zeros
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        group_m = tl.program_id(0)
        group_n = tl.program_id(1)
        row = group_m

        # calculate index & offset
        Mean = Mean + group_n * M
        Rstd = Rstd + group_n * M
        X = X + row * stride_x_row + group_n * N
        Out = Out + row * stride_out_row + group_n * N

        cols = tl.arange(0, BLOCK_N)
        # FP32 represents integers exactly up to 2**24. This example requires all column indices and N to be in that range.
        mask = cols.to(tl.float32) < N
        x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)

        # calculate mean & rstd
        mean = tl.sum(x, axis=0) / N
        tl.store(Mean + row, mean)
        # [Changed begin]
        # xbar = tl.where(cols < N, X - mean, 0.0)
        xbar = tl.where(mask, x - mean, 0.0)
        # [Changed end]

        var = tl.sum(xbar * xbar, axis=0) / N
        rstd = 1 / tl.sqrt(var + eps)
        tl.store(Rstd + row, rstd)

        # calculate Out
        out = (x - mean) * rstd
        tl.store(Out + cols, out, mask=mask)
    ```
