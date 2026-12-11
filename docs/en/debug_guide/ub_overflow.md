# UB Overflow Troubleshooting Guide

## Overview

UB space insufficiency is a common issue in Triton Ascend development. This document provides detailed information about common causes, solutions, and debugging methods for UB Overflow.

## Common Causes and Solutions

### 1. Using Interface Parameters That Increase UB Overhead

Certain interfaces automatically add additional processing logic under specific parameter configurations, resulting in increased UB space usage:

#### `propagate_nan` Parameter for `tl.maximum`, `tl.minimum`, and `tl.clamp` Interfaces

**Problem:**
`propagate_nan` is a `tl.PropagateNan` enum whose default value is `NONE`; the other value is `ALL`. For floating-point `tl.minimum` and `tl.maximum`, `NONE` returns the other input when only one input is NaN, while `ALL` propagates NaN. For `tl.clamp`, this option applies only to input `x`; the result is undefined when the bounds contain NaN.

**Impact:**

- The backend may add detection, selection operations, or temporary buffers to implement the selected NaN semantics; the actual UB usage depends on the target chip and compilation result.

**Solutions:**

- First choose the parameter according to the NaN semantics required by the operator. Only when the two values are equivalent over the input range is it appropriate to compare their compilation results and UB usage.

### 2. Excessive Intermediate Variables

**Problem:**
The kernel defines a large number of temporary tensors or intermediate computation results.

**Solutions:**

- Reduce unnecessary intermediate variables
- Reuse allocated buffers
- Split large computations into multiple smaller kernels

### 3. Large Data Types and Shapes

**Problem:**
Using larger data types such as fp64, bf16, or processing high-dimensional/large shape tensors.

**Solutions:**

- Consider splitting large tensors into blocks for processing
- Modify blocking strategies to reduce the size of each block
- Use smaller data types (e.g., FP16 instead of FP32) while meeting precision requirements

## Debugging Recommendations

1. **Enable Detailed Logging**
   - Use `TRITON_DEBUG=1` to obtain detailed compilation information
   - Locate which specific operator causes UB overflow

2. **Step-by-Step Troubleshooting**
   - Comment out parts of the code to locate the specific operation causing the issue
   - Use binary search approach to quickly identify problematic code sections

3. **Refer to Documentation**
   - Check the "Special Limitations" section in each interface documentation
   - Understand parameter configurations that may increase UB overhead

4. **Optimization Strategies**
   - Prioritize handling operators that consume significant UB space
   - Consider redesigning algorithms to reduce intermediate variables
   - Consider modifying blocking strategies
