# NCU Metrics Reference for CS 149

Quick reference for interpreting NVIDIA Nsight Compute metrics.

## High-Level Metrics (Speed of Light)

### SM Throughput (`sm__throughput.avg.pct_of_peak_sustained_elapsed`)
- **What**: Percentage of peak SM (Streaming Multiprocessor) throughput achieved
- **Range**: 0-100%
- **Good**: < 60% (not compute-bound)
- **Bad**: > 80% (compute-bound, SM is the bottleneck)
- **Action**: If high, reduce arithmetic intensity or improve algorithm

### Memory Throughput (`dram__throughput.avg.pct_of_peak_sustained_elapsed`)
- **What**: Percentage of peak DRAM bandwidth utilized
- **Range**: 0-100%
- **Good**: < 60% (not memory-bound)
- **Bad**: > 80% (memory-bound, DRAM bandwidth is bottleneck)
- **Action**: If high, reduce global memory accesses, use shared memory, improve coalescing

### L1/TEX Cache Throughput (`l1tex__throughput.avg.pct_of_peak_sustained_elapsed`)
- **What**: L1 cache and texture cache throughput
- **Range**: 0-100%
- **Good**: Moderate usage (40-70%)
- **Bad**: Very high (>90%) indicates cache bottleneck
- **Action**: Check cache hit rates, improve data locality

### L2 Cache Throughput (`lts__throughput.avg.pct_of_peak_sustained_elapsed`)
- **What**: L2 cache throughput
- **Range**: 0-100%
- **Good**: Moderate usage
- **Bad**: Very high indicates L2 bottleneck
- **Action**: Reduce L2 traffic, improve temporal locality

## Memory Metrics

### Global Load/Store Throughput
- **Metrics**: 
  - `l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum.per_second`
  - `l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum.per_second`
- **What**: Bytes/second for global memory loads and stores
- **Good**: High throughput with good coalescing
- **Action**: Compare to DRAM throughput to identify inefficiencies

### Memory Coalescing
- **Metric**: Ratio of requested bytes to actual bytes transferred
- **Good**: Close to 1.0 (efficient coalescing)
- **Bad**: > 2.0 (poor coalescing, wasted bandwidth)
- **Action**: Ensure adjacent threads access adjacent memory

### L2 Read/Write Sectors
- **Metrics**: 
  - `lts__t_sectors_op_read.sum`
  - `lts__t_sectors_op_write.sum`
- **What**: Number of 32-byte sectors read/written from L2
- **Use**: Calculate bytes transferred, identify read/write patterns
- **Action**: Minimize unnecessary transfers

### Shared Memory Wavefronts
- **Metric**: `l1tex__data_pipe_lsu_wavefronts_mem_shared.sum`
- **What**: Shared memory access patterns
- **Good**: Low number (no bank conflicts)
- **Bad**: High number (bank conflicts)
- **Action**: Reorganize shared memory accesses to avoid conflicts

## Occupancy Metrics

### Achieved Occupancy (`achieved_occupancy`)
- **What**: Average active warps per SM divided by maximum possible
- **Range**: 0-1.0
- **Good**: > 0.6 for memory-bound kernels
- **Target**: 0.5-0.8 is often optimal
- **Action**: If low, reduce register/shared memory usage or adjust block size

### Theoretical Occupancy (`theoretical_occupancy`)
- **What**: Maximum achievable occupancy given resource constraints
- **Range**: 0-1.0
- **Good**: Close to achieved occupancy
- **Gap**: Large gap indicates launch configuration issues
- **Action**: Use CUDA Occupancy Calculator to optimize

### Active Warps (`sm__warps_active.avg.pct_of_peak_sustained_active`)
- **What**: Percentage of maximum possible active warps
- **Range**: 0-100%
- **Good**: > 60%
- **Bad**: < 30% (insufficient work for GPU)
- **Action**: Increase parallelism or adjust launch configuration

## Control Flow Metrics

### Instructions Per Warp (`smsp__thread_inst_executed_per_inst_executed.ratio`)
- **What**: Average threads executing per warp instruction
- **Range**: 0-32
- **Ideal**: 32 (no divergence)
- **Good**: > 28
- **Bad**: < 24 (significant divergence)
- **Action**: Minimize branches, ensure uniform control flow across threads

### Warp Execution Efficiency
- **Calculation**: (Instructions per warp / 32) * 100%
- **Ideal**: 100%
- **Good**: > 90%
- **Bad**: < 75%
- **Meaning**: Percentage of threads in a warp that execute together

## Stall Reasons

### Memory Dependency Stalls
- **Metric**: `smsp__average_warps_issue_stalled_mem_dependency_per_issue_active.ratio`
- **What**: Percentage of time warps stalled waiting for memory
- **Good**: < 20%
- **Bad**: > 40%
- **Action**: Increase occupancy to hide latency, prefetch data, use ILP

### Long Scoreboard Stalls
- **Metric**: `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`
- **What**: Stalls waiting for long-latency operations (memory, expensive math)
- **Good**: < 25%
- **Bad**: > 45%
- **Action**: Increase ILP, unroll loops, interleave memory with compute

### Short Scoreboard Stalls
- **Metric**: `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`
- **What**: Stalls waiting for short-latency operations (register dependencies)
- **Good**: < 15%
- **Bad**: > 30%
- **Action**: Reduce register dependencies, reorder instructions

### No Instruction Stalls
- **Metric**: `smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio`
- **What**: No instruction available to issue (low ILP)
- **Good**: < 10%
- **Bad**: > 25%
- **Action**: Increase instruction-level parallelism, unroll loops

### Wait Stalls
- **Metric**: `smsp__average_warps_issue_stalled_wait_per_issue_active.ratio`
- **What**: Stalls at explicit synchronization points (__syncthreads)
- **Good**: Low unless synchronization is necessary
- **Bad**: High (> 20%)
- **Action**: Minimize synchronization, ensure work balance across threads

## Issue Slots

### Issue Active (`sm__issue_active.avg.pct_of_peak_sustained_elapsed`)
- **What**: Percentage of cycles where SM issued an instruction
- **Range**: 0-100%
- **Good**: > 60%
- **Bad**: < 40% (poor utilization)
- **Indicates**: How efficiently SM is issuing instructions

### Issue Slot Utilization
- **Derived**: Compare issue_active to cycles_active
- **Shows**: If SM has work but can't issue (stalls)

## Advanced Metrics

### Cache Hit Rates
- **L1 Cache Hit Rate**: Percentage of L1 cache requests that hit
- **L2 Cache Hit Rate**: Percentage of L2 cache requests that hit
- **Good**: > 80% for both
- **Bad**: < 50% (poor locality)
- **Action**: Improve temporal/spatial locality, use blocking techniques

### Memory Transactions
- **Efficiency**: Requested bytes / Actual bytes transferred
- **Ideal**: 1.0 (100% efficient)
- **Action**: Improve coalescing, alignment

### Register Usage
- **Metric**: Registers per thread
- **Impact**: Affects occupancy (more registers = fewer active warps)
- **Action**: Reduce if occupancy is low, use `-maxrregcount` compile flag

### Shared Memory Usage
- **Metric**: Shared memory per block
- **Impact**: Affects occupancy (more shared memory = fewer blocks per SM)
- **Limits**: 48KB per SM on most architectures
- **Action**: Reduce if occupancy is low

## Optimization Priority Matrix

| Primary Bottleneck | Secondary Issue | Priority Actions |
|-------------------|-----------------|------------------|
| Memory > 80% | Low Coalescing | 1. Fix memory access patterns<br>2. Use shared memory<br>3. Vectorize loads |
| Memory > 80% | Good Coalescing | 1. Use shared memory<br>2. Cache in registers<br>3. Reduce data movement |
| Compute > 80% | - | 1. Algorithmic optimization<br>2. Use fast math<br>3. Reduce operations |
| Low Occupancy | High Register Use | 1. Reduce registers<br>2. Compile with -maxrregcount<br>3. Split kernel |
| Low Occupancy | High Shared Mem | 1. Reduce shared memory<br>2. Adjust block size<br>3. Use multiple passes |
| High Divergence | - | 1. Minimize branches<br>2. Reorganize data<br>3. Use predication |
| Memory Stalls > 40% | Low Occupancy | 1. Increase occupancy<br>2. Prefetch data<br>3. Use ILP |

## Typical Patterns

### Well-Optimized Kernel
- SM: 40-60% (balanced)
- Memory: 40-60% (balanced)
- Occupancy: 0.6-0.8
- Instructions per warp: > 30
- No single stall reason > 30%

### Memory-Bound Kernel
- Memory: > 70%
- SM: < 50%
- Focus: Memory optimizations

### Compute-Bound Kernel
- SM: > 70%
- Memory: < 50%
- Focus: Algorithmic improvements

### Resource-Limited Kernel
- Achieved << Theoretical occupancy
- Focus: Reduce register/shared memory usage

### Divergent Kernel
- Instructions per warp: < 28
- Focus: Control flow optimization

## Quick Diagnostic Questions

1. **What's the primary bottleneck?** → Check Speed of Light (SM vs Memory)
2. **Is occupancy limiting performance?** → Compare achieved vs theoretical
3. **Is there divergence?** → Check instructions per warp
4. **Why are warps stalling?** → Check stall reasons
5. **Is memory access efficient?** → Check coalescing, cache hit rates

## Commands for Specific Analyses

```bash
# Get Speed of Light summary
ncu --section SpeedOfLight ./kernel

# Deep dive into memory
ncu --section MemoryWorkloadAnalysis ./kernel

# Analyze occupancy
ncu --section Occupancy ./kernel

# Find stall reasons
ncu --section SchedulerStats ./kernel

# Check divergence
ncu --section WarpStateStats ./kernel

# Everything
ncu --set full ./kernel
```

## NCU Report Interpretation Tips

1. **Start with Speed of Light**: Identifies primary bottleneck in seconds
2. **Check Roofline**: Shows if kernel is compute or memory bound
3. **Examine Occupancy**: Confirms if you have enough parallelism
4. **Review Stall Reasons**: Identifies what's blocking execution
5. **Iterate**: Fix one issue, re-profile, repeat

## Common Mistakes

1. **Focusing on wrong metrics**: Always start with primary bottleneck
2. **Over-optimizing occupancy**: 100% occupancy isn't always best
3. **Ignoring algorithmic issues**: Sometimes you need a different algorithm
4. **Not testing changes**: Always measure impact of optimizations
5. **Profiling debug builds**: Always profile release builds with -O3

