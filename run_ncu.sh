#!/bin/bash

# NCU Profiling Script for CS 149
# Captures critical GPU metrics for LLM-based optimization

KERNEL_BINARY=${1:-./saxpy}
OUTPUT_DIR=${2:-./ncu_output}

if [ ! -f "$KERNEL_BINARY" ]; then
    echo "Error: Kernel binary '$KERNEL_BINARY' not found"
    echo "Usage: $0 <kernel_binary> [output_dir]"
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

echo "=========================================="
echo "NCU Profiling for CS 149"
echo "Kernel: $KERNEL_BINARY"
echo "Output Directory: $OUTPUT_DIR"
echo "=========================================="

# Key metrics for optimization analysis
# Categories: Compute, Memory, Occupancy, Control Flow

COMPUTE_METRICS=(
    "sm__throughput.avg.pct_of_peak_sustained_elapsed"
    "sm__cycles_active.avg.pct_of_peak_sustained_elapsed"
    "smsp__cycles_active.avg.pct_of_peak_sustained_elapsed"
    "sm__issue_active.avg.pct_of_peak_sustained_elapsed"
)

MEMORY_METRICS=(
    "dram__throughput.avg.pct_of_peak_sustained_elapsed"
    "l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum.per_second"
    "l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum.per_second"
    "lts__t_sectors_op_read.sum"
    "lts__t_sectors_op_write.sum"
    "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum"
    "dram__bytes.sum"
)

OCCUPANCY_METRICS=(
    "sm__warps_active.avg.pct_of_peak_sustained_active"
    "sm__maximum_warps_per_active_cycle_pct"
    "achieved_occupancy"
    "theoretical_occupancy"
)

CONTROL_FLOW_METRICS=(
    "smsp__thread_inst_executed_per_inst_executed.ratio"
    "smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio"
    "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"
    "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio"
)

# Combine all metrics
ALL_METRICS=$(IFS=,; echo "${COMPUTE_METRICS[*]},${MEMORY_METRICS[*]},${OCCUPANCY_METRICS[*]},${CONTROL_FLOW_METRICS[*]}")

echo ""
echo "Step 1: Running full profiling pass (this may take a while)..."
sudo /usr/local/cuda/bin/ncu --set full --export "$OUTPUT_DIR/full_report" "$KERNEL_BINARY" > "$OUTPUT_DIR/full_output.txt" 2>&1

echo ""
echo "Step 2: Extracting key metrics to CSV..."
sudo /usr/local/cuda/bin/ncu --csv --page raw \
    --metrics "$ALL_METRICS" \
    "$KERNEL_BINARY" > "$OUTPUT_DIR/key_metrics.csv" 2>&1

echo ""
echo "Step 3: Running section-based analysis..."

# Speed of Light analysis (high-level bottleneck identification)
sudo /usr/local/cuda/bin/ncu --csv --section SpeedOfLight \
    "$KERNEL_BINARY" > "$OUTPUT_DIR/speed_of_light.csv" 2>&1

# Memory workload analysis
sudo /usr/local/cuda/bin/ncu --csv --section MemoryWorkloadAnalysis \
    "$KERNEL_BINARY" > "$OUTPUT_DIR/memory_analysis.csv" 2>&1

# Compute workload analysis
sudo /usr/local/cuda/bin/ncu --csv --section ComputeWorkloadAnalysis \
    "$KERNEL_BINARY" > "$OUTPUT_DIR/compute_analysis.csv" 2>&1

# Scheduler statistics (warp stall reasons)
sudo /usr/local/cuda/bin/ncu --csv --section SchedulerStats \
    "$KERNEL_BINARY" > "$OUTPUT_DIR/scheduler_stats.csv" 2>&1

# Warp state statistics (execution efficiency)
sudo /usr/local/cuda/bin/ncu --csv --section WarpStateStats \
    "$KERNEL_BINARY" > "$OUTPUT_DIR/warp_stats.csv" 2>&1

# Occupancy analysis
sudo /usr/local/cuda/bin/ncu --csv --section Occupancy \
    "$KERNEL_BINARY" > "$OUTPUT_DIR/occupancy.csv" 2>&1

echo ""
echo "Step 4: Extracting kernel launch configuration..."
sudo /usr/local/cuda/bin/ncu --csv --query-metrics --list-sets > "$OUTPUT_DIR/available_metrics.txt" 2>&1

echo ""
echo "=========================================="
echo "Profiling Complete!"
echo "=========================================="
echo "Output files in: $OUTPUT_DIR"
echo ""
echo "Files generated:"
echo "  - full_report.ncu-rep       : Full binary report (open with ncu-ui)"
echo "  - key_metrics.csv           : Critical metrics for optimization"
echo "  - speed_of_light.csv        : High-level bottleneck identification"
echo "  - memory_analysis.csv       : Memory throughput and bandwidth"
echo "  - compute_analysis.csv      : Compute utilization"
echo "  - scheduler_stats.csv       : Warp stall reasons"
echo "  - warp_stats.csv           : Warp execution efficiency"
echo "  - occupancy.csv            : Occupancy analysis"
echo ""
echo "Next step: Run parse_ncu.py to process for LLM analysis"
echo "  python3 parse_ncu.py $OUTPUT_DIR"
echo ""

