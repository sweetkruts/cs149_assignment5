# Getting Started with NCU Profiling on AWS

Quick start guide to get NCU profiling running on AWS for CS 149.

## Prerequisites

- AWS account with EC2 access
- SSH key pair created in AWS
- Basic familiarity with CUDA and GPU programming

## Step-by-Step Setup

### 1. Launch AWS Instance

1. Go to AWS EC2 Console
2. Click "Launch Instance"
3. Select **Deep Learning AMI GPU PyTorch (Ubuntu 22.04)**
4. Choose instance type: **g6.xlarge** (L40S GPU)
5. Select your key pair
6. Configure security group:
   - Allow SSH (port 22) from your IP
7. Storage: 100 GB (default is usually 75-100 GB)
8. Click "Launch Instance"

**Cost**: ~$1/hour for g6.xlarge

### 2. Connect to Instance

```bash
# Get your instance public IP from AWS console
ssh -i your-key.pem ubuntu@<instance-ip>
```

### 3. Verify GPU and CUDA

```bash
# Check GPU
nvidia-smi

# Expected output: L40S with driver 535+
# CUDA Version: 12.x

# Check CUDA compiler
nvcc --version
```

### 4. Install NCU (if needed)

```bash
# Check if NCU is already installed
ncu --version

# If not installed, install from CUDA toolkit
sudo apt-get update
sudo apt-get install -y nsight-compute

# Or download specific version
# Visit: https://developer.nvidia.com/nsight-compute
```

### 5. Clone/Copy Project Files

```bash
# Create workspace
mkdir -p ~/cs149-ncu
cd ~/cs149-ncu

# Copy files from your local machine
# Option A: Use scp
# From your local machine:
# scp -i your-key.pem -r /path/to/cs195/* ubuntu@<instance-ip>:~/cs149-ncu/

# Option B: Use git (if you've pushed to a repo)
git clone <your-repo-url> .

# Option C: Copy individual files
# Files you need:
# - saxpy.cu
# - compile.sh
# - run_ncu.sh
# - parse_ncu.py
```

### 6. Test the System

```bash
# Make scripts executable
chmod +x compile.sh run_ncu.sh

# Compile sample kernel
./compile.sh saxpy.cu

# Run kernel (verify correctness)
./saxpy

# Expected output: Max error: 0.000000

# Run NCU profiling
./run_ncu.sh ./saxpy ncu_output

# This takes 30-60 seconds

# Parse results
python3 parse_ncu.py ncu_output saxpy.cu

# Check generated files
ls -lh ncu_output/
```

### 7. View Results

```bash
# View parsed metrics
cat ncu_output/parsed_metrics.json | python3 -m json.tool

# View LLM-ready prompt
cat ncu_output/llm_prompt.txt

# View summary
head -50 ncu_output/llm_prompt.txt
```

## Testing Your Own Kernels

### Example: Matrix Multiply

```bash
# Create your kernel file (e.g., matmul.cu)
nano matmul.cu

# Compile
./compile.sh matmul.cu

# Profile
./run_ncu.sh ./matmul ncu_output_matmul

# Parse
python3 parse_ncu.py ncu_output_matmul matmul.cu

# Results in ncu_output_matmul/
```

## Integrating with LLM

### Option 1: Manual (Copy-Paste)

```bash
# Copy the LLM prompt
cat ncu_output/llm_prompt.txt

# Paste into ChatGPT, Claude, or your preferred LLM
# Get optimization tips
```

### Option 2: API (Automated)

```bash
# Install dependencies
pip install openai  # or: pip install anthropic

# Set API key
export OPENAI_API_KEY="your-key-here"
# or: export ANTHROPIC_API_KEY="your-key-here"

# Run automated analysis
python3 example_llm_api.py ncu_output saxpy.cu --api openai

# Tips will be saved to ncu_output/optimization_tips.txt
```

## Understanding the Output

### Speed of Light Metrics
- **SM %**: How busy the compute units are (>70% = compute-bound)
- **Memory %**: How much memory bandwidth is used (>70% = memory-bound)
- Lower values are better (less saturated)

### Primary Bottleneck
The parser identifies the main performance limiter:
- **Memory-bound**: Focus on reducing global memory accesses
- **Compute-bound**: Focus on algorithmic improvements
- **Occupancy-limited**: Adjust launch configuration
- **Divergent**: Fix control flow issues

### Optimization Recommendations
The system provides categorized suggestions:
- Memory optimization (coalescing, shared memory)
- Compute optimization (faster operations, reduce intensity)
- Occupancy optimization (register/shared memory reduction)
- Control flow optimization (reduce divergence)

## Common Issues

### Issue: NCU command not found
```bash
# Add to PATH
export PATH=$PATH:/usr/local/cuda/bin
echo 'export PATH=$PATH:/usr/local/cuda/bin' >> ~/.bashrc
```

### Issue: Permission denied
```bash
# Some NCU features need sudo
sudo ncu --set full ./kernel
```

### Issue: Profiling takes too long
```bash
# Reduce input size in your kernel
# Or profile specific kernels only
ncu --kernel-id 0 ./program  # Profile only first kernel launch
```

### Issue: Out of memory
```bash
# Reduce data size for profiling
# NCU adds overhead, so smaller inputs during profiling are okay
```

## AWS Cost Management

### Stop Instance (when not in use)
```bash
# From AWS Console or CLI
aws ec2 stop-instances --instance-ids i-xxxxx

# No charges while stopped (except EBS storage ~$0.10/GB/month)
```

### Start Instance (when needed again)
```bash
aws ec2 start-instances --instance-ids i-xxxxx

# Note: Public IP will change, check console for new IP
```

### Terminate Instance (when completely done)
```bash
aws ec2 terminate-instances --instance-ids i-xxxxx

# All data will be lost, make sure to backup first
```

### Use Spot Instances (for production)
- 60-70% cheaper than on-demand
- Can be interrupted (good for batch processing)
- Not recommended for initial testing/development

## Next Steps

1. **Test with your kernels**: Try profiling your CS 149 assignments
2. **Experiment with optimizations**: Apply LLM suggestions and re-profile
3. **Compare results**: Track performance improvements
4. **Iterate**: Optimize → Profile → Get tips → Repeat

## File Transfer Tips

### Copy files TO AWS
```bash
# Single file
scp -i key.pem file.cu ubuntu@<ip>:~/cs149-ncu/

# Directory
scp -i key.pem -r local_dir ubuntu@<ip>:~/cs149-ncu/
```

### Copy files FROM AWS
```bash
# Get profiling results
scp -i key.pem -r ubuntu@<ip>:~/cs149-ncu/ncu_output ./local_ncu_output/
```

### Use rsync (better for multiple transfers)
```bash
# Sync directory
rsync -avz -e "ssh -i key.pem" ubuntu@<ip>:~/cs149-ncu/ ./local_backup/
```

## Useful Commands Reference

```bash
# Check GPU utilization
nvidia-smi

# Monitor GPU in real-time
watch -n 1 nvidia-smi

# List available NCU metrics
ncu --query-metrics

# List available NCU sections
ncu --query-sections

# Profile with specific section
ncu --section SpeedOfLight ./kernel

# Export to different formats
ncu --export report.ncu-rep ./kernel     # Binary (for GUI)
ncu --csv ./kernel > output.csv          # CSV
ncu --page raw --csv ./kernel > raw.csv  # Raw metrics

# Profile multiple kernel launches
ncu --kernel-id 0:5 ./program  # Profile first 5 launches
```

## Getting Help

- NCU Documentation: https://docs.nvidia.com/nsight-compute/
- CUDA Programming Guide: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- AWS EC2 G6 Instances: https://aws.amazon.com/ec2/instance-types/g6/
- CS 149 Course Staff: office hours or Piazza

## Summary Workflow

```
1. Launch AWS g6.xlarge instance
2. Connect via SSH
3. Copy/create CUDA kernel
4. Compile: ./compile.sh kernel.cu
5. Profile: ./run_ncu.sh ./kernel ncu_output
6. Parse: python3 parse_ncu.py ncu_output kernel.cu
7. Get tips: Use LLM with ncu_output/llm_prompt.txt
8. Apply optimizations
9. Repeat steps 4-7
10. Stop AWS instance when done
```

You're now ready to profile CUDA kernels and get AI-powered optimization suggestions!

