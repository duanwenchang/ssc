"""
Master script: run the entire Day 1 pipeline.
  Step 1: Download GEO data
  Step 2: Preprocess + DEG analysis
  Step 3: AG-MOEFS feature selection
  Step 4: Baseline comparisons
"""
import sys
import os
import time

os.chdir(os.path.dirname(os.path.abspath(__file__)))

def run_step(step_name, module_name):
    print(f"\n{'#'*70}")
    print(f"# {step_name}")
    print(f"{'#'*70}\n")
    start = time.time()
    try:
        mod = __import__(module_name)
        mod.main()
        elapsed = time.time() - start
        print(f"\n>>> {step_name} completed in {elapsed:.1f}s")
    except Exception as e:
        elapsed = time.time() - start
        print(f"\n>>> {step_name} FAILED after {elapsed:.1f}s: {e}")
        import traceback
        traceback.print_exc()
        return False
    return True

if __name__ == "__main__":
    total_start = time.time()

    steps = [
        ("Step 1: Download GEO Data", "step1_download_data"),
        ("Step 2: Preprocess & DEG Analysis", "step2_preprocess"),
        ("Step 3: AG-MOEFS Feature Selection", "step3_ag_moefs"),
        ("Step 4: Baseline Comparisons", "step4_baselines"),
    ]

    # Allow running from a specific step
    start_step = 1
    if len(sys.argv) > 1:
        start_step = int(sys.argv[1])
        print(f"Starting from step {start_step}")

    for i, (name, module) in enumerate(steps, 1):
        if i < start_step:
            print(f"Skipping {name}")
            continue
        success = run_step(name, module)
        if not success:
            print(f"\nPipeline stopped at {name}. Fix the error and re-run with:")
            print(f"  python3 run_all.py {i}")
            sys.exit(1)

    total_elapsed = time.time() - total_start
    print(f"\n{'#'*70}")
    print(f"# ALL STEPS COMPLETE in {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    print(f"{'#'*70}")
