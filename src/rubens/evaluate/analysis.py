import numpy as np
from scipy.stats import linregress

def analyze_run(train_loss, val_loss, run_id="run_1"):
    """
    Analyzes a single training run for overfitting and returns a report.
    Assumes loss lists are already smoothed.
    """
    report = {'id': run_id, 'flagged': False, 'reason': []}
    steps = np.arange(len(val_loss))

    # --- Metric 1: Validation Degradation Index (VDI) ---
    min_val_loss = np.min(val_loss)
    final_val_loss = val_loss[-1]
    report['vdi'] = final_val_loss / min_val_loss

    # --- Metric 2: Optimal Epoch Ratio (OER) ---
    min_step_idx = np.argmin(val_loss)
    report['oer'] = (min_step_idx + 1) / len(val_loss)

    # --- Metric 3: Late-Stage Validation Slope ---
    # Analyze the last 20% of the run
    late_stage_start_idx = int(len(val_loss) * 0.8)
    late_steps = steps[late_stage_start_idx:]
    late_val_loss = val_loss[late_stage_start_idx:]
    # Ensure there are at least 2 points to fit a line
    if len(late_steps) > 1:
        slope, _, _, _, _ = linregress(late_steps, late_val_loss)
        report['late_slope'] = slope
    else:
        report['late_slope'] = 0


    # --- Flagging Logic ---
    if report['vdi'] > 1.2 and report['oer'] < 0.9:
        report['flagged'] = True
        report['reason'].append(f"High VDI ({report['vdi']:.2f}) and early peak (OER={report['oer']:.2f})")

    if 'late_slope' in report and report['late_slope'] > 0:
        # We can add a threshold for the slope, e.g., > 1e-5, to avoid flagging flat lines
        # This threshold is highly problem-dependent.
        # For this example, any positive slope is a potential sign.
        if not report['flagged']: # Avoid adding duplicate reasons
             report['flagged'] = True
        report['reason'].append(f"Validation loss increasing at the end (slope={report['late_slope']:.2E})")

    if not report['reason']:
        report['reason'].append("Looks good.")

    return report

