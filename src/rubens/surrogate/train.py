import torch
import pandas as pd
import numpy as np
import scipy.optimize
import time
from collections import defaultdict
from tqdm.auto import tqdm
from pathlib import Path

from .loss import calculate_loss

from torch.profiler import profile, record_function, ProfilerActivity

torch.set_float32_matmul_precision('high')

def train_step(model, batch, optimizer, loss_weights, device, use_amp=True):
    """
    Performs a single training step (forward, backward, and optimizer step).
    Now includes AMP context and returns step losses.
    """
    model.train()
    batch = batch.to(device, non_blocking=True)

    optimizer.zero_grad(set_to_none=True) # set_to_none is slightly faster

    # Automatic Mixed Precision (AMP) for faster training
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
        p, z, a = model(batch.X, batch.Xrows, batch.Xcols)
        
        loss_p, loss_z, loss_a = calculate_loss(batch.Z, batch.A, batch.P, z, a, p)
        
        # Calculate total weighted loss
        total_loss = (
            loss_weights.p * loss_p +
            loss_weights.z * loss_z +
            loss_weights.a * loss_a
        )

    # Backward pass
    total_loss.backward()
    optimizer.step()
    
    # Return losses for logging
    step_losses = {
        "total": total_loss.item(),
        "p": loss_p.item(),
        "z": loss_z.item(),
        "a": loss_a.item()
    }
    return step_losses


def profile_training(model, train_loader, optimizer, loss_weights, device, trace_filename="profile_trace.json"):
    """
    Profiles a few steps of the training loop and saves a Perfetto-compatible trace file.
    """
    print("--- Starting Profiling for Perfetto ---")
    
    # Get a few batches to run through
    data_iter = iter(train_loader)
    
    # Define a schedule to skip warmup steps
    profiler_schedule = torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1)

    # Setup the profiler context manager.
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        schedule=profiler_schedule,
        record_shapes=True,
        profile_memory=True,
        with_stack=True # Crucial for line-level profiling!
    ) as prof:
        # The training loop that will be profiled
        for i in range(5): # wait(1) + warmup(1) + active(3) = 5 total steps
            print(f"Profiling step {i+1}/5...")
            batch = next(data_iter)
            # Use the new unified train_step function
            # Note: AMP is disabled during profiling to isolate operator performance
            train_step(batch, model, optimizer, loss_weights, device, use_amp=False)
            
            # Notify the profiler that a step is complete
            prof.step()

    print("\n--- Profiling Finished ---")
    prof.export_chrome_trace(trace_filename)
    print(f"Trace saved to '{trace_filename}'.")
    print(f"To view, open a browser and go to https://ui.perfetto.dev, then click 'Open trace file'.")


def run_validation(model, dataloader, loss_weights, device):
    """
    Runs a single validation pass over the given dataloader.
    Renamed from validate_epoch to reflect step-based training.
    """
    model.eval()
    epoch_losses = defaultdict(float)
    
    with torch.no_grad():
        for batch in dataloader:
            batch = batch.to(device, non_blocking=True)
            p, z, a = model(batch.X, batch.Xrows, batch.Xcols)
            
            loss_p, loss_z, loss_a = calculate_loss(batch.Z, batch.A, batch.P, z, a, p)
            
            total_loss = (
                loss_weights.p * loss_p +
                loss_weights.z * loss_z +
                loss_weights.a * loss_a
            )
            
            epoch_losses["total"] += total_loss.item()
            epoch_losses["p"] += loss_p.item()
            epoch_losses["z"] += loss_z.item()
            epoch_losses["a"] += loss_a.item()
            
    avg_losses = {key: val / len(dataloader) for key, val in epoch_losses.items()}
    return avg_losses


def run_training(
    model,
    train_loader,
    val_loader,
    total_training_steps,
    validate_every_step,
    learning_rate,
    loss_weights,
    device,
    scheduler=None,
    use_amp=True,
    compile=True,
    model_save_path="best_model.pth",
    history=None,
    rescue = True,
):
    """Main training loop orchestrator, now based on steps instead of epochs."""
    print("--- Starting Training ---")
    
    # Setup optimizer and history tracking
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    if history is None:
        history = defaultdict(list)
    best_val_loss = float("inf")
    
    # Optional: Compile model for a speed boost (requires PyTorch 2.0+)
    if compile:
        try:
            compiled_model = torch.compile(model)
            print("Model compiled successfully.")
        except Exception as e:
            print(f"Model compilation failed: {e}. Using un-compiled model.")
            compiled_model = model
    else:
        compiled_model = model
        
    compiled_model.to(device)
    
    # Progress bar for total steps, only update every 30 seconds
    pbar = tqdm(range(total_training_steps), desc="Training Steps", unit="step")
    
    # Create a data iterator that can be reset
    train_iter = iter(train_loader)
    
    # Accumulators for training losses between validations
    train_loss_agg = defaultdict(float)

    # Track steps since last validation
    steps_since_last_val = 0

    epoch = 0

    try:
        for step in pbar:
            # --- Get the next batch, cycling the dataloader if it's exhausted ---
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)
                epoch += 1

            # --- Run one step of training ---
            step_losses = train_step(compiled_model, batch, optimizer, loss_weights, device, use_amp)
            
            # Accumulate losses
            for key, val in step_losses.items():
                train_loss_agg[key] += val
            steps_since_last_val += 1
            
            # --- Periodic Validation and Logging ---
            # We use (step + 1) to validate at step N, not after step N
            if (step == 0) or ((step + 1) % validate_every_step == 0):
                # Calculate average training loss over the last validation interval
                avg_train_losses = {key: val / steps_since_last_val for key, val in train_loss_agg.items()}
                
                # Run validation
                val_losses = run_validation(compiled_model, val_loader, loss_weights, device)
                
                # --- Log results and update history ---
                n_samples_seen = (step + 1) * len(train_loader.dataset)

                print(f"\nStep {step+1}/{total_training_steps} | "
                      f"Samples seen: {n_samples_seen} | "
                      f"Avg Train Loss: {avg_train_losses['total']:.4f} | "
                      f"Val Loss: {val_losses['total']:.4f} | "
                      f"Val Loss z: {val_losses['z']:.4f} | "
                        f"Val Loss a: {val_losses['a']:.4f} | "
                        f"Val Loss p: {val_losses['p']:.4f} | "
                      f"Learning Rate: {optimizer.param_groups[0]['lr']:.6f} | "
                      )
                pbar.set_postfix(train_loss=f"{avg_train_losses['total']:.4f}", val_loss=f"{val_losses['total']:.4f}")

                history['step'].append(step + 1)
                history['train_loss'].append(avg_train_losses['total'])
                history['val_loss'].append(val_losses['total'])
                for key in train_loss_agg:
                    history[f'train_{key}'].append(avg_train_losses[key])
                for key, val in val_losses.items():
                    history[f'val_{key}'].append(val)
                
                # Reset training loss accumulator
                train_loss_agg = defaultdict(float)

                # --- Save the best model ---
                current_val_loss = val_losses['total']
                if current_val_loss < best_val_loss:
                    best_val_loss = current_val_loss
                    torch.save(model.state_dict(), model_save_path)
                    print(f"  -> New best validation loss: {best_val_loss:.4f}. Model saved to {model_save_path}")

                # --- Step the learning rate scheduler if provided ---
                if scheduler is not None:
                    val_loss = val_losses['total']
                    scheduler.step(val_loss)

                steps_since_last_val = 0


    except KeyboardInterrupt:
        if rescue:
            print("\nTraining interrupted by user. Saving current model state...")
            torch.save(model.state_dict(), model_save_path)
        else:
            print("\nTraining interrupted by user. Not saving model state.")
        return model, history

    print("\n--- Training Finished ---")
    print(f"Best validation loss: {best_val_loss:.4f}")
    
    # Load the best model weights for further use
    model.load_state_dict(torch.load(model_save_path))
    
    return model, history