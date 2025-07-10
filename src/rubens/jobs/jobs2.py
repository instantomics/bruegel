import os
import subprocess
import time
from collections import deque
from pathlib import Path
from typing import List, Dict, Set

# --- The Job Class (MODIFIED FOR CLEAN CONSOLE) ---

class Job:
    """
    Represents a single unit of work in the DAG.
    A job is defined by a command to be executed, a list of input files it
    depends on, and a list of output files it is expected to produce.
    """
    def __init__(self, name: str, command: str, input_files: List[str], output_files: List[str]):
        if not name or not command or not output_files:
            raise ValueError("Job must have a name, a command, and at least one output file.")
        self.name = name
        self.command = command
        self.input_files = [Path(f) for f in input_files]
        self.output_files = [Path(f) for f in output_files]

    def is_up_to_date(self) -> bool:
        """Checks if the job's outputs are up-to-date."""
        for f_out in self.output_files:
            if not f_out.exists():
                print(f"  - Reason: Output file '{f_out}' is missing.")
                return False
        
        oldest_output_mtime = min(f.stat().st_mtime for f in self.output_files)

        if not self.input_files:
            return True

        try:
            newest_input_mtime = max(f.stat().st_mtime for f in self.input_files)
        except FileNotFoundError as e:
            print(f"  - Reason: Input file '{e.filename}' is missing.")
            return False

        is_fresh = oldest_output_mtime >= newest_input_mtime
        if not is_fresh:
            print(f"  - Reason: An input file is newer than an output file.")
        return is_fresh

    def run(self, log_file: Path) -> None:
        """
        Executes the job's command, streaming stdout/stderr ONLY to a log file.
        The main console remains clean.

        Args:
            log_file (Path): The file path to write logs to.

        Raises:
            RuntimeError: If the command returns a non-zero exit code.
        """
        # These print statements are high-level and will appear on the main console
        print(f"  - Executing command (see log for real-time output).")
        print(f"watch tail {log_file.absolute()}")

        # Ensure parent directories for output files exist
        for f_out in self.output_files:
            f_out.parent.mkdir(parents=True, exist_ok=True)
            
        with open(log_file, 'a', encoding='utf-8') as f_log:
            f_log.write(f"\n--- Starting Job '{self.name}' at {time.ctime()} ---\n")
            f_log.flush()

            process = subprocess.Popen(
                self.command, shell=True, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, bufsize=1
            )

            # Read and log output line by line without printing to console
            if process.stdout:
                for line in iter(process.stdout.readline, ''):
                    # THE ONLY CHANGE IS HERE: We no longer print the line to the console.
                    f_log.write(line)
                    f_log.flush()

            return_code = process.wait()

            if return_code != 0:
                error_message = f"Job '{self.name}' failed with exit code {return_code}"
                f_log.write(f"\n--- {error_message} ---\n")
                # We still raise the error to stop the DAG
                raise RuntimeError(error_message)
            
            f_log.write(f"\n--- Job '{self.name}' finished successfully at {time.ctime()} ---\n")
        
        # A final confirmation on the main console
        print(f"  - Job '{self.name}' completed successfully.")

    def __repr__(self) -> str:
        return f"<Job: {self.name}>"

# --- DAG and nameit classes (Unchanged) ---

def nameit(parameter_values, seeds=True):
    name = []
    for k, v in parameter_values.items():
        if not seeds and ("seed" in k):
            continue
        name.append(f"{k}={v}")
    name = ";".join(name)
    if len(name) == 0:
        name = "default"
    return name

class DAG:
    def __init__(self):
        self.jobs: Dict[str, Job] = {}
        self.dependencies: Dict[str, Set[str]] = {}
        self.dependents: Dict[str, Set[str]] = {}
        self.output_file_map: Dict[Path, str] = {}

    def add_job(self, job: Job) -> None:
        if job.name in self.jobs:
            raise ValueError(f"Job name '{job.name}' is not unique.")
        for f_out in job.output_files:
            if f_out in self.output_file_map:
                raise ValueError(f"Output file '{f_out}' is produced by both '{self.output_file_map[f_out]}' and '{job.name}'.")
        self.jobs[job.name] = job
        self.dependencies[job.name] = set()
        self.dependents[job.name] = set()
        for f_out in job.output_files:
            self.output_file_map[f_out] = job.name
        for f_in in job.input_files:
            if f_in in self.output_file_map:
                producer_job_name = self.output_file_map[f_in]
                self.dependencies[job.name].add(producer_job_name)
                self.dependents[producer_job_name].add(job.name)

    def _get_execution_order(self) -> List[str]:
        in_degree = {name: len(deps) for name, deps in self.dependencies.items()}
        queue = deque([name for name, degree in in_degree.items() if degree == 0])
        sorted_order = []
        while queue:
            job_name = queue.popleft()
            sorted_order.append(job_name)
            for dependent_job in self.dependents[job_name]:
                in_degree[dependent_job] -= 1
                if in_degree[dependent_job] == 0:
                    queue.append(dependent_job)
        if len(sorted_order) != len(self.jobs):
            raise ValueError("Circular dependency detected in the DAG!")
        return sorted_order

    def run(self, dry: bool = False, log_dir: str = ".dag_logs") -> None:
        print("--- Starting DAG Execution ---")
        try:
            execution_order = self._get_execution_order()
            print(f"Execution order determined: {', '.join(execution_order)}")
        except ValueError as e:
            print(f"Error: Could not run DAG. {e}")
            return

        if not dry:
            Path(log_dir).mkdir(exist_ok=True)

        total_jobs = len(execution_order)
        for i, job_name in enumerate(execution_order):
            job = self.jobs[job_name]
            print(f"\n[{i+1}/{total_jobs}] Evaluating Job: '{job.name}'")
            
            if job.is_up_to_date():
                print(f"  - Status: SKIPPING (already up-to-date).")
                continue

            print(f"  - Status: RUNNING.")
            try:
                if dry:
                    print(f"  - (Dry run) Would execute: {job.command}")
                else:
                    job_log_file = Path(log_dir) / f"{job.name}.log"
                    job.run(log_file=job_log_file)
            except RuntimeError as e:
                print(f"\n--- DAG Execution FAILED ---")
                print(f"Error executing job '{job_name}'. See log for details.")
                print(f"  - Error: {e}")

                with open(job_log_file, 'a', encoding='utf-8') as f_log:
                    f_log.write(f"\n--- Execution FAILED for Job '{job.name}' at {time.ctime()} ---\n")
                    f_log.write(f"Error: {e}\n")
                
                print("Aborting remaining jobs.")
                return

        print("\n--- DAG Execution Finished Successfully ---")

# --- Example Usage ---

if __name__ == "__main__":
    import tempfile
    import shutil

    work_dir = Path(tempfile.gettempdir()) / "dag_example_clean"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir()
    
    print(f"Working in temporary directory: {work_dir}")
    os.chdir(work_dir)
    
    LOG_DIRECTORY = "pipeline_logs"

    # Job that takes a few seconds to run
    job_a = Job(
        name="long_process",
        command="echo 'Starting long process...'; sleep 1; echo '...halfway there...'; sleep 1; echo '...process finished.'",
        input_files=[],
        output_files=["long_process_output.txt"]
    )
    
    job_b = Job(
        name="quick_analysis",
        command="wc -w < long_process_output.txt > analysis.txt",
        input_files=["long_process_output.txt"],
        output_files=["analysis.txt"]
    )

    my_dag = DAG()
    my_dag.add_job(job_a)
    my_dag.add_job(job_b)

    print("\n\n===== RUNNING DAG =====")
    print(f"The main script will stay clean. To watch the detailed logs, open a new terminal and run:")
    print(f"$ tail -f {work_dir / LOG_DIRECTORY / 'long_process.log'}")
    print("--------------------------------------------------")
    
    my_dag.run(log_dir=LOG_DIRECTORY)