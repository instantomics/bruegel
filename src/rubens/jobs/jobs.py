import os
import subprocess
import time
import argparse
from collections import deque
from pathlib import Path
from typing import List, Dict, Set, Optional, Tuple, Any
import json
import hashlib
import pathlib

# --- Resource Manager Class ---

preloaded = {}


def hash_to_adjective_noun(data, adjectives, nouns):
    # Serialize and hash the input
    json_str = json.dumps(data, sort_keys=True, separators=(',', ':'))
    hash_bytes = hashlib.sha256(json_str.encode()).digest()
    hash_int = int.from_bytes(hash_bytes, byteorder='big')

    # Split into two parts: one for adjective, one for noun
    adj_index = hash_int % len(adjectives)
    noun_index = (hash_int // len(adjectives)) % len(nouns)

    return f"{adjectives[adj_index]}-{nouns[noun_index]}".replace("'", "").replace('"', "")

def download_wordnet():
    preloaded = {}
    if "adjectives" not in preloaded:
        import nltk
        from nltk.corpus import wordnet as wn

        # Make sure corpora are downloaded
        nltk.download('wordnet')
        nltk.download('omw-1.4')  # for extended word coverage

        # Get adjectives
        adjectives = set()
        for syn in wn.all_synsets(pos=wn.ADJ):
            for lemma in syn.lemmas():
                if  "_" not in lemma.name() and "-" not in lemma.name():  # Avoid multi-word adjectives
                    adjectives.add(lemma.name().lower().replace('_', '-'))
        preloaded["adjectives"] = sorted(adjectives)
    if "nouns" not in preloaded:
        # Get nouns
        nouns = set()
        for syn in wn.all_synsets(pos=wn.NOUN):
            for lemma in syn.lemmas():
                if "_" not in lemma.name() and "-" not in lemma.name():  # Avoid multi-word nouns
                    nouns.add(lemma.name().lower().replace('_', '-'))
        preloaded["nouns"] = sorted(nouns)
    import pickle
    pickle.dump(preloaded, open(pathlib.Path("/home/wouters/wordnet_preloaded.pkl").resolve(), "wb"))

def nameit(d, include_values=True):
    global preloaded

    import pickle
    if not preloaded:
        try:
            preloaded = pickle.load(open(pathlib.Path("/home/wouters/wordnet_preloaded.pkl").resolve(), "rb"))
        except FileNotFoundError:
            download_wordnet()

    json_str = json.dumps(d, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hash_to_adjective_noun(json_str, preloaded["adjectives"], preloaded["nouns"])


class ResourceManager:
    """
    Manages the available system resources (CPUs, GPUs).
    """

    def __init__(self, cpus: int, gpu_ids: List[str]):
        self.total_cpus = cpus
        self.available_cpus = cpus

        self.total_gpus = set(gpu_ids)
        self.available_gpus = set(gpu_ids)

        print(f"Resource Manager Initialized:")
        print(f"  - Total CPUs: {self.total_cpus}")
        print(f"  - Available GPUs: {', '.join(self.total_gpus) or 'None'}")

    def can_satisfy(self, job: "Job") -> bool:
        """Check if there are enough free resources to run a job."""
        return self.available_cpus >= job.cpus and len(self.available_gpus) >= job.gpus

    def claim(self, job: "Job") -> Dict[str, Any]:
        """
        Claim resources for a job. This should only be called after can_satisfy() returns True.

        Returns:
            A dictionary of the specific resources allocated (e.g., {'gpus': ['cuda:0']}).
        """
        if not self.can_satisfy(job):
            return None  # Should not happen if used correctly

        self.available_cpus -= job.cpus

        # Allocate specific GPUs
        allocated_gpu_ids = []
        if job.gpus > 0:
            allocated_gpu_ids = list(self.available_gpus)[: job.gpus]
            for gpu_id in allocated_gpu_ids:
                self.available_gpus.remove(gpu_id)

        allocated = {"gpus": allocated_gpu_ids}
        print(
            f"  [Resource] Claimed for '{job.name}': {job.cpus} CPUs, GPUs {allocated_gpu_ids}. "
            f"Available: {self.available_cpus} CPUs, {len(self.available_gpus)} GPUs."
        )
        return allocated

    def release(self, job: "Job", allocated_resources: Dict[str, Any]):
        """Release resources claimed by a finished job."""
        self.available_cpus += job.cpus

        allocated_gpus = allocated_resources.get("gpus", [])
        for gpu_id in allocated_gpus:
            self.available_gpus.add(gpu_id)

        print(
            f"  [Resource] Released from '{job.name}': {job.cpus} CPUs, GPUs {allocated_gpus}. "
            f"Available: {self.available_cpus} CPUs, {len(self.available_gpus)} GPUs."
        )


# --- Job Class (MODIFIED) ---


class Job:
    """
    Represents a single job with resource requirements.
    The `command` string can use the placeholder `{gpu_ids}` which will be
    replaced by a comma-separated list of assigned GPU IDs (e.g., "cuda:0,cuda:1").
    """

    def __init__(
        self,
        name: str,
        command: str,
        input_files: List[str],
        output_files: List[str],
        cpus: int = 1,
        gpus: int = 0,
    ):
        if not name or not command or not output_files:
            raise ValueError("Job must have a name, command, and output files.")
        self.name = name
        self.command = command
        self.input_files = [Path(f) for f in input_files]
        self.output_files = [Path(f) for f in output_files]
        self.cpus = cpus
        self.gpus = gpus

    def is_up_to_date(self, verbose=False) -> bool:
        # Same logic as before...
        for f_out in self.output_files:
            if not f_out.exists():
                if verbose:
                    print(f"  - Reason: Output file '{f_out}' is missing.")
                return False
        oldest_output_mtime = min(f.stat().st_mtime for f in self.output_files)
        if not self.input_files:
            if verbose:
                print("  - Reason: No input files, assuming job is up-to-date.")
            return True
        try:
            newest_input_mtime = max(f.stat().st_mtime for f in self.input_files)
        except FileNotFoundError as e:
            if verbose:
                print(f"  - Reason: Input file '{e.filename}' is missing.")
            return False

        if verbose:
            print(
                f"  - Oldest output mtime: {oldest_output_mtime}, Newest input mtime: {newest_input_mtime}"
            )
            print(
                f"  - Job '{self.name}' is {'up-to-date' if oldest_output_mtime >= newest_input_mtime else 'out-of-date'}."
            )

        return oldest_output_mtime >= newest_input_mtime

    def run(
        self, log_file: Path, allocated_resources: Dict[str, Any]
    ) -> subprocess.Popen:
        """
        Starts the job's command and returns the Popen object.
        It formats the command with the assigned GPU IDs.
        """
        # Ensure output/log directories exist
        log_file.parent.mkdir(parents=True, exist_ok=True)
        for f_out in self.output_files:
            f_out.parent.mkdir(parents=True, exist_ok=True)

        # Format the command with the allocated GPU IDs
        gpu_ids_str = ",".join(allocated_resources.get("gpus", []))
        final_command = self.command.format(gpu_ids=gpu_ids_str)

        # Set CUDA_VISIBLE_DEVICES for GPU isolation
        env = os.environ.copy()
        if gpu_ids_str:
            env["CUDA_VISIBLE_DEVICES"] = gpu_ids_str

        print(f"  [Action] Starting '{self.name}' with command: {final_command}")

        with open(log_file, "w", encoding="utf-8") as f_log:
            f_log.write(f"\n--- Starting Job '{self.name}' at {time.ctime()} ---\n")
            f_log.write(f"Command: {final_command}\n")
            f_log.write(
                f"CUDA_VISIBLE_DEVICES: {env.get('CUDA_VISIBLE_DEVICES', 'Not set')}\n---\n"
            )
            f_log.flush()

            # Start the process, appending logs
            process = subprocess.Popen(
                final_command, shell=True, stdout=f_log, stderr=f_log, env=env
            )

            print(" [Action] Job started, logging to:")
            print(f"tail -f \"{log_file.absolute()}\"")
        return process


# --- DAG Class (MODIFIED for Parallel Execution) ---


class DAG:
    # __init__, add_job, _get_execution_order are the same as before
    def __init__(self):
        self.jobs: Dict[str, Job] = {}
        self.dependencies: Dict[str, Set[str]] = {}
        self.dependents: Dict[str, Set[str]] = {}
        self.output_file_map: Dict[Path, str] = {}

    def add_job(self, job: Job, check_unique=False) -> None:
        if check_unique and (job.name in self.jobs):
            raise ValueError(f"Job name '{job.name}' is not unique.")
        elif job.name in self.jobs:
            # remove 
            print(f"Warning: Job '{job.name}' already exists. Overwriting it.")
            # Remove existing job's output files from the map
            for f_out in self.jobs[job.name].output_files:
                if f_out in self.output_file_map:
                    del self.output_file_map[f_out]
            # Remove existing job's dependencies and dependents
            for dep in self.dependencies.get(job.name, []):
                self.dependents[dep].discard(job.name)
            for dep in self.dependents.get(job.name, []):
                self.dependencies[dep].discard(job.name)
        for f_out in job.output_files:
            if f_out in self.output_file_map:
                raise ValueError(f"Output file '{f_out}' is produced by multiple jobs.")
        self.jobs[job.name] = job
        self.dependencies[job.name] = set()
        self.dependents[job.name] = set()
        for f_out in job.output_files:
            self.output_file_map[f_out] = job.name
        for f_in in job.input_files:
            if f_in in self.output_file_map:
                producer = self.output_file_map[f_in]
                self.dependencies[job.name].add(producer)
                self.dependents[producer].add(job.name)

    def run(
        self,
        total_cpus: int,
        gpu_ids: List[str] = tuple(),
        dry: bool = False,
        log_dir: str = ".dag_logs",
    ):
        """
        Executes the DAG in parallel according to dependencies and resource constraints.
        """
        print("\n--- Starting Parallel DAG Execution ---")

        # 1. Initialization
        resource_manager = ResourceManager(cpus=total_cpus, gpu_ids=gpu_ids)
        log_dir_path = Path(log_dir)
        log_dir_path.mkdir(exist_ok=True)

        jobs_to_run = {
            name: job for name, job in self.jobs.items() if not job.is_up_to_date()
        }
        if not jobs_to_run:
            print("All jobs are up-to-date. Nothing to do.")
            return

        print(f"Jobs to run: {', '.join(jobs_to_run.keys())}")

        # Dependency tracking for jobs that need to run
        in_degree = {
            name: len(self.dependencies[name].intersection(jobs_to_run.keys()))
            for name in jobs_to_run
        }

        ready_queue = deque([name for name, degree in in_degree.items() if degree == 0])
        running_jobs: Dict[
            str, Tuple[subprocess.Popen, Dict]
        ] = {}  # name -> (process, allocated_resources)
        completed_jobs: Set[str] = set()

        # 2. Main Scheduling Loop
        while len(completed_jobs) < len(jobs_to_run):
            # 2a. Check for finished jobs
            for name in list(running_jobs.keys()):
                process, allocated = running_jobs[name]
                if process.poll() is not None:  # Process has finished
                    del running_jobs[name]
                    if process.returncode == 0:
                        print(f"  [Status] Job '{name}' completed successfully.")
                        completed_jobs.add(name)
                        resource_manager.release(self.jobs[name], allocated)
                        # Make dependents ready
                        for dep_name in self.dependents[name]:
                            if dep_name in in_degree:
                                in_degree[dep_name] -= 1
                                if in_degree[dep_name] == 0:
                                    ready_queue.append(dep_name)
                    else:
                        print(f"\n--- DAG FAILED ---")
                        print(
                            f"Job '{name}' failed with exit code {process.returncode}. See log '{log_dir}/{name}.log'."
                        )
                        print(f"cat \"{log_dir_path.absolute()}/{name}.log\"")
                        # Terminate all other running jobs
                        for proc, _ in running_jobs.values():
                            proc.terminate()
                        return

            # 2b. Try to launch new jobs from the ready queue
            for _ in range(len(ready_queue)):
                job_name = ready_queue[0]
                job = self.jobs[job_name]

                if resource_manager.can_satisfy(job):
                    ready_queue.popleft()  # Dequeue the job
                    if dry:
                        print(
                            f"  [Dry Run] Would run '{job.name}' with command: {job.command}"
                        )
                        # In dry run, pretend it finishes instantly to check the whole graph
                        completed_jobs.add(job_name)
                        for dep_name in self.dependents[job_name]:
                            if dep_name in in_degree:
                                in_degree[dep_name] -= 1
                                if in_degree[dep_name] == 0:
                                    ready_queue.append(dep_name)
                    else:
                        allocated = resource_manager.claim(job)
                        log_file = log_dir_path / f"{job.name}.log"
                        process = job.run(log_file, allocated)
                        running_jobs[job_name] = (process, allocated)
                else:
                    break  # Cannot satisfy the first job, so wait

            # 2c. Prevent a busy-wait loop
            time.sleep(1)

        print("\n--- DAG Execution Finished Successfully ---")
