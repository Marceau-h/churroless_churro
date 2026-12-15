import json
import subprocess
import sys
from argparse import ArgumentParser
from itertools import batched
from pathlib import Path
from uuid import uuid4
from os import environ
from os.path import expandvars

from dotenv import load_dotenv

from utils import find_input_directories, positive_int

MANAGED_FLAGS = {
    "-i", "--input-dir",
    "--run-group-id",
    "-u", "--host-url",
    "--params-file",
}


def load_env_file(env_file: str | None) -> None:
    env_file = env_file or environ.get("CHURROLESS_ENV_FILE")
    env_file = expandvars(env_file) if env_file else None
    if env_file:
        env_path = Path(env_file)
        if not env_path.is_file():
            raise FileNotFoundError(f"Bad env file passed: {env_file}")
        load_dotenv(env_path, override=False)
        environ["CHURROLESS_ENV_FILE"] = env_file
    elif Path(".env").is_file():
        load_dotenv(".env", override=False)
    else:
        raise FileNotFoundError("env file not found, see the README for instructions on how to create one")


def save_manifest(manifest_path: Path, manifest: dict) -> None:
    manifest_path.write_text(json.dumps(manifest, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")


def submit_batches(
    directories: list[Path],
    root_dir: str | Path,
    dir_glob: str,
    batch_size: int,
    output_dir: str | Path | None,
    forwarded: list[str],
) -> Path:
    group_id = uuid4().hex
    slurm_script = Path(__file__).resolve().parent / "slurm_churroless_churro.bash"

    runs_dir = Path.cwd() / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = runs_dir / f"slurm_group_{group_id}.json"

    output_base = None
    if output_dir:
        base = Path(output_dir)
        base.mkdir(parents=True, exist_ok=True)
        output_base = base.resolve() / group_id

    batches = list(batched(directories, batch_size))
    jobs = []
    for idx, chunk in enumerate(batches, 1):
        entry = {"job_id": None, "status": "not_submitted"}
        if batch_size == 1:
            entry["input_dir"] = str(chunk[0])
        else:
            entry["input_dirs"] = [str(d) for d in chunk]
        if output_base is not None:
            entry["output_dir"] = str(output_base / chunk[0].name if len(chunk) == 1 else output_base)
            if batch_size > 1:
                entry["params_file"] = str(output_base / f"params_batch-{idx:03d}.json")
        jobs.append(entry)

    manifest = {
        "run_group_id": group_id,
        "root_dir": str(Path(root_dir).resolve()),
        "dir_glob": dir_glob,
    }
    if batch_size > 1:
        manifest["batch_size"] = batch_size
    manifest["jobs"] = jobs

    save_manifest(manifest_path, manifest)
    print(f"Run group: {group_id}")
    print(f"Manifest: {manifest_path}")

    try:
        for idx, (chunk, entry) in enumerate(zip(batches, jobs), 1):
            cmd = ["sbatch", "--parsable", str(slurm_script)]
            for d in chunk:
                cmd.extend(["--input-dir", str(d)])
            cmd.extend(["--run-group-id", group_id])
            if "output_dir" in entry:
                cmd.extend(["--output-dir", entry["output_dir"]])
            if "params_file" in entry:
                cmd.extend(["--params-file", entry["params_file"]])
            cmd.extend(forwarded)

            res = subprocess.run(cmd, capture_output=True, text=True)
            job_id = res.stdout.strip().split(";", 1)[0].strip() if res.returncode == 0 else ""
            if res.returncode != 0 or not job_id.isdigit():
                if res.returncode != 0:
                    err = " ".join(res.stderr.split()) or "sbatch failed"
                else:
                    err = f"Unexpected sbatch response: {res.stdout.strip()}"
                entry["status"] = "submission_failed"
                entry["error"] = err
                target = str(chunk[0]) if batch_size == 1 else f"batch {idx}/{len(batches)}"
                raise RuntimeError(f"Failed to submit {target}: {err}")

            entry["job_id"] = job_id
            entry["status"] = "submitted"
            label = str(chunk[0]) if batch_size == 1 else f"batch {idx}/{len(batches)} ({len(chunk)} dirs)"
            print(f"Submitted {label}: {job_id}")
    finally:
        save_manifest(manifest_path, manifest)

    return manifest_path


def main() -> None:
    parser = ArgumentParser(
        description="Submit multiple directories to SLURM in batches or individual jobs via slurm_churroless_churro.bash."
    )
    parser.add_argument("--root-dir", help="Root dir for subdir glob (default: CHURROLESS_ROOT_DIR)")
    parser.add_argument("--dir-glob", help="Glob selecting the input directories relative to --root-dir (default: CHURROLESS_DIR_GLOB)")
    parser.add_argument("--batch-size", help="Directories per SLURM job (default: CHURROLESS_BATCH_SIZE or 1; if 1, each directory is a separate job)")
    parser.add_argument("--limit", help="Submit only the first N matched directories (default: CHURROLESS_DIR_LIMIT)")
    parser.add_argument("-o", "--output-dir", help="Base directory for grouped job outputs (default: CHURROLESS_OUTPUT_DIR)")
    parser.add_argument("--env-file", help="Environment file to source (default: CHURROLESS_ENV_FILE or .env)")

    args, forwarded = parser.parse_known_args()

    if any(arg.split("=", 1)[0] in MANAGED_FLAGS for arg in forwarded):
        parser.error("--input-dir, --run-group-id, --host-url and --params-file are managed by the launcher")

    try:
        load_env_file(args.env_file)
    except FileNotFoundError as exc:
        parser.error(str(exc))

    root_dir = args.root_dir or environ.get("CHURROLESS_ROOT_DIR")
    dir_glob = args.dir_glob or environ.get("CHURROLESS_DIR_GLOB")
    output_dir = args.output_dir or environ.get("CHURROLESS_OUTPUT_DIR")

    assert isinstance(root_dir, str) and root_dir, "--root-dir (or CHURROLESS_ROOT_DIR) is required"
    assert isinstance(dir_glob, str) and dir_glob, "--dir-glob (or CHURROLESS_DIR_GLOB) is required"

    root_dir = expandvars(root_dir)
    dir_glob = expandvars(dir_glob)
    output_dir = expandvars(output_dir) if output_dir else None

    if not root_dir or not dir_glob:
        parser.error("--root-dir (or CHURROLESS_ROOT_DIR) and --dir-glob (or CHURROLESS_DIR_GLOB) are required")

    try:
        batch_size = positive_int(args.batch_size or environ.get("CHURROLESS_BATCH_SIZE"), "--batch-size (or CHURROLESS_BATCH_SIZE)", default=1) or 1
        limit = positive_int(args.limit or environ.get("CHURROLESS_DIR_LIMIT"), "--limit (or CHURROLESS_DIR_LIMIT)")
        directories = find_input_directories(root_dir, dir_glob, limit=limit)
    except ValueError as exc:
        parser.error(str(exc))

    try:
        submit_batches(
            directories=directories,
            root_dir=root_dir,
            dir_glob=dir_glob,
            batch_size=batch_size,
            output_dir=output_dir,
            forwarded=forwarded,
        )
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
