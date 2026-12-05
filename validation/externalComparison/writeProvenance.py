#!/usr/bin/env python3
"""Record the build, runs and source references of the Gamma comparison campaign."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
from tempfile import TemporaryDirectory


EXECUTABLE_TARGET = Path("validation/externalComparison/externalComparison")
SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".cu", ".h", ".hh", ".hpp", ".hxx", ".cuh", ".inl"}
SOURCE_FAMILIES = {"LAMMPS": "LAMMPSComparison", "PFC": "PFCComparison"}
CACHE_NAMES = {
    "BUILD_TESTING",
    "CMAKE_BUILD_TYPE",
    "CMAKE_CUDA_ARCHITECTURES",
    "CMAKE_GENERATOR",
    "CMAKE_HOME_DIRECTORY",
    "CMAKE_MAKE_PROGRAM",
}


def command(*args, cwd=None):
    """Capture the text of a successful read-only tool command."""
    return subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True).stdout


def sha256(path):
    """Hash a file's exact bytes without loading the whole file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as contents:
        for block in iter(lambda: contents.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path, root):
    """Identify a local artifact by relative path, byte count and content hash."""
    return {
        "path": path.relative_to(root).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def revision(root):
    """Record the revision and status of the requested component at capture time."""
    status_arguments = ["status", "--porcelain=v1", "--untracked-files=normal", "--", "."]
    changes = command("git", *status_arguments, cwd=root).splitlines()
    return {
        "root": str(root),
        "git_top_level": command("git", "rev-parse", "--show-toplevel", cwd=root).strip(),
        "head": command("git", "rev-parse", "HEAD", cwd=root).strip(),
        "dirty": bool(changes),
        "status_arguments": status_arguments,
        "status_entry_count": len(changes),
        "status_porcelain": changes,
    }


def reference_rows(beta_root, beta_revision):
    """Validate and fingerprint the archived Beta case inputs and checkpoints."""
    rows = []
    for family, directory_name in SOURCE_FAMILIES.items():
        case_directory = beta_root / "validation" / directory_name / "cases"
        for case in sorted(case_directory.iterdir()):
            if not case.is_dir():
                continue
            provenance = case / "PROVENANCE.md"
            contents = provenance.read_text(encoding="utf-8")
            official_source = re.search(r"^Official source:.*?\((https?://[^)]+)\)", contents, re.MULTILINE)
            if official_source is None:
                raise ValueError(f"Missing official source URL in {provenance}")
            checkpoint_fields = {}
            for index, field, value in re.findall(
                r"\| \x60compact_checkpoint_tables\[(\d+)\]\.(file|sha256)\x60 \| string \| \x60([^\x60]+)\x60 \|",
                contents,
            ):
                checkpoint_fields.setdefault(index, {})[field] = value
            checked_hashes = {entry["file"]: entry["sha256"] for entry in checkpoint_fields.values()}
            checkpoints = sorted((case / "checkpoints").glob("*.csv"))
            if not checkpoints or set(checked_hashes) != {p.relative_to(case).as_posix() for p in checkpoints}:
                raise ValueError(f"Inconsistent checkpoint list in {provenance}")
            artifacts = [
                ("case_source", case / f"{case.name}.cpp"),
                ("case_provenance", provenance),
            ] + [("checkpoint", path) for path in checkpoints]
            for role, path in artifacts:
                artifact = file_record(path, beta_root)
                checkpoint_recorded_sha256 = checked_hashes.get(path.relative_to(case).as_posix())
                if role == "checkpoint" and artifact["sha256"] != checkpoint_recorded_sha256:
                    raise ValueError(f"Checkpoint SHA256 differs from {provenance} for {path}")
                rows.append({
                    "family": family,
                    "case": case.name,
                    "beta_git_head": beta_revision,
                    "role": role,
                    "official_source": official_source.group(1),
                    **artifact,
                    "recorded_checkpoint_sha256": checkpoint_recorded_sha256,
                })
    return rows


def run_records(run_root):
    """Hash the completed-run manifest and the output artifacts it names."""
    manifest = run_root / "runs.csv"
    with manifest.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    records = []
    run_keys = set()
    for row in rows:
        case_id, variant = row["case"], row["variant"]
        if variant not in ("nominal", "half") or (case_id, variant) in run_keys:
            raise ValueError(f"Unexpected or duplicate run entry {case_id}/{variant}")
        run_keys.add((case_id, variant))
        output = run_root / case_id / variant
        summary = output / "summary.txt"
        summary_values = dict(
            line.split(": ", 1) for line in summary.read_text(encoding="utf-8").splitlines() if ": " in line
        )
        if summary_values["Case"] != case_id or summary_values["Native backend"] != row["backend"]:
            raise ValueError(f"Inconsistent case or backend in {summary}")
        records.append({
            **row,
            "return_code": int(row["return_code"]),
            "wall_seconds": float(row["wall_seconds"]),
            "completed_steps": int(summary_values["Completed steps"]),
            "completed_time_s": float(summary_values["Completed time [s]"]),
            "time_step_s": float(summary_values["Time step [s]"]),
            "files": [file_record(path, run_root) for path in (
                run_root / row["log"], summary, output / "trajectory.csv",
                output / "contacts.csv", output / "comparison.csv",
            )],
        })
    return manifest, records


def build_record(build_dir, executable):
    """Capture the configured compiler IDs, compiler versions and generated build commands."""
    cache = build_dir / "CMakeCache.txt"
    options = {}
    for line in cache.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith(("#", "//")):
            continue
        key_type, _, value = line.partition("=")
        key = key_type.partition(":")[0]
        if not key.endswith("-ADVANCED") and (key in CACHE_NAMES or key.startswith((
            "FUNDEMGAMMA_",
            "CMAKE_CACHE_",
            "CMAKE_CXX_COMPILER",
            "CMAKE_CXX_FLAGS",
            "CMAKE_CUDA_COMPILER",
            "CMAKE_CUDA_FLAGS",
        ))):
            options[key] = value
    compilers = {}
    for language in ("CXX", "CUDA"):
        configured = sorted((build_dir / "CMakeFiles").glob(f"*/CMake{language}Compiler.cmake"))
        if len(configured) != 1:
            raise ValueError(f"Expected one CMake {language} compiler configuration in {build_dir}")
        compiler_contents = configured[0].read_text(encoding="utf-8")
        compilers[language] = {
            key.lower(): re.search(rf'set\(CMAKE_{language}_COMPILER_{key} "([^"]+)"\)', compiler_contents).group(1)
            for key in ("ID", "VERSION")
        }
        compilers[language]["configuration"] = file_record(configured[0], build_dir)
    build_artifact = build_dir / EXECUTABLE_TARGET
    if executable.resolve() != build_artifact.resolve() and sha256(executable) != sha256(build_artifact):
        raise ValueError("The supplied executable does not match this build's comparison executable")
    commands = command(
        options["CMAKE_MAKE_PROGRAM"], "-t", "commands", EXECUTABLE_TARGET.as_posix(), cwd=build_dir
    ).splitlines()
    return {
        "directory": str(build_dir),
        "cmake_cache_options": options,
        "cmake_cache": file_record(cache, build_dir),
        "compilers": compilers,
        "generated_ninja_commands": commands,
        "executable": {
            **file_record(executable, executable.parent),
            "absolute_path": str(executable),
            "modified_at_utc": datetime.fromtimestamp(executable.stat().st_mtime, timezone.utc).isoformat(),
        },
    }



def verify_updated_comparison_objects(paths, source_root, build_dir, build):
    """Recompile changed comparison sources in isolation and compare the existing object bytes."""
    if not paths:
        return []
    verified = []
    compiler = build["cmake_cache_options"]["CMAKE_CXX_COMPILER"]
    commands = [shlex.split(line) for line in build["generated_ninja_commands"]]
    with TemporaryDirectory(prefix="fundem-provenance-") as work_dir:
        for path in paths:
            args = next(
                args for args in commands
                if args[0] == compiler and "-c" in args and args[-1] == str(path)
            ).copy()
            existing = build_dir / args[args.index("-o") + 1]
            recompiled = Path(work_dir) / existing.name
            for option in ("-MT", "-MF", "-MQ"):
                if option in args:
                    index = args.index(option)
                    del args[index : index + 2]
            for option in ("-MD", "-MMD"):
                if option in args:
                    args.remove(option)
            args[args.index("-o") + 1] = str(recompiled)
            subprocess.run(args, cwd=build_dir, check=True)
            existing_hash = sha256(existing)
            recompiled_hash = sha256(recompiled)
            verified.append({
                "source": path.relative_to(source_root).as_posix(),
                "existing_object": existing.relative_to(build_dir).as_posix(),
                "existing_object_sha256": existing_hash,
                "recompiled_object_sha256": recompiled_hash,
                "objects_are_byte_identical": existing_hash == recompiled_hash,
            })
    return verified


def main():
    """Write provenance.json and referenceManifest.csv alongside the completed-run manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--build-dir", required=True, type=Path)
    parser.add_argument("--beta-root", required=True, type=Path)
    parser.add_argument("--executable", type=Path)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    build_dir = args.build_dir.resolve()
    beta_root = args.beta_root.resolve()
    executable = (args.executable or build_dir / EXECUTABLE_TARGET).resolve()
    source_root = Path(__file__).resolve().parents[2]
    gamma = revision(source_root)
    beta = revision(beta_root)
    reference = reference_rows(beta_root, beta["head"])
    manifest, records = run_records(run_root)

    reference_cases = {(row["family"], row["case"]) for row in reference}
    expected_runs = {(family, case, variant) for family, case in reference_cases for variant in ("nominal", "half")}
    recorded_runs = {(row["family"], row["case"], row["variant"]) for row in records}
    if len(reference_cases) != 38 or expected_runs != recorded_runs:
        raise ValueError("The run manifest does not cover both resolutions of all 38 Beta cases")
    if any(row["return_code"] != 0 for row in records):
        raise ValueError("The run manifest includes unsuccessful executions")

    core_sources = [
        source_root / name for name in command("git", "ls-files", "-z", "--", "src", cwd=source_root).split("\0")
        if name and Path(name).suffix.lower() in SOURCE_SUFFIXES
    ]
    comparison_directory = source_root / EXECUTABLE_TARGET.parent
    comparison_sources = sorted(
        path for path in comparison_directory.rglob("*")
        if path.is_file() and path.suffix in {".cpp", ".h", ".cmake"}
    )
    cmake_files = [source_root / name for name in (
        "CMakeLists.txt", "CMakePresets.json", "validation/CMakeLists.txt",
        "validation/externalComparison/CMakeLists.txt",
    )]
    cmake_files.extend(sorted((source_root / "src").rglob("CMakeLists.txt")))
    build = build_record(build_dir, executable)
    modified_since_link = [
        path.relative_to(source_root).as_posix() for path in core_sources + comparison_sources + cmake_files
        if path.stat().st_mtime_ns > executable.stat().st_mtime_ns
    ]
    updated_translation_units = [
        path for path in comparison_sources if path.suffix == ".cpp"
        and path.relative_to(source_root).as_posix() in modified_since_link
    ]
    object_verification = verify_updated_comparison_objects(updated_translation_units, source_root, build_dir, build)
    logs_older_than_binary = [
        row["log"] for row in records
        if (run_root / row["log"]).stat().st_mtime_ns < executable.stat().st_mtime_ns
    ]

    reference_manifest = run_root / "referenceManifest.csv"
    with reference_manifest.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=tuple(reference[0]))
        writer.writeheader()
        writer.writerows(reference)
    provenance = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "Post-run capture of the available executable, configured build, working-tree source bytes and run "
            "artifacts. Source and log timestamps are consistency checks for these paths and do not establish "
            "the original build inputs independently."
        ),
        "gamma": gamma,
        "beta_reference_checkout": beta,
        "build": build,
        "compiled_comparison_sources": [file_record(path, source_root) for path in comparison_sources],
        "tracked_core_cpp_and_cuda": [file_record(path, source_root) for path in sorted(core_sources)],
        "build_configuration_sources": [file_record(path, source_root) for path in cmake_files],
        "source_paths_newer_than_executable": modified_since_link,
        "comparison_object_verification": object_verification,
        "run_logs_older_than_executable": logs_older_than_binary,
        "reference_manifest": {
            **file_record(reference_manifest, run_root),
            "unique_cases": len(reference_cases),
            "file_rows": len(reference),
            "verified_checkpoint_hashes": sum(row["role"] == "checkpoint" for row in reference),
        },
        "completed_runs": {
            "root": str(run_root),
            "manifest": file_record(manifest, run_root),
            "run_count": len(records),
            "successful_executions": sum(row["return_code"] == 0 for row in records),
            "backends": sorted({row["backend"] for row in records}),
            "runs": records,
        },
    }
    path = run_root / "provenance.json"
    path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"{len(records)} completed runs, {len(reference_cases)} reference cases, {len(reference)} reference files")
    print(f"Executable SHA256 {build['executable']['sha256']}")
    if modified_since_link or logs_older_than_binary:
        print("Timestamp differences are listed in provenance.json.")


if __name__ == "__main__":
    main()
