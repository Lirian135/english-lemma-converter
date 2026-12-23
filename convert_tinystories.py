"""Convert TinyStories into resumable lemma-tag JSONL shards."""

import argparse
import ctypes
from ctypes import wintypes
import errno
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
import sys
import time
from typing import Iterator

from datasets import load_dataset

from converter import EnglishConverter


DATASET_ID = "roneneldan/TinyStories"
SPLITS = ("train", "validation")
DEFAULT_CHUNK_SIZE = 10_000
DEFAULT_WORKERS = 4
PRIORITY_CLASSES = {
    "normal": 0x00000020,
    "below-normal": 0x00004000,
}
_WORKER_CONVERTER: EnglishConverter | None = None


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a positive integer") from error
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _set_priority(priority: str) -> None:
    if sys.platform != "win32":
        return
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.SetPriorityClass.restype = wintypes.BOOL
    if not kernel32.SetPriorityClass(
        kernel32.GetCurrentProcess(), PRIORITY_CLASSES[priority]
    ):
        raise ctypes.WinError()


def _initialize_worker(priority: str) -> None:
    global _WORKER_CONVERTER
    _set_priority(priority)
    _WORKER_CONVERTER = EnglishConverter()


def _convert_text(text: str) -> str:
    if _WORKER_CONVERTER is None:
        raise RuntimeError("Worker converter was not initialized")
    if not isinstance(text, str):
        raise TypeError("TinyStories row text must be a string")
    return _WORKER_CONVERTER.convert(text)


def _pid_is_running(pid: int) -> bool:
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.argtypes = [
            wintypes.DWORD,
            wintypes.BOOL,
            wintypes.DWORD,
        ]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.GetLastError.restype = wintypes.DWORD
        process = kernel32.OpenProcess(0x1000, False, pid)
        if process:
            kernel32.CloseHandle(process)
            return True
        error_code = kernel32.GetLastError()
        if error_code == 87:
            return False
        if error_code == 5:
            return True
        raise ctypes.WinError(error_code)

    try:
        os.kill(pid, 0)
    except OSError as error:
        return error.errno != errno.ESRCH
    return True


def _acquire_lock(output_dir: Path) -> tuple[Path, int]:
    lock_path = output_dir / ".conversion.lock"
    while True:
        try:
            descriptor = os.open(
                lock_path,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            )
        except FileExistsError:
            try:
                lock_text = lock_path.read_text(encoding="ascii").strip()
                owner_pid = int(lock_text)
            except (OSError, ValueError) as error:
                raise RuntimeError(
                    f"Cannot determine whether {lock_path} is stale; "
                    "inspect it before removing it."
                ) from error
            if _pid_is_running(owner_pid):
                raise RuntimeError(
                    f"Another conversion appears active (PID {owner_pid})."
                )
            lock_path.unlink()
            continue

        try:
            os.write(descriptor, str(os.getpid()).encode("ascii"))
            os.fsync(descriptor)
        except BaseException:
            os.close(descriptor)
            lock_path.unlink(missing_ok=True)
            raise
        return lock_path, descriptor


def _release_lock(lock_path: Path, descriptor: int) -> None:
    os.close(descriptor)
    lock_path.unlink(missing_ok=True)


def _read_completed_rows(split_dir: Path) -> tuple[int, bool]:
    completion_path = split_dir / "_SUCCESS.json"
    if completion_path.exists():
        return 0, True

    completed_rows = 0
    part_pattern = re.compile(r"part-(\d{9})-(\d+)\.jsonl\Z")
    for path in sorted(split_dir.glob("part-*.jsonl")):
        match = part_pattern.fullmatch(path.name)
        if match is None:
            raise RuntimeError(f"Unrecognized output shard name: {path.name}")
        start, row_count = (int(value) for value in match.groups())
        if start != completed_rows or row_count < 1:
            raise RuntimeError(
                f"Non-contiguous output shards in {split_dir}; "
                f"expected next row {completed_rows}, found {path.name}."
            )
        completed_rows += row_count
    return completed_rows, False


def _remove_incomplete_shards(split_dir: Path) -> None:
    for path in split_dir.glob(".part-*.jsonl.tmp"):
        path.unlink()


def _write_success_marker(split_dir: Path, total_rows: int) -> None:
    marker = split_dir / "_SUCCESS.json"
    temporary = split_dir / "._SUCCESS.json.tmp"
    with temporary.open("w", encoding="utf-8", newline="\n") as output:
        json.dump({"dataset": DATASET_ID, "rows": total_rows}, output)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, marker)


def _convert_split(
    split: str,
    output_dir: Path,
    workers: int,
    chunk_size: int,
    priority: str,
    limit: int | None,
) -> None:
    print(
        f"Loading TinyStories {split} split (cached locally by Hugging Face).",
        flush=True,
    )
    dataset = load_dataset(DATASET_ID, split=split)
    total_rows = len(dataset)
    split_dir = output_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)
    _remove_incomplete_shards(split_dir)

    current_row, is_complete = _read_completed_rows(split_dir)
    if is_complete:
        marker = json.loads((split_dir / "_SUCCESS.json").read_text(encoding="utf-8"))
        if marker.get("dataset") != DATASET_ID or marker.get("rows") != total_rows:
            raise RuntimeError(f"Completion marker does not match the {split} split.")
        print(f"{split}: already complete ({total_rows:,} rows).", flush=True)
        return
    if current_row > total_rows:
        raise RuntimeError(
            f"Output has {current_row:,} rows but the {split} split has "
            f"only {total_rows:,}."
        )

    target_row = total_rows
    if limit is not None:
        target_row = min(total_rows, current_row + limit)
    if current_row == target_row:
        if current_row == total_rows:
            _write_success_marker(split_dir, total_rows)
        print(f"{split}: no new rows requested.", flush=True)
        return

    print(
        f"{split}: resuming at row {current_row:,}/{total_rows:,}; "
        f"using {workers} workers ({priority} priority).",
        flush=True,
    )
    run_started = time.perf_counter()
    initial_row = current_row

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_initialize_worker,
        initargs=(priority,),
    ) as executor:
        while current_row < target_row:
            row_count = min(chunk_size, target_row - current_row)
            final_path = split_dir / f"part-{current_row:09d}-{row_count:05d}.jsonl"
            temporary_path = split_dir / f".{final_path.name}.tmp"
            stop_row = current_row + row_count
            text_rows: Iterator[str] = (
                dataset[index]["text"] for index in range(current_row, stop_row)
            )

            with temporary_path.open("w", encoding="utf-8", newline="\n") as output:
                for offset, converted_text in enumerate(
                    executor.map(_convert_text, text_rows, chunksize=16),
                    start=current_row,
                ):
                    json.dump(
                        {"id": offset, "text": converted_text},
                        output,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    output.write("\n")
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary_path, final_path)
            current_row = stop_row

            elapsed = time.perf_counter() - run_started
            processed_this_run = current_row - initial_row
            rows_per_second = processed_this_run / elapsed if elapsed else 0
            remaining = target_row - current_row
            eta_seconds = remaining / rows_per_second if rows_per_second else 0
            print(
                f"{split}: {current_row:,}/{total_rows:,} rows; "
                f"{rows_per_second:.1f} rows/s; "
                f"ETA {eta_seconds / 3600:.2f}h.",
                flush=True,
            )

    if current_row == total_rows:
        _write_success_marker(split_dir, total_rows)
        print(f"{split}: complete.", flush=True)
    elif current_row < total_rows:
        print(
            f"{split}: saved through row {current_row:,}; "
            "run the command again to continue.",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert TinyStories to lemma-tag JSONL shards; resumes automatically."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "tinystories_tagged",
        help="Output directory (default: data/tinystories_tagged).",
    )
    parser.add_argument(
        "--workers",
        type=_positive_int,
        default=DEFAULT_WORKERS,
        help=f"Conversion worker processes (default: {DEFAULT_WORKERS}).",
    )
    parser.add_argument(
        "--chunk-size",
        type=_positive_int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Rows per atomically saved shard (default: {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--priority",
        choices=tuple(PRIORITY_CLASSES),
        default="below-normal",
        help="Process priority (default: below-normal).",
    )
    parser.add_argument(
        "--limit",
        type=_positive_int,
        help="Maximum new rows to convert per split; mainly for smoke tests.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=SPLITS,
        default=list(SPLITS),
        help="Dataset splits to convert (default: train and validation).",
    )
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_path, lock_descriptor = _acquire_lock(output_dir)
    try:
        _set_priority(args.priority)
        for split in args.splits:
            _convert_split(
                split=split,
                output_dir=output_dir,
                workers=args.workers,
                chunk_size=args.chunk_size,
                priority=args.priority,
                limit=args.limit,
            )
    finally:
        _release_lock(lock_path, lock_descriptor)


if __name__ == "__main__":
    main()
