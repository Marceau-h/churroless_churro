from pathlib import Path
from os.path import expandvars

from filedetect import FileDetect, StemMode, TargetType


def positive_int(raw: str | int | None, label: str, default: int | None = None) -> int | None:
    if not raw:
        return default
    if isinstance(raw, str):
        raw = expandvars(raw)
        value = int(raw)
    elif isinstance(raw, int):
        value = raw
    else:
        raise ValueError(f"{label} must be a positive integer")
    if value <= 0:
        raise ValueError(f"{label} must be positive")
    return value


def validate_output_directories(directories: list[Path]) -> None:
    names = set()
    for directory in directories:
        if not directory.name or directory.name == "params.json":
            raise ValueError(f"Bad dir name {directory.name = !r}")
        if directory.name in names:
            raise ValueError(f"Dir name clashes {directory.name = !r}")
        names.add(directory.name)


def find_input_directories(root_dir: str | Path, dir_glob: str, limit: int | None = None) -> list[Path]:
    if limit is not None and limit <= 0:
        raise ValueError("limit must be a positive int")

    root = Path(root_dir).absolute()
    if not root.is_dir():
        raise ValueError(f"Input root {root} is not a dir")
    parts = Path(dir_glob).parts if dir_glob else ()
    if not parts or Path(dir_glob).is_absolute():
        raise ValueError("Directory glob must be a non-empty relative pattern")
    dir_depth = -1 if "**" in parts else len(parts) - 1

    directories = list(
        FileDetect.find(
            root,
            deep=dir_depth,
            target=TargetType.dirs,
            only_stems=dir_glob,
            stem_mode=StemMode.glob,
            follow_symlinks=True,
        )
    )
    if not directories:
        raise ValueError(f"No directories match {dir_glob!r} in {root}")
    if limit is not None:
        directories = directories[:limit]

    validate_output_directories(directories)
    return directories
