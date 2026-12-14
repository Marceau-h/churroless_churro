import asyncio
import base64
import json
import warnings
from io import BytesIO
from os import environ
from pathlib import Path
from datetime import datetime
from enum import StrEnum, auto
from time import perf_counter_ns
from typing import Optional, List, Union, Tuple, AsyncGenerator

from PIL import Image
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm

from typing import Never

JOB_ID = environ.get("JOB_ID", environ.get("SLURM_JOB_ID", environ.get("SLURM_JOBID", None)))
DATE = datetime.now().strftime('%Y%m%d_%H%M%S')


def assert_never(arg: Never) -> Never:
    raise AssertionError("Expected code to be unreachable")


class ImageFormat(StrEnum):
    png = auto()
    jpeg = auto()
    jpg = auto()
    webp = auto()
    gif = auto()
    tif = auto()
    tiff = auto()

    @classmethod
    def from_path(cls, path: Path) -> Optional["ImageFormat"]:
        suffix = path.suffix.lower()
        match suffix:
            case ".png":
                return cls.png
            case ".jpeg":
                return cls.jpeg
            case ".jpg":
                return cls.jpg
            case ".webp":
                return cls.webp
            case ".gif":
                return cls.gif
            case ".tif":
                return cls.tif
            case ".tiff":
                return cls.tiff
            case _:
                return None

    def needs_conversion(self) -> bool:
        match self:
            case ImageFormat.tif | ImageFormat.tiff:
                return True
            case _:
                return False

    def convert_to(self) -> ImageFormat:
        match self:
            case ImageFormat.tif | ImageFormat.tiff:
                return ImageFormat.png
            case _:
                return self

    def base64_prefix(self) -> str:
        match self:
            case ImageFormat.png:
                return "data:image/png;base64,"
            case ImageFormat.jpeg:
                return "data:image/jpeg;base64,"
            case ImageFormat.jpg:
                return "data:image/jpeg;base64,"
            case ImageFormat.webp:
                return "data:image/webp;base64,"
            case ImageFormat.gif:
                return "data:image/gif;base64,"
            case ImageFormat.tif | ImageFormat.tiff:
                return "data:image/png;base64,"
            case _:
                assert_never(self)

    def glob_pattern(self) -> str:
        match self:
            case ImageFormat.png:
                return "*.png"
            case ImageFormat.jpeg:
                return "*.jpeg"
            case ImageFormat.jpg:
                return "*.jpg"
            case ImageFormat.webp:
                return "*.webp"
            case ImageFormat.gif:
                return "*.gif"
            case ImageFormat.tif:
                return "*.tif"
            case ImageFormat.tiff:
                return "*.tiff"
            case _:
                assert_never(self)


class ImageFile:
    def __init__(self, path: Path, output_subdir: Optional[str] = None):
        self.path = path
        self.output_subdir = output_subdir
        self.format = ImageFormat.from_path(path)
        if self.format is None:
            raise ValueError(f"Unsupported image format for file {path}")

        self.stem = path.stem
        self.suffix = path.suffix.lower()
        self.extension = self.suffix[1:]  # remove the dot

        self.base64_prefix = self.format.base64_prefix()

    def open(self):
        return self.path.open("rb")

    def as_base64(self):
        if self.format.needs_conversion():
            with Image.open(self.path) as img:
                buf = BytesIO()
                img.convert("RGB").save(buf, format="PNG")
                image_data = buf.getvalue()
        else:
            with self.open() as f:
                image_data = f.read()

        base64_data = base64.b64encode(image_data).decode("utf-8")
        return f"{self.base64_prefix}{base64_data}"

    @property
    def xml_name(self):
        return self.path.with_suffix(".xml").name

    def __str__(self):
        return self.path.as_posix()


async def connexion_test(
        client: AsyncOpenAI,
) -> bool:
    try:
        await client.models.list()
        return True
    except Exception as e:
        print(f"Connection test failed: {e}")
        return False


async def wait_for_connection(
        client: AsyncOpenAI,
        timeout: int = 120,
        interval: int = 5,
) -> bool:
    start_time = perf_counter_ns()
    while True:
        try:
            assert await connexion_test(client), "Connection test failed"
            print("Connection successful")
            return True
        except Exception as e:
            elapsed_time = (perf_counter_ns() - start_time) / 1e9
            if elapsed_time >= timeout:
                print(f"Connection failed after {elapsed_time:.2f} seconds: {e}")
                return False
            print(f"Connection failed, retrying in {interval} seconds... ({elapsed_time:.2f}s elapsed)")
            await asyncio.sleep(interval)


async def do_one_image(
        client: AsyncOpenAI,
        model: str,
        prompt: str,
        file: ImageFile,
) -> Tuple[str, ImageFile]:
    image_url = await asyncio.to_thread(file.as_base64)
    create_kwargs = {
        "model": model,
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image", "image_url": image_url},
                ],
            }
        ],
    )
    }

    return response.output_text, file


async def do_one_image_file_api(
        client: AsyncOpenAI,
        model: str,
        prompt: str,
        file: ImageFile,
) -> Tuple[str, ImageFile]:
    with file.open() as f:
        up_file = client.files.create(
            file=f,
            purpose="vision",
        )

    response = await client.responses.create(
        model=model,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_file", "file_id": (await up_file).id},
                    {"type": "input_text", "text": prompt},
                ],
            }
        ],
    )

    return response.output_text, file


async def do_multiple_images(
        client: AsyncOpenAI,
        model: str,
        prompt: str,
        files: List[ImageFile],
        concurrency: int,
) -> AsyncGenerator[Tuple[str, ImageFile], None]:
    semaphore = asyncio.Semaphore(concurrency)

    async def process_image(file: ImageFile) -> Tuple[str, ImageFile]:
        async with semaphore:
            return await do_one_image(client, model, prompt, file)

    tasks = [asyncio.create_task(process_image(file)) for file in files]
    for task in tqdm(tasks, total=len(files)):
        yield await task


def _validate_output_directories(directories: List[Path]) -> None:
    names = set()
    for directory in directories:
        if not directory.name or directory.name == "params.json":
            raise ValueError(f"Bad dir name {directory.name = !r}")
        if directory.name in names:
            raise ValueError(f"Dir name clashes {directory.name = !r}")
        names.add(directory.name)


def find_input_directories(root_dir: Union[str, Path], dir_glob: str, limit: Optional[int] = None) -> List[Path]:
    if limit is not None and limit <= 0:
        raise ValueError("limit must be a positive int")

    root = Path(root_dir).absolute()
    if not root.is_dir():
        raise ValueError(f"Input root {root} is not a dir")
    if not dir_glob or Path(dir_glob).is_absolute():
        raise ValueError("Directory glob must be a non-empty relative pattern")

    directories = sorted(path for path in root.glob(dir_glob) if path.is_dir())
    if not directories:
        raise ValueError(f"No directories match {dir_glob!r} in {root}")
    if limit is not None:
        directories = directories[:limit]

    _validate_output_directories(directories)
    return directories


def find_images(
        input_dir: Union[str, Path, None] = None,
        image_formats: Optional[List[Union[ImageFormat]]] = None,
        glob_prefix: Optional[str] = None,
        root_dir: Union[str, Path, None] = None,
        dir_glob: Optional[str] = None,
        limit: Optional[int] = None,
        input_dirs: Optional[List[Union[str, Path]]] = None,
) -> Tuple[List[ImageFile], dict]:
    if input_dir is None and input_dirs is None and root_dir is None and dir_glob is None:
        env_root = environ.get("CHURROLESS_ROOT_DIR") or None
        env_glob = environ.get("CHURROLESS_DIR_GLOB") or None
        if env_root is not None or env_glob is not None:
            root_dir = env_root
            dir_glob = env_glob

    if (root_dir is None) != (dir_glob is None):
        raise ValueError("Both root_dir and dir_glob must be provided")
    if input_dirs is not None:
        if input_dir is not None or root_dir is not None or limit is not None:
            raise ValueError("input_dirs cannot be combined with input_dir, root_dir/dir_glob, or limit")
        if not input_dirs:
            raise ValueError("input_dirs must be a non-empty list")
        directories = []
        for path_like in input_dirs:
            directory = Path(path_like).absolute()
            if not directory.is_dir():
                raise ValueError(f"Input path {directory} is not a directory")
            directories.append(directory)
        _validate_output_directories(directories)
    elif root_dir is not None:
        if input_dir is not None:
            raise ValueError("input_dir cannot be combined with root_dir and dir_glob")
        if limit is None:
            env_limit = environ.get("CHURROLESS_DIR_LIMIT") or None
            if env_limit is not None:
                try:
                    limit = int(env_limit)
                except ValueError as exc:
                    raise ValueError("CHURROLESS_DIR_LIMIT must be a positive integer") from exc
        directories = find_input_directories(root_dir, dir_glob, limit=limit)
    else:
        if limit is not None:
            raise ValueError("limit can only be used with root_dir and dir_glob")
        if input_dir is None:
            input_dir = environ.get("CHURROLESS_INPUT_DIR", "examples/mini_ballard")
        input_dir = Path(input_dir)
        assert input_dir.is_dir(), f"Input path {input_dir} is not a directory"
        directories = [input_dir]

    use_subdirs = root_dir is not None or input_dirs is not None

    if glob_prefix is None:
        glob_prefix = environ.get("CHURROLESS_GLOB_PREFIX", "")

    if image_formats is None:
        image_formats = environ.get("CHURROLESS_IMAGE_FORMATS", "png").split(",")
        image_formats = [ImageFormat(fmt.strip()) for fmt in image_formats]
    assert len(image_formats) > 0, "At least one image format must be specified"
    assert all(isinstance(fmt, ImageFormat) for fmt in image_formats), "All image formats must be valid ImageFormat values"

    patterns = [f"{glob_prefix}{fmt.glob_pattern()}" for fmt in image_formats]
    # + rapide mais marche pas sur sacado (trop vieux glob?)
    # globiboulga = f"{{{','.join(patterns)}}}" if len(patterns) > 1 else patterns[0]
    # image_paths = list(input_dir.glob(globiboulga))
    # files = [ImageFile(path) for path in image_paths]

    files = []
    output_paths = set()
    for directory in directories:
        paths = {
            path
            for pattern in patterns
            for path in directory.glob(pattern, case_sensitive=False)
            if path.is_file()
        }
        for path in sorted(paths):
            image = ImageFile(path, directory.name if use_subdirs else None)
            output_path = (image.output_subdir, image.xml_name)
            if output_path in output_paths:
                if use_subdirs:
                    raise ValueError(f"Multiple images would write to {directory.name}/{image.xml_name}")
                warnings.warn(
                    f"Multiple images share output filename {image.xml_name} in {directory}; later files will overwrite earlier XML outputs",
                    UserWarning,
                    stacklevel=2,
                )
            output_paths.add(output_path)
            files.append(image)

    params = {
        "image_formats": [fmt.value for fmt in image_formats],
        "glob_prefix": glob_prefix,
    }
    if root_dir is not None:
        params.update({
            "root_dir": Path(root_dir).absolute().as_posix(),
            "dir_glob": dir_glob,
            "input_dirs": [directory.as_posix() for directory in directories],
        })
    elif input_dirs is not None:
        params["input_dirs"] = [directory.as_posix() for directory in directories]
    else:
        params["input_dir"] = input_dir.as_posix()
    return files, params


async def main(
        input_files: List[ImageFile],
        prompt: Optional[str] = None,
        output_dir: Union[str, Path, None] = None,
        model: Optional[str] = None,
        concurrency: Optional[int] = None,
        host_url: Optional[str] = None,
        api_key: Optional[str] = None,
) -> dict:
    if prompt is None:
        prompt_file = environ.get("CHURROLESS_PROMPT_FILE", None)
        if prompt_file is not None:
            prompt = Path(prompt_file).read_text(encoding="utf-8")
        else:
            prompt = environ.get(
                "CHURROLESS_PROMPT",
                "Transcribe the entirety of this historical document to XML format."
            )
    assert isinstance(prompt, str), "Prompt must be a string"

    if model is None:
        model = environ.get("CHURROLESS_MODEL", "mradermacher/churro-3B-GGUF:Q4_K_M")
    assert isinstance(model, str), "Model must be a string"

    assert isinstance(input_files, list) and len(input_files) > 0, "Input files must be a non-empty list"
    assert all(isinstance(f, ImageFile) for f in input_files), "All input files must be of type ImageFile"

    if concurrency is None:
        concurrency = int(environ.get("CHURROLESS_CONCURRENCY", 5))
    assert isinstance(concurrency, int) and concurrency > 0, "Concurrency must be a positive integer"

    if host_url is None:
        host_url = environ.get("CHURROLESS_HOST_URL", "http://localhost:8080")
    assert isinstance(host_url, str) and host_url.startswith("http"), "Host URL must be a valid URL string"

    if api_key is None:
        api_key = environ.get("CHURROLESS_KEY", "dummy")
    assert isinstance(api_key, str) and len(api_key) > 0, "API key must be a non-empty string"

    if output_dir is None:
        output_dir = environ.get(
            "CHURROLESS_OUTPUT_DIR",
            Path.cwd() / "outputs" / f"churroless_output{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
    if isinstance(output_dir, str):
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    assert output_dir.is_dir(), f"{output_dir} is not a directory"

    client = AsyncOpenAI(
        base_url=host_url,
        api_key=api_key,
    )
    await wait_for_connection(client)

    now = datetime.now()
    now_pf = perf_counter_ns()

    print(f"""\
    Starting with the following parameters:
    Job ID: {JOB_ID or "N/A"}
    Model: {model}
    Host URL: {host_url}
    Output directory: {output_dir}
    Concurrency: {concurrency}
    Number of files: {len(input_files)}
    Prompt: {prompt}

    At: {now.isoformat()}  

    IDs:
        JOB_ID: {environ.get("JOB_ID")}
        SLURM_JOB_ID: {environ.get("SLURM_JOB_ID")}
        SLURM_JOBID: {environ.get("SLURM_JOBID")}
    """)

    async for result_xml, result_image in do_multiple_images(
            client=client,
            model=model,
            prompt=prompt,
            files=input_files,
            concurrency=concurrency,
    ):
        with (output_dir / result_image.xml_name).open(mode="w", encoding="utf-8") as f:
            f.write(result_xml)

    later_now = datetime.now()
    later_now_pf = perf_counter_ns()
    time_spent = (later_now_pf - now_pf)

    print(f"Finished at : {later_now.isoformat()}, took {time_spent / 1e9:.2f} seconds")

    return {
        "output_dir": output_dir.as_posix(),
        "input_files": [str(f) for f in input_files],
        "num_files_in": len(input_files),
        "num_files_out": len(list(output_dir.iterdir())),

        "host_url": host_url,
        "model": model,
        "prompt": prompt,

        "concurrency": concurrency,
        "start_time": now.isoformat(),
        "time_spent": time_spent,
        "end_time": later_now.isoformat(),
        "time_spent_seconds": time_spent / 1e9,
        "time_spent_per_page": time_spent / len(input_files),
        "time_spent_per_page_seconds": (time_spent / 1e9) / len(input_files),
        "job_id": JOB_ID or "N/A"
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run VLM models for Automatic Text Recognition (ATR) tasks."
    )
    parser.add_argument(
        "--input-dir", "-i",
        action="append",
        default=None,
        help="Directory containing input images; repeat to process multiple directories into subdirectories (default: CHURROLESS_INPUT_DIR or 'examples/mini_ballard')"
    )
    parser.add_argument("--root-dir", help="Root directory for the first-stage directory glob (default: CHURROLESS_ROOT_DIR)")
    parser.add_argument("--dir-glob", help="Glob selecting input directories relative to --root-dir (default: CHURROLESS_DIR_GLOB)")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N matched directories while using a root dir (default: CHURROLESS_DIR_LIMIT)")
    parser.add_argument("--run-group-id", help="Identifier shared by jobs submitted together (default generates one)"
    parser.add_argument("--params-file", default=None, help="Path for writing run metadata JSON (default: <output-dir>/params.json)")
    parser.add_argument(
        "--output-dir", "-o",
        default=None,
        help="Directory to save output XMLs (default: CHURROLESS_OUTPUT_DIR or a job/date specific directory)"
    )
    parser.add_argument(
        "--glob-prefix", "-g",
        default=environ.get("CHURROLESS_GLOB_PREFIX", ""),
        help="Prefix glob pattern for filtering images (default: CHURROLESS_GLOB_PREFIX or '')"
    )
    parser.add_argument(
        "--image-formats",
        default=environ.get("CHURROLESS_IMAGE_FORMATS", "png"),
        help="Comma-separated image formats to process, e.g. png,jpg (default: CHURROLESS_IMAGE_FORMATS or 'png')"
    )
    parser.add_argument(
        "--prompt", "-p",
        default=None,
        help="Prompt text for transcription (default: CHURROLESS_PROMPT environment variable)"
    )
    parser.add_argument(
        "--prompt-file", "-f",
        default=None,
        help="Path to a file containing the prompt (default: CHURROLESS_PROMPT_FILE environment variable)"
    )
    parser.add_argument(
        "--model", "-m",
        default=environ.get("CHURROLESS_MODEL", "mradermacher/churro-3B-GGUF:Q4_K_M"),
        help="Model name or identifier (default: CHURROLESS_MODEL or 'mradermacher/churro-3B-GGUF:Q4_K_M')"
    )

    env_concurrency = environ.get("CHURROLESS_CONCURRENCY", "")
    default_concurrency = int(env_concurrency) if env_concurrency.isdigit() else 5
    parser.add_argument(
        "--concurrency", "-c",
        type=int,
        default=default_concurrency,
        help=f"Number of concurrent image requests (default: CHURROLESS_CONCURRENCY or {default_concurrency})"
    )
    parser.add_argument(
        "--host-url", "-u",
        default=environ.get("CHURROLESS_HOST_URL", "http://localhost:8080"),
        help="VLM server host URL (default: CHURROLESS_HOST_URL or 'http://localhost:8080')"
    )
    parser.add_argument(
        "--api-key", "--key", "-k",
        default=environ.get("CHURROLESS_KEY", "dummy"),
        help="API key for the server (default: CHURROLESS_KEY or 'dummy')"
    )

    args = parser.parse_args()

    # Parse image formats
    image_formats = [
        ImageFormat(fmt.strip().lower()) for fmt in args.image_formats.split(",") if fmt.strip()
    ]

    output_dir = args.output_dir
    if output_dir is None:
        base_out = environ.get("CHURROLESS_OUTPUT_DIR")
        if base_out:
            base_out = Path(base_out)
        else:
            base_out = Path.cwd() / "outputs"

        suffix = f"churroless_output_{f'job-{JOB_ID}' if JOB_ID is not None else f'date-{DATE}'}"
        output_dir = base_out / suffix
    else:
        output_dir = Path(output_dir)

    import sys

    prompt = None
    if args.prompt_file is not None:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    elif args.prompt is not None:
        prompt = args.prompt
    elif not sys.stdin.isatty():
        piped_prompt = sys.stdin.read().strip()
        if piped_prompt:
            prompt = piped_prompt

    if prompt is None:
        env_prompt_file = environ.get("CHURROLESS_PROMPT_FILE", None)
        if env_prompt_file is not None:
            prompt = Path(env_prompt_file).read_text(encoding="utf-8")
        else:
            prompt = environ.get(
                "CHURROLESS_PROMPT",
                "Transcribe the entirety of this historical document to XML format."
            )

    if args.input_dir is None:
        single_input_dir, multi_input_dirs = None, None
    elif len(args.input_dir) == 1:
        single_input_dir, multi_input_dirs = args.input_dir[0], None
    else:
        single_input_dir, multi_input_dirs = None, args.input_dir

    try:
        input_files, params_find = find_images(
            input_dir=single_input_dir,
            image_formats=image_formats,
            glob_prefix=args.glob_prefix,
            root_dir=args.root_dir,
            dir_glob=args.dir_glob,
            limit=args.limit,
            input_dirs=multi_input_dirs,
        )
    except ValueError as exc:
        parser.error(str(exc))

    params_run = asyncio.run(
        main(
            prompt=prompt,
            model=args.model,
            input_files=input_files,
            output_dir=output_dir,
            concurrency=args.concurrency,
            host_url=args.host_url,
            api_key=args.api_key,
        )
    )

    params = {
        **params_find,
        **params_run,
    }
    if args.run_group_id is not None:
        params["run_group_id"] = args.run_group_id

    output_dir = Path(params_run["output_dir"])
    params_path = Path(args.params_file) if args.params_file is not None else output_dir / "params.json"
    params_path.parent.mkdir(parents=True, exist_ok=True)

    with params_path.open(mode="w", encoding="utf-8") as f:
        json.dump(params, f, indent=4, ensure_ascii=False)

