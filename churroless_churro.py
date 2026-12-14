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
from typing import Optional, List, Union, Tuple, AsyncGenerator, Never

from PIL import Image
from bs4 import BeautifulSoup
from lxml import etree
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm

JOB_ID = environ.get("JOB_ID", environ.get("SLURM_JOB_ID", environ.get("SLURM_JOBID", None)))
DATE = datetime.now().strftime('%Y%m%d_%H%M%S')
DEFAULT_MAX_OUTPUT_TOKENS = 4096
DEFAULT_MAX_TOKEN_RETRIES = 2


def assert_never(arg: Never) -> Never:
    raise AssertionError("Expected code to be unreachable")

class MaxTries(RuntimeError):
    pass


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

    def convert_to(self) -> "ImageFormat":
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


def _hit_max_output_tokens(response, max_output_tokens: Optional[int]) -> bool:
    if max_output_tokens is None:
        return False
    incomplete_details = getattr(response, "incomplete_details", None)
    if getattr(incomplete_details, "reason", None) == "max_output_tokens":
        return True
    if getattr(response, "status", None) == "incomplete" and incomplete_details is None:
        return True
    usage = getattr(response, "usage", None)
    output_tokens = getattr(usage, "output_tokens", None)
    return isinstance(output_tokens, int) and output_tokens >= max_output_tokens


def validate_xml(xml_text: str) -> Tuple[bool, Optional[str]]:
    if not xml_text or not xml_text.strip():
        return False, "Empty XML output"
    try:
        etree.fromstring(xml_text.encode("utf-8"), parser=etree.XMLParser(recover=False))
    except etree.XMLSyntaxError as exc:
        return False, str(exc)
    soup = BeautifulSoup(xml_text, "xml")
    if soup.find() is None:
        return False, "No XML root element found"
    return True, None


async def is_valid_xml(xml_text: str) -> Tuple[bool, Optional[str]]:
    return await asyncio.to_thread(validate_xml, xml_text)


async def do_one_image(
        client: AsyncOpenAI,
        model: str,
        prompt: str,
        file: ImageFile,
        max_output_tokens: Optional[int] = DEFAULT_MAX_OUTPUT_TOKENS,
        max_token_retries: int = DEFAULT_MAX_TOKEN_RETRIES,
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
    }
    if max_output_tokens is not None:
        create_kwargs["max_output_tokens"] = max_output_tokens

    total_attempts = max_token_retries + 1
    for attempt in range(total_attempts):
        response = await client.responses.create(**create_kwargs)
        if not _hit_max_output_tokens(response, max_output_tokens):
            return response.output_text, file
        if attempt == max_token_retries:
            warnings.warn(
                f"{file} hit max_output_tokens ({max_output_tokens}) on all {total_attempts} attempts; keeping truncated output",
                RuntimeWarning,
                stacklevel=2,
            )
            return response.output_text, file

    raise MaxTries(f"Unexpected error: failed to process {file} after {total_attempts} attempts")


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
        max_output_tokens: Optional[int] = DEFAULT_MAX_OUTPUT_TOKENS,
        max_token_retries: int = DEFAULT_MAX_TOKEN_RETRIES,
) -> AsyncGenerator[Tuple[Optional[str], ImageFile, Optional[Exception]], None]:
    semaphore = asyncio.Semaphore(concurrency)

    async def process_image(file: ImageFile) -> Tuple[Optional[str], ImageFile, Optional[Exception]]:
        async with semaphore:
            try:
                result_xml, result_file = await do_one_image(
                    client,
                    model,
                    prompt,
                    file,
                    max_output_tokens=max_output_tokens,
                    max_token_retries=max_token_retries,
                )
                return result_xml, result_file, None
            except Exception as exc:
                return None, file, exc

    tasks = [asyncio.create_task(process_image(file)) for file in files]
    for task in tqdm.as_completed(tasks, total=len(files)):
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
        image_formats: Optional[List[ImageFormat]] = None,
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
        image_formats = [ImageFormat(fmt.strip().lower()) for fmt in image_formats if fmt.strip()]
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
        max_output_tokens: Optional[int] = None,
        max_token_retries: int = DEFAULT_MAX_TOKEN_RETRIES,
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

    if max_output_tokens is None:
        env_max_tokens = environ.get("CHURROLESS_MAX_OUTPUT_TOKENS")
        max_output_tokens = int(env_max_tokens) if env_max_tokens else DEFAULT_MAX_OUTPUT_TOKENS
    assert isinstance(max_output_tokens, int) and max_output_tokens > 0, "max_output_tokens must be a positive integer"
    assert isinstance(max_token_retries, int) and max_token_retries >= 0, "max_token_retries must be a non-negative integer"

    if output_dir is None:
        output_dir = environ.get(
            "CHURROLESS_OUTPUT_DIR",
            Path.cwd() / "outputs" / f"churroless_output{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
    if isinstance(output_dir, str):
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    assert output_dir.is_dir(), f"{output_dir} is not a directory"

    num_files_out = 0
    failed_files = []
    invalid_xml_files = []
    validation_tasks = []

    async def check_output_xml(xml_text: str, image: ImageFile, xml_path: Path) -> None:
        valid, xml_error = await is_valid_xml(xml_text)
        if not valid:
            warnings.warn(
                f"Invalid XML output for {image} ({xml_path}): {xml_error}",
                RuntimeWarning,
                stacklevel=2,
            )
            invalid_xml_files.append({
                "file": str(image),
                "output": xml_path.as_posix(),
                "error": xml_error,
            })

    async with AsyncOpenAI(
        base_url=host_url,
        api_key=api_key,
    ) as client:
        if not await wait_for_connection(client):
            raise RuntimeError(f"Could not connect to {host_url}")

        now = datetime.now()
        now_pf = perf_counter_ns()

        print(f"""\
    Starting with the following parameters:
    Job ID: {JOB_ID or "N/A"}
    Model: {model}
    Host URL: {host_url}
    Output directory: {output_dir}
    Concurrency: {concurrency}
    Max output tokens: {max_output_tokens}
    Number of files: {len(input_files)}
    Prompt: {prompt}

    At: {now.isoformat()}  

    IDs:
        JOB_ID: {environ.get("JOB_ID")}
        SLURM_JOB_ID: {environ.get("SLURM_JOB_ID")}
        SLURM_JOBID: {environ.get("SLURM_JOBID")}
    """)

        async for result_xml, result_image, error in do_multiple_images(
                client=client,
                model=model,
                prompt=prompt,
                files=input_files,
                concurrency=concurrency,
                max_output_tokens=max_output_tokens,
                max_token_retries=max_token_retries,
        ):
            if error is not None:
                error_msg = f"{type(error).__name__}: {error}"
                warnings.warn(f"Failed to process {result_image}: {error_msg}", RuntimeWarning, stacklevel=2)
                failed_files.append({"file": str(result_image), "error": error_msg})
                continue
            image_output_dir = output_dir / result_image.output_subdir if result_image.output_subdir else output_dir
            image_output_dir.mkdir(parents=True, exist_ok=True)
            xml_path = image_output_dir / result_image.xml_name
            with xml_path.open(mode="w", encoding="utf-8") as f:
                f.write(result_xml)
            num_files_out += 1
            validation_tasks.append(asyncio.create_task(check_output_xml(result_xml, result_image, xml_path)))

    if validation_tasks:
        await asyncio.gather(*validation_tasks)

    if num_files_out == 0:
        first_error = failed_files[0]["error"] if failed_files else "unknown error"
        raise RuntimeError(f"All {len(input_files)} input files failed (first error: {first_error})")

    later_now = datetime.now()
    later_now_pf = perf_counter_ns()
    time_spent = (later_now_pf - now_pf)

    print(f"Finished at : {later_now.isoformat()}, took {time_spent / 1e9:.2f} seconds")

    return {
        "output_dir": output_dir.as_posix(),
        "input_files": [str(f) for f in input_files],
        "num_files_in": len(input_files),
        "num_files_out": num_files_out,
        "num_files_failed": len(failed_files),
        "failed_files": failed_files,
        "num_invalid_xml": len(invalid_xml_files),
        "invalid_xml_files": invalid_xml_files,

        "host_url": host_url,
        "model": model,
        "prompt": prompt,

        "concurrency": concurrency,
        "max_output_tokens": max_output_tokens,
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
    parser.add_argument("--run-group-id", help="Identifier shared by jobs submitted together (default generates one")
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
    env_max_output_tokens = environ.get("CHURROLESS_MAX_OUTPUT_TOKENS", "")
    default_max_output_tokens = int(env_max_output_tokens) if env_max_output_tokens.isdigit() else DEFAULT_MAX_OUTPUT_TOKENS
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=default_max_output_tokens,
        help=f"Maximum tokens generated per page before retrying (default: CHURROLESS_MAX_OUTPUT_TOKENS or {DEFAULT_MAX_OUTPUT_TOKENS})"
    )

    args = parser.parse_args()
    if args.max_output_tokens <= 0:
        parser.error("--max-output-tokens must be a positive integer")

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
            max_output_tokens=args.max_output_tokens,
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

