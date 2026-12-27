from __future__ import annotations

import hashlib
import itertools
from pathlib import Path
from typing import Any

import msgspec

from ._version import VERSION

SUPPORTED_KEYS = frozenset(
    (
        "add_editors_note",
        "add_replacements",
        "cache",
        "check_only",
        "exclude",
        "files",
        "force_regen",
        "infer_type_checking_imports",
        "per_file_add_replacements",
        "per_file_exclude",
        "ruff_fix",
        "ruff_format",
        "transform_docstrings",
    )
)


class Config(msgspec.Struct):
    add_editors_note: bool
    transform_docstrings: bool
    cache: bool
    extra_replacements: dict[str, dict[str, str]]
    exclude: dict[str, list[str]]
    files: dict[str, str]
    force_regen: bool
    check_only: bool
    infer_type_checking_imports: bool
    ruff_fix: bool
    ruff_format: bool

    def key(self) -> str:
        # 'check_only' does not influence the output, so it must not change the key
        config = msgspec.structs.replace(self, check_only=False)
        return hashlib.sha1(msgspec.json.encode(config) + VERSION.encode()).hexdigest()


def _collect_paths(file_names: dict[str, str]) -> dict[str, str]:
    files = {}
    for source_name, target_name in file_names.items():
        source_path = Path(source_name)
        target_path = Path(target_name)

        if not source_path.exists():
            raise FileNotFoundError(str(source_path))

        if source_path.is_dir():
            for file in source_path.rglob("*.py"):
                files[str(file)] = str(target_path / (file.relative_to(source_path)))
        else:
            files[str(source_path)] = str(target_path)

    return files


def _read_config_file(path: Path) -> dict[str, Any]:
    pyproject: dict[str, Any] = msgspec.toml.decode(path.read_bytes())
    config: dict[str, Any] = pyproject.get("tool", {}).get("unasyncd", {})
    return config


def find_unknown_keys(path: Path) -> list[str]:
    """Return the keys in the config file at ``path`` that are not supported."""
    if not path.is_file():
        return []
    return sorted(_read_config_file(path).keys() - SUPPORTED_KEYS)


def _resolve_targets(
    selected: dict[str, str | None], configured: dict[str, str]
) -> dict[str, str]:
    """Fill in missing target names from the configured ``files`` mapping."""
    files: dict[str, str] = {}
    configured_paths: dict[str, str] | None = None

    for source_name, target_name in selected.items():
        if target_name is not None:
            files[source_name] = target_name
            continue

        if configured_paths is None:
            configured_paths = _collect_paths(configured)

        source_path = Path(source_name)
        matches = {
            source: target
            for source, target in configured_paths.items()
            if Path(source) == source_path or source_path in Path(source).parents
        }
        if not matches:
            raise ValueError(
                f"No target configured for {source_name!r}. Add it to 'files' in the "
                "configuration file or pass it as 'source:target'"
            )
        files.update(matches)

    return files


def load_config(path: Path | None, **defaults: Any) -> Config:
    raw_config = _read_config_file(path) if path else {}

    configured_files = raw_config.get("files", {})

    raw_config.update({k: v for k, v in defaults.items() if v is not None})

    def read(key: str, default: Any) -> Any:
        # fails for every key that is read but missing from 'SUPPORTED_KEYS', which
        # would otherwise be reported to users as unsupported
        if key not in SUPPORTED_KEYS:
            raise AssertionError(f"{key!r} is missing from SUPPORTED_KEYS")
        return raw_config.get(key, default)

    exclude = read("exclude", [])
    per_file_exclude = read("per_file_exclude", {})

    extra_replacements = read("add_replacements", {})
    per_file_extra_replacements = read("per_file_add_replacements", {})

    files = _collect_paths(_resolve_targets(read("files", {}), configured_files))

    return Config(
        files=files,
        extra_replacements={
            file: {**extra_replacements, **per_file_extra_replacements.get(file, {})}
            for file in itertools.chain(files, per_file_extra_replacements)
        },
        exclude={
            file: [*exclude, *per_file_exclude.get(file, [])]
            for file in itertools.chain(files, per_file_exclude)
        },
        add_editors_note=read("add_editors_note", False),
        transform_docstrings=read("transform_docstrings", False),
        cache=read("cache", True),
        check_only=read("check_only", False),
        force_regen=read("force_regen", False),
        infer_type_checking_imports=read("infer_type_checking_imports", True),
        ruff_fix=read("ruff_fix", False),
        ruff_format=read("ruff_format", False),
    )
