#!/usr/bin/env python3
"""Verify daily-infra textbook wiki structure, indexes, links, SHA256SUMS, and optional tests."""

from __future__ import annotations

import argparse
import hashlib
import os
import posixpath
import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CHAPTER_DIR_RE = re.compile(r"^(\d{2})-[a-z0-9-]+$")
SECTION_DIR_RE = re.compile(r"^(\d{2})-[a-z0-9-]+$")
FRONTMATTER_RE = re.compile(r"^---[ \t]*\n(.*?)\n---[ \t]*(?:\n|$)", re.DOTALL)
FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
FENCE_CLOSE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})[ \t]*$")
INLINE_CODE_RE = re.compile(r"(`+)(?:(?!\1).)*?\1")
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+(?:\"[^\"]*\"|'[^']*'))?\)")
SHA256_LINE_RE = re.compile(r"^([0-9a-fA-F]{64}) [ *](.+)$")
ALLOWED_CHAPTER_STATUSES = frozenset({"active", "planned", "completed"})
EXCLUDED_VENDORED_SEGMENTS = ("/evidence/upstream/", "/evidence/runtime-source/")
MIN_QUOTED_LEN = 2


@dataclass(frozen=True)
class LocalLink:
    """A parsed local Markdown link and its repository-relative resolution."""

    raw_target: str
    path_part: str
    resolved: Path | None
    error: str | None = None


@dataclass(frozen=True)
class StructureCheckResult:
    """Outcome of chapter, section, frontmatter, and index consistency checks."""

    errors: tuple[str, ...]
    published_sections: tuple[Path, ...]
    chapters: int


@dataclass(frozen=True)
class LinkCheckResult:
    """Outcome of local Markdown link verification."""

    errors: tuple[str, ...]
    markdown_files: int
    local_links: int


@dataclass(frozen=True)
class ChecksumCheckResult:
    """Outcome of SHA256SUMS manifest verification."""

    errors: tuple[str, ...]
    manifests: int
    entries: int


@dataclass(frozen=True)
class TestRunResult:
    """Outcome of optional per-section unit test execution."""

    errors: tuple[str, ...]
    suites_run: int


@dataclass(frozen=True)
class _IndexContext:
    """Shared index and changelog link targets for structure verification."""

    repo_root: Path
    index_targets: frozenset[Path]
    changelog_targets: frozenset[Path]


@dataclass(frozen=True)
class _ChapterContext:
    """Shared metadata and link targets for sections within one chapter."""

    ch_dir: Path
    ch_num: str
    ch_targets: frozenset[Path]
    seen_sec_nums: set[str]


def _read_text_safe(path: Path, repo_root: Path, errors: list[str]) -> str | None:
    """Read a UTF-8 text file or record a verification error on I/O or decode failure."""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        errors.append(f"Failed to read {path.relative_to(repo_root).as_posix()}: {exc}")
        return None


def _parse_non_negative_int(raw: str) -> int | None:
    """Parse an ASCII non-negative integer string, returning None if invalid."""
    if not raw or not raw.isascii() or not raw.isdigit():
        return None
    return int(raw)


def _exists_case_sensitive(path: Path, stop_at: Path) -> bool:
    """Verify a resolved path exists with exact filename casing on case-insensitive filesystems."""
    if not path.exists():
        return False
    try:
        rel_parts = path.relative_to(stop_at).parts
    except ValueError:
        return False
    cur = stop_at
    for part in rel_parts:
        try:
            entries = {entry.name for entry in cur.iterdir()}
        except OSError:
            return False
        if part not in entries:
            return False
        cur = cur / part
    return True


def parse_frontmatter_text(text: str) -> dict[str, str]:
    """Parse simple top-level key-value pairs from a Markdown YAML frontmatter block."""
    match = FRONTMATTER_RE.match(text)
    if not match:
        return {}
    data: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if not line.strip() or line.startswith("#") or line[:1].isspace() or ":" not in line:
            continue
        key, value = line.split(":", 1)
        val = value.strip()
        if len(val) >= MIN_QUOTED_LEN and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        data[key.strip()] = val
    return data


def _resolve_link(raw: str, rel_dir: str, root_resolved: Path) -> LocalLink | None:
    """Resolve one Markdown target relative to rel_dir, or return None for external/anchor links."""
    if raw.startswith(("http://", "https://", "mailto:", "#")):
        return None
    path_part = raw.split("#", 1)[0].split("?", 1)[0]
    if not path_part:
        return None
    if path_part.startswith("/"):
        return LocalLink(raw, path_part, None, "root-relative link not allowed")
    joined = posixpath.normpath(posixpath.join(rel_dir, path_part))
    candidate = (root_resolved / joined).resolve()
    if not candidate.is_relative_to(root_resolved):
        return LocalLink(raw, path_part, None, "link escapes repository root")
    return LocalLink(raw, path_part, candidate)


def extract_local_links(md_path: Path, text: str, repo_root: Path) -> list[LocalLink]:
    """Extract local Markdown links outside fenced and inline code spans."""
    results: list[LocalLink] = []
    fence_marker = ""
    root_resolved = repo_root.resolve()
    rel_dir = md_path.resolve().relative_to(root_resolved).parent.as_posix()
    rel_dir = "" if rel_dir == "." else rel_dir

    for line in text.splitlines():
        if not fence_marker:
            m_open = FENCE_OPEN_RE.match(line)
            if m_open and (m_open.group(1)[0] != "`" or "`" not in m_open.group(2)):
                fence_marker = m_open.group(1)
                continue
        else:
            m_close = FENCE_CLOSE_RE.match(line)
            if m_close:
                close_marker = m_close.group(1)
                if close_marker[0] == fence_marker[0] and len(close_marker) >= len(fence_marker):
                    fence_marker = ""
            continue

        sanitized = INLINE_CODE_RE.sub("", line)
        for match in LINK_RE.finditer(sanitized):
            parsed = _resolve_link(match.group(1), rel_dir, root_resolved)
            if parsed is not None:
                results.append(parsed)
    return results


def _collect_resolved_targets(md_path: Path, repo_root: Path, errors: list[str]) -> frozenset[Path]:
    """Collect valid resolved local link targets from a Markdown file."""
    text = _read_text_safe(md_path, repo_root, errors)
    if text is None:
        return frozenset()
    return frozenset(
        link.resolved
        for link in extract_local_links(md_path, text, repo_root)
        if link.resolved is not None
    )


def _verify_section_frontmatter(
    sec_text: str,
    readme_rel: str,
    ch_ctx: _ChapterContext,
    sec_num: str,
    errors: list[str],
) -> None:
    """Validate YAML frontmatter fields and navigation marker for one section README."""
    sec_fm = parse_frontmatter_text(sec_text)
    expected_id = f"{ch_ctx.ch_num}.{sec_num}"

    for key in ("title", "date", "status", "chapter", "section", "article_id"):
        if not sec_fm.get(key):
            errors.append(f"{readme_rel}: missing or empty frontmatter key '{key}'")

    expected_pairs = (
        ("status", "published"),
        ("chapter", ch_ctx.ch_dir.name),
        ("section", sec_num),
        ("article_id", expected_id),
    )
    for key, expected in expected_pairs:
        if sec_fm.get(key) != expected:
            errors.append(f"{readme_rel}: {key}={sec_fm.get(key)!r} != {expected!r}")

    if "<!-- textbook-nav -->" not in sec_text:
        errors.append(f"{readme_rel}: missing textbook-nav breadcrumb")


def _verify_section(
    sec_dir: Path,
    ch_ctx: _ChapterContext,
    idx_ctx: _IndexContext,
    errors: list[str],
) -> bool:
    """Validate a single published section directory and its index cross-references."""
    sec_rel = sec_dir.relative_to(idx_ctx.repo_root).as_posix()
    sec_match = SECTION_DIR_RE.match(sec_dir.name)
    if not sec_match:
        errors.append(f"Unexpected directory under chapter: {sec_rel}")
        return False

    sec_num = sec_match.group(1)
    if sec_num in ch_ctx.seen_sec_nums:
        errors.append(f"Duplicate section prefix '{sec_num}' in {ch_ctx.ch_dir.name}: {sec_rel}")
    ch_ctx.seen_sec_nums.add(sec_num)

    for req_name in ("README.md", "references.md", "review.md"):
        if not (sec_dir / req_name).is_file():
            errors.append(f"Missing {req_name} in {sec_rel}")

    sec_readme = sec_dir / "README.md"
    if not sec_readme.is_file():
        return False

    sec_text = _read_text_safe(sec_readme, idx_ctx.repo_root, errors)
    if sec_text is None:
        return False

    readme_rel = sec_readme.relative_to(idx_ctx.repo_root).as_posix()
    _verify_section_frontmatter(sec_text, readme_rel, ch_ctx, sec_num, errors)

    resolved_readme = sec_readme.resolve()
    target_checks = (
        (ch_ctx.ch_targets, "chapter README"),
        (idx_ctx.index_targets, "wiki/index.md"),
        (idx_ctx.changelog_targets, "wiki/changelog.md"),
    )
    for targets, label in target_checks:
        if resolved_readme not in targets:
            errors.append(f"Section not linked from {label}: {readme_rel}")
    return True


def _verify_chapter_frontmatter(
    ch_fm: dict[str, str],
    ch_name: str,
    readme_rel: str,
    published_count: int,
    errors: list[str],
) -> None:
    """Validate required fields, status, and section counts in a chapter README."""
    for key in ("chapter", "title", "status", "published_sections", "planned_sections"):
        if not ch_fm.get(key):
            errors.append(f"{readme_rel}: missing or empty frontmatter key '{key}'")
    if ch_fm.get("chapter") != ch_name:
        errors.append(f"{readme_rel}: chapter={ch_fm.get('chapter')!r} != {ch_name!r}")
    if ch_fm.get("status") not in ALLOWED_CHAPTER_STATUSES:
        errors.append(f"{readme_rel}: invalid status={ch_fm.get('status')!r}")

    declared_pub = _parse_non_negative_int(ch_fm.get("published_sections", ""))
    if declared_pub is None:
        errors.append(
            f"{readme_rel}: published_sections={ch_fm.get('published_sections')!r} "
            "is not a non-negative integer"
        )
    elif declared_pub != published_count:
        errors.append(
            f"{readme_rel}: published_sections={declared_pub} != actual {published_count}"
        )

    if _parse_non_negative_int(ch_fm.get("planned_sections", "")) is None:
        errors.append(
            f"{readme_rel}: planned_sections={ch_fm.get('planned_sections')!r} "
            "is not a non-negative integer"
        )


def _verify_chapter(
    ch_dir: Path,
    ch_num: str,
    idx_ctx: _IndexContext,
    errors: list[str],
) -> list[Path]:
    """Validate a chapter overview and all published sections within it."""
    ch_readme = ch_dir / "README.md"
    readme_rel = ch_readme.relative_to(idx_ctx.repo_root).as_posix()
    if not ch_readme.is_file():
        errors.append(f"Missing chapter overview: {readme_rel}")
        return []

    ch_text = _read_text_safe(ch_readme, idx_ctx.repo_root, errors)
    if ch_text is None:
        return []

    if ch_readme.resolve() not in idx_ctx.index_targets:
        errors.append(f"Chapter overview not linked from wiki/index.md: {readme_rel}")

    ch_targets = frozenset(
        link.resolved
        for link in extract_local_links(ch_readme, ch_text, idx_ctx.repo_root)
        if link.resolved is not None
    )
    ch_ctx = _ChapterContext(ch_dir, ch_num, ch_targets, set())
    published = [
        sec_dir
        for sec_dir in sorted(p for p in ch_dir.iterdir() if p.is_dir())
        if _verify_section(sec_dir, ch_ctx, idx_ctx, errors)
    ]
    _verify_chapter_frontmatter(
        parse_frontmatter_text(ch_text),
        ch_dir.name,
        readme_rel,
        len(published),
        errors,
    )
    return published


def verify_structure_and_indexes(repo_root: Path = REPO_ROOT) -> StructureCheckResult:
    """Verify wiki chapters, published sections, frontmatter, and index/changelog consistency."""
    errors: list[str] = []
    wiki_dir = repo_root / "wiki"
    index_md = wiki_dir / "index.md"
    changelog_md = wiki_dir / "changelog.md"

    for required in (index_md, changelog_md):
        if not required.is_file():
            errors.append(
                f"Missing required wiki file: {required.relative_to(repo_root).as_posix()}"
            )

    if errors:
        return StructureCheckResult(tuple(errors), (), 0)

    idx_ctx = _IndexContext(
        repo_root=repo_root,
        index_targets=_collect_resolved_targets(index_md, repo_root, errors),
        changelog_targets=_collect_resolved_targets(changelog_md, repo_root, errors),
    )

    published_sections: list[Path] = []
    seen_ch_nums: set[str] = set()
    chapter_count = 0

    for ch_dir in sorted(p for p in wiki_dir.iterdir() if p.is_dir()):
        ch_match = CHAPTER_DIR_RE.match(ch_dir.name)
        if not ch_match:
            ch_rel = ch_dir.relative_to(repo_root).as_posix()
            errors.append(f"Unexpected directory under wiki/: {ch_rel}")
            continue
        ch_num = ch_match.group(1)
        if ch_num in seen_ch_nums:
            ch_rel = ch_dir.relative_to(repo_root).as_posix()
            errors.append(f"Duplicate chapter prefix '{ch_num}': {ch_rel}")
        seen_ch_nums.add(ch_num)
        chapter_count += 1
        published_sections.extend(_verify_chapter(ch_dir, ch_num, idx_ctx, errors))

    return StructureCheckResult(tuple(errors), tuple(published_sections), chapter_count)


def _collect_authored_markdown(repo_root: Path) -> list[Path]:
    """Return all non-vendored authored Markdown files across the repository."""
    md_files = [
        repo_root / name
        for name in ("README.md", "ROADMAP.md", "AGENTS.md")
        if (repo_root / name).is_file()
    ]
    for folder in ("docs", "wiki", "knowledge", "skills"):
        base = repo_root / folder
        if not base.is_dir():
            continue
        for md in sorted(base.rglob("*.md")):
            rel = md.relative_to(repo_root).as_posix()
            if md.is_file() and not any(seg in rel for seg in EXCLUDED_VENDORED_SEGMENTS):
                md_files.append(md)
    return md_files


def verify_all_links(repo_root: Path = REPO_ROOT) -> LinkCheckResult:
    """Verify all local Markdown links across authored repository documents."""
    errors: list[str] = []
    root_resolved = repo_root.resolve()
    md_files = _collect_authored_markdown(repo_root)

    link_count = 0
    for md in md_files:
        md_rel = md.relative_to(repo_root).as_posix()
        text = _read_text_safe(md, repo_root, errors)
        if text is None:
            continue
        for link in extract_local_links(md, text, repo_root):
            link_count += 1
            if link.error is not None or link.resolved is None:
                errors.append(f"Invalid link in {md_rel}: ({link.raw_target}) — {link.error}")
            elif not _exists_case_sensitive(link.resolved, root_resolved):
                target_rel = link.resolved.relative_to(root_resolved).as_posix()
                errors.append(f"Broken link in {md_rel}: ({link.raw_target}) -> {target_rel}")

    return LinkCheckResult(tuple(errors), len(md_files), link_count)


def _hash_file_sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file using chunked reads."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _verify_manifest_entry(
    expected_hash: str,
    rel_path: str,
    art_dir: Path,
    manifest_rel: str,
    errors: list[str],
) -> None:
    """Verify containment, existence, and SHA-256 digest for one manifest entry."""
    entry_rel = Path(rel_path)
    if entry_rel.is_absolute() or ".." in entry_rel.parts:
        errors.append(f"SHA256SUMS invalid path: {manifest_rel} -> {rel_path}")
        return

    art_root = art_dir.resolve()
    target = (art_dir / entry_rel).resolve()
    if not target.is_relative_to(art_root):
        errors.append(f"SHA256SUMS path escapes article dir: {manifest_rel} -> {rel_path}")
        return
    if not target.is_file():
        errors.append(f"SHA256SUMS missing or non-file target: {manifest_rel} -> {rel_path}")
        return

    try:
        actual_hash = _hash_file_sha256(target)
    except OSError as exc:
        errors.append(f"SHA256SUMS read error ({manifest_rel} -> {rel_path}): {exc}")
        return
    if actual_hash != expected_hash:
        errors.append(f"SHA256SUMS mismatch: {manifest_rel} -> {rel_path}")


def _verify_manifest(manifest: Path, repo_root: Path, errors: list[str]) -> int:
    """Verify every file entry in one SHA256SUMS manifest and return entries checked."""
    manifest_rel = manifest.relative_to(repo_root).as_posix()
    text = _read_text_safe(manifest, repo_root, errors)
    if text is None:
        return 0

    parent = manifest.parent
    art_dir = parent.parent if parent.name == "evidence" else parent
    entries_checked = 0

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = SHA256_LINE_RE.fullmatch(stripped)
        if not match:
            errors.append(f"Malformed SHA256SUMS line in {manifest_rel}: {line!r}")
            continue
        entries_checked += 1
        _verify_manifest_entry(
            match.group(1).lower(),
            match.group(2),
            art_dir,
            manifest_rel,
            errors,
        )

    return entries_checked


def verify_sha256sums(repo_root: Path = REPO_ROOT) -> ChecksumCheckResult:
    """Verify all non-vendored SHA256SUMS manifests inside wiki/ and knowledge/."""
    errors: list[str] = []
    manifests: list[Path] = []
    for folder in ("wiki", "knowledge"):
        base = repo_root / folder
        if not base.is_dir():
            continue
        for manifest in sorted(base.rglob("SHA256SUMS")):
            if not manifest.is_file():
                continue
            manifest_posix = manifest.relative_to(repo_root).as_posix()
            if not any(seg in manifest_posix for seg in EXCLUDED_VENDORED_SEGMENTS):
                manifests.append(manifest)

    checked_entries = sum(_verify_manifest(m, repo_root, errors) for m in manifests)
    return ChecksumCheckResult(tuple(errors), len(manifests), checked_entries)


def run_section_tests(
    sections: Sequence[Path],
    python_bin: str,
    repo_root: Path = REPO_ROOT,
    timeout_seconds: int = 120,
) -> TestRunResult:
    """Run each published section's unittest suite in an isolated subprocess."""
    errors: list[str] = []
    suites_run = 0
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    for sec_dir in sections:
        code_dir = sec_dir / "code"
        if not code_dir.is_dir() or not any(code_dir.glob("test_*.py")):
            continue

        suites_run += 1
        rel_code = code_dir.relative_to(repo_root).as_posix()
        try:
            proc = subprocess.run(  # noqa: S603
                [python_bin, "-m", "unittest", "discover", "-s", str(code_dir), "-p", "test_*.py"],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except OSError as exc:
            errors.append(f"Failed to invoke Python interpreter {python_bin!r}: {exc}")
            break
        except subprocess.TimeoutExpired:
            errors.append(f"Tests timed out after {timeout_seconds}s in {rel_code}")
            continue

        combined = "\n".join(part for part in (proc.stdout.strip(), proc.stderr.strip()) if part)
        if proc.returncode != 0:
            errors.append(f"Tests failed in {rel_code} (exit {proc.returncode}):\n{combined}")
        elif "Ran 0 tests" in proc.stderr:
            errors.append(f"No tests discovered in {rel_code} (Ran 0 tests)")

    return TestRunResult(tuple(errors), suites_run)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for verifying daily-infra repository integrity."""
    parser = argparse.ArgumentParser(description="Verify daily-infra textbook wiki integrity.")
    parser.add_argument(
        "--run-tests",
        action="store_true",
        help="Run unittest suites in every published section.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter for --run-tests.",
    )
    parser.add_argument(
        "--test-timeout",
        type=int,
        default=120,
        help="Per-section test timeout in seconds (default: 120).",
    )
    args = parser.parse_args(argv)
    if args.test_timeout <= 0:
        parser.error("--test-timeout must be a positive integer")

    struct_res = verify_structure_and_indexes(REPO_ROOT)
    link_res = verify_all_links(REPO_ROOT)
    sha_res = verify_sha256sums(REPO_ROOT)
    all_errors: list[str] = [*struct_res.errors, *link_res.errors, *sha_res.errors]

    test_res: TestRunResult | None = None
    if args.run_tests:
        test_res = run_section_tests(
            struct_res.published_sections,
            args.python,
            REPO_ROOT,
            timeout_seconds=args.test_timeout,
        )
        all_errors.extend(test_res.errors)

    print(
        f"Chapters: {struct_res.chapters} | "
        f"Published sections: {len(struct_res.published_sections)} | "
        f"Markdown files checked: {link_res.markdown_files} ({link_res.local_links} local links) | "
        f"SHA256SUMS manifests: {sha_res.manifests} ({sha_res.entries} files)"
    )
    if test_res is not None:
        print(f"Section test suites executed: {test_res.suites_run} (python={args.python})")

    if all_errors:
        print(f"\nFAILED with {len(all_errors)} error(s):", file=sys.stderr)
        for err in all_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("PASSED: all structure, index, link, and checksum checks succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
