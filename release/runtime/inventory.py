"""Collect installed package and notice metadata from a local DIYRL Linux image."""

import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from urllib.parse import urlsplit


NOTICE_NAME = re.compile(r"^(license|licence|copying|copyright|notice|patents)([._-].*)?$", re.I)


def public_url(value):
    """Retain HTTP source pointers without user info, query parameters or fragments."""
    try:
        parts = urlsplit((value or "").strip())
    except ValueError:
        return None
    if parts.scheme in ("http", "https") and parts.hostname and parts.username is None:
        return parts._replace(query="", fragment="").geturl()
    return None


def notice(path, *, debian=False):
    try:
        content = path.read_bytes()
    except (FileNotFoundError, PermissionError, IsADirectoryError) as error:
        return {"path": str(path), "error": type(error).__name__}
    record = {"path": str(path), "sha256": hashlib.sha256(content).hexdigest()}
    if debian:
        text = content.decode("utf-8", errors="replace")
        record["license_fields"] = sorted(set(re.findall(r"^License:[ \t]*([^\r\n]+)", text, re.M)))
        source = re.search(r"^Source:[ \t]*(https?://\S+)", text, re.M)
        record["source_url"] = public_url(source[1]) if source else None
    return record


def python_notices(dist, files, declared):
    found = {}
    for file in files or ():
        in_license_dir = any(part.lower() in ("licenses", "licences") for part in file.parts[:-1])
        if in_license_dir or NOTICE_NAME.fullmatch(file.name):
            path = Path(dist.locate_file(file))
            found[path] = notice(path)

    # On CPython, PathDistribution knows its metadata directory even when RECORD
    # and SOURCES.txt are absent. Other providers can expose it through dist.files.
    metadata_dir = getattr(dist, "_path", None)
    if not isinstance(metadata_dir, Path):
        roots = {Path(dist.locate_file(file)).parent for file in files or ()
                 if file.name in ("METADATA", "PKG-INFO") and len(file.parts) >= 2
                 and file.parts[-2].endswith((".dist-info", ".egg-info"))}
        metadata_dir = roots.pop() if len(roots) == 1 else None

    declared_paths = [PurePosixPath(name) for name in declared]
    listed = set(files or ())
    unresolved = []
    for name, relative in zip(declared, declared_paths):
        paths = []
        if relative.parts and not relative.is_absolute() and ".." not in relative.parts:
            if metadata_dir is not None and metadata_dir.is_dir():
                # PEP 639 preserves the source-relative path. Older wheels could
                # keep it directly in .dist-info or flatten it to its basename.
                paths.extend((metadata_dir / "licenses" / relative, metadata_dir / relative))
                if sum(p.name == relative.name for p in declared_paths) == 1:
                    paths.append(metadata_dir / relative.name)
            if relative in listed:
                paths.append(Path(dist.locate_file(relative)))
        path = next((candidate for candidate in paths if candidate.is_file()), None)
        if path is not None:
            if path not in found:
                found[path] = notice(path)
            found[path].setdefault("declared_as", []).append(name)
            if "sha256" in found[path]:
                continue
        unresolved.append(name)
    return sorted(found.values(), key=lambda n: n["path"]), unresolved


def python_package(dist):
    info = dist.metadata
    urls = [("Home-page", info.get("Home-page")), ("Download-URL", info.get("Download-URL"))]
    for project in info.get_all("Project-URL", []):
        label, _, url = project.partition(",")
        urls.append((label.strip(), url))
    origin = json.loads(dist.read_text("direct_url.json") or "{}")
    urls.append(("Installed from", origin.get("url")))
    links = {(label, clean) for label, url in urls if (clean := public_url(url))}
    files = dist.files
    declared = sorted(set(info.get_all("License-File", [])))
    notices, unresolved = python_notices(dist, files, declared)
    return {
        "name": info.get("Name"),
        "version": info.get("Version"),
        "install_root": str(dist.locate_file("")),
        "license_expression": info.get("License-Expression"),
        "license": info.get("License"),
        "license_classifiers": sorted(c for c in info.get_all("Classifier", []) if c.startswith("License ::")),
        "declared_license_files": declared,
        "unresolved_declared_license_files": unresolved,
        "file_list_available": files is not None,
        "notice_files": notices,
        "project_urls": sorted(links),
        "vcs_commit": origin.get("vcs_info", {}).get("commit_id"),
        "archive_hashes": origin.get("archive_info", {}).get("hashes", {}),
    }


def debian_packages():
    fields = ("db:Status-Status", "Package", "Version", "Architecture", "source:Package", "source:Version", "Homepage")
    fmt = "\\t".join("${" + field + "}" for field in fields) + "\\n"
    listing = subprocess.check_output(["dpkg-query", "-W", "--showformat", fmt], text=True)
    packages = []
    for line in listing.splitlines():
        status, name, version, arch, source, source_version, homepage = line.split("\t")
        if status == "installed":
            packages.append({
                "name": name, "version": version, "architecture": arch,
                "source_package": source, "source_version": source_version, "homepage": public_url(homepage),
                "copyright": notice(Path("/usr/share/doc") / name / "copyright", debian=True),
            })
    return sorted(packages, key=lambda package: (package["name"], package["architecture"]))


def installed_packages():
    packages = [python_package(dist) for dist in metadata.distributions()]
    return {
        "python_version": sys.version.split()[0],
        "python_packages": sorted(packages, key=lambda p: (p["name"] or "", p["version"] or "", p["install_root"])),
        "debian_packages": debian_packages(),
    }


def image_packages(image):
    template = '{"config":{{json .Id}},"os":{{json .Os}},"architecture":{{json .Architecture}},"refs":{{json .RepoDigests}}}'
    details = json.loads(subprocess.check_output(["docker", "image", "inspect", "--format", template, image]))
    details["registry_digests"] = sorted({ref.rsplit("@", 1)[-1] for ref in details.pop("refs") or []})
    command = [
        "docker", "run", "--rm", "--pull=never", "--network=none", "--read-only",
        "--user", "1000:1000", "-e", "HOME=/tmp", "-e", "NVIDIA_VISIBLE_DEVICES=void",
        "-i", "--entrypoint", "python3", details["config"], "-B", "-", "--installed",
    ]
    with Path(__file__).open("rb") as script:
        packages = json.loads(subprocess.check_output(command, stdin=script))
    return {"image": details, **packages}


if __name__ == "__main__":
    if sys.argv[1:] == ["--installed"]:
        result = installed_packages()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("image", help="Locally available Docker image name, ID or registry digest")
        result = image_packages(parser.parse_args().image)
    print(json.dumps(result, indent=2))
