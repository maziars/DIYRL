"""Install the source archives and notices for the trainer's text environments."""

import hashlib
import io
from pathlib import Path
import re
import sys
import tarfile
from urllib.request import urlopen


# The archive version and digest come from the same lock used to compile it.
SOURCE_NOTICES = {
    "fast-downward-textworld": (
        "LICENSE.md",
        "README.md",
        "src/search/ext/optional.hh",
        "src/search/ext/tree.hh",
        "src/search/ext/tree_util.hh",
        "src/search/options/any.h",
        "src/search/algorithms/dynamic_bitset.h",
    ),
    "jericho": (
        "LICENSE",
        "frotz/COPYING",
        "frotz/AUTHORS",
        "frotz/src/interface/md5.c",
        "frotz/src/test/README",
    ),
}

# TextWorld 1.7.0 includes a modified Inform source template and copies of
# these browser libraries. The trainer skips the separate compiler download.
TEXTWORLD_NOTICES = {
    "Inform-6M62": (
        "ganelson/inform/5c7ba42b74db69b93b1290453c65189fa60cfc67/LICENSE",
        "c2a7ff448e62f0e7f47bfeb1c057bbc01870ef68d702417ff4df0dcbd49c68fe",
    ),
    "d3-5.4.0": (
        "d3/d3/e28f0f2ce859e4d0960cb193fc3aa6f2a863b3c9/LICENSE",
        "7a3cb0e5055874e67db9aa2d5fe26de23204fa994ffbad198901ffe9c812a717",
    ),
    # One representative per distinct module license in D3 5.4.0's yarn.lock.
    # The D3 root covers time-format. See text-sources.md for shared copies.
    "d3-array-1.2.1": (
        "d3/d3-array/544033c59e21b12579af7344a1cecd6d56131a2a/LICENSE",
        "e1211892da0b0e0585b7aebe8f98c1274fba15bafe47fa1f4ee8a7a502c06304",
    ),
    "d3-collection-1.0.4": (
        "d3/d3-collection/1eff7233bac174045331d275e7e0cb793dfdaa0d/LICENSE",
        "c88423cbec18e11f2673dee760013af559a28c42704fb5471db146e5f954a476",
    ),
    "d3-contour-1.2.0": (
        "d3/d3-contour/39475895c5bda9dceaad98589dab0d5f220659c2/LICENSE",
        "5f5dcce265668080a60fbdc513f6f8ef21466780bcaa331e64ee39df19e63b30",
    ),
    "d3-dsv-1.0.8": (
        "d3/d3-dsv/19d97154c3e14024f6b25baa52f2b8893275bca2/LICENSE",
        "8b5304265ccedbd17567aa14a0dc6b9bf4013fee44964c46aa54fdf8527d6a68",
    ),
    "d3-ease-1.0.3": (
        "d3/d3-ease/f1e8d630b58f5b935b7995f0c417de257b08be52/LICENSE",
        "95422db6b84411dff1cca5a81dc9ad905f15a2a88d67cb5cedae03e06ac67692",
    ),
    "d3-fetch-1.1.0": (
        "d3/d3-fetch/daaae6193919c21b999f5daa89a0223681c19463/LICENSE",
        "22310b291b6f7753e21519a69ef79bd3bd926e75f46ecde0e6356d289320b540",
    ),
    "d3-format-1.3.0": (
        "d3/d3-format/22e7e1f61b5cb8b5f354b313ad3e48fbfee82484/LICENSE",
        "7eea8533ea92bd8c32a901e89ecb0305890905bb12711449565ddff96891146d",
    ),
    "d3-geo-1.10.0": (
        "d3/d3-geo/986d3cea7f5a34384b98b747a296f63d32545f23/LICENSE",
        "c3c9d41a75b64963748657932167ec4c56404b8fd557d4f89c9eeda6e2fdf39a",
    ),
    "d3-path-1.0.5": (
        "d3/d3-path/1c1b7927faa4948f91fff8bd7ee81edfaa330d73/LICENSE",
        "b8265327ab678f554800e71188b1cc6b1ff57522e292d2b1c0be66f27cf328b6",
    ),
    "d3-scale-chromatic-1.3.0": (
        "d3/d3-scale-chromatic/0509754c886eaa87fcabc0a46a96b3daf92586c7/LICENSE",
        "8f7fc4524f60ae454b2666562baf5d2d68632a04adeb2c7bbaca610bb3405f97",
    ),
    "d3-selection-1.3.0": (
        "d3/d3-selection/62c4f160bbba9f0cce3ec883c3b2555352706b16/LICENSE",
        "445132cb6ec3ee5595cc57b758f7446d539d4d125e3996a7c33b7ec648865f67",
    ),
    "d3-transition-1.1.1": (
        "d3/d3-transition/f09357690900a61e77fec5c86af5c03d1196ce9a/LICENSE",
        "83e9ff7a68b7a8433c013d736f5598076f813afb28433dbecdda64fdf51f1727",
    ),
    "d3-voronoi-1.1.2": (
        "d3/d3-voronoi/c59798a02fb2fd8e1dd37461a1ee1bfef44499bf/LICENSE",
        "ad6cf57648385d6c40a29f73c55e42922dd793823df5ea265ccd834873bf09b9",
    ),
    "jQuery-3.5.0": (
        "jquery/jquery/7a0a850f3d41c0412609c1d32b1e602d4afe2f4e/LICENSE.txt",
        "1ff603118efdb313799567cb4a408594954384f40843ca6f29c596f5b1f8907d",
    ),
    "jQuery-3.5.0-Sizzle": (
        "jquery/jquery/7a0a850f3d41c0412609c1d32b1e602d4afe2f4e/external/sizzle/LICENSE.txt",
        "a078a8f80016416042c2e5f04dbb7f499f0f6deebb086511f3a3b72633a2d761",
    ),
    "Bootstrap-4.0.0": (
        "twbs/bootstrap/8a628b943cf31ca0a002c08af661a95772480225/LICENSE",
        "7bdab4494c73e3d7271a70d395947a9eb2a68f08d98740fc2308843e319298f9",
    ),
    "Normalize.css-5.0.0": (
        "necolas/normalize.css/f06565fe8e0e1ad1b88f2732719e28ed97bde40f/LICENSE.md",
        "89a9a9ace8be9e79bdc962823479bf980e4a14777ebe51b37e669f658e6f25ef",
    ),
    "Open-Iconic-icons": (
        "iconic/open-iconic/1d1e8885c5031874b32f4e480e371ce2b1c24144/ICON-LICENSE",
        "b3f22ce84cba8df34011f5d420ec87ad75d7f91700f21cdc8589ee388594325e",
    ),
}


def fetch(url, digest):
    with urlopen(url, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {url}")
    return data


def install(root, lock):
    sources = root / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    checksums = []
    for name, members in SOURCE_NOTICES.items():
        pins = re.findall(rf"^{name}==(\S+)\s+--hash=sha256:([0-9a-f]{{64}})$", lock, re.MULTILINE)
        if len(pins) != 1:
            raise ValueError(f"Expected one locked source archive for {name}")
        version, digest = pins[0]
        prefix = f"{name.replace('-', '_')}-{version}"
        filename = f"{prefix}.tar.gz"
        url = f"https://files.pythonhosted.org/packages/source/{name[0]}/{name}/{filename}"
        data = fetch(url, digest)
        (sources / filename).write_bytes(data)
        checksums.append(f"{digest}  {filename}\n")
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            for member in members:
                destination = root / "notices" / name / member
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(f"{prefix}/{member}") as source:
                    destination.write_bytes(source.read())
    (sources / "SHA256SUMS").write_text("".join(checksums), encoding="ascii")
    notices = root / "notices" / "textworld"
    notices.mkdir(parents=True, exist_ok=True)
    for name, (path, digest) in TEXTWORLD_NOTICES.items():
        (notices / f"{name}.txt").write_bytes(fetch(f"https://raw.githubusercontent.com/{path}", digest))


if __name__ == "__main__":
    install(Path(sys.argv[1]), Path(sys.argv[2]).read_text(encoding="utf-8"))
