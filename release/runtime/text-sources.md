# Sources for the trainer’s text environments

Inside the trainer image, `/usr/share/doc/diyrl-trainer/sources/` contains the two PyPI source distributions used to compile the native libraries. Their SHA-256 digests come from the trainer’s package lock. The accompanying `notices/` directory preserves the upstream license texts and file-specific notices.

| Installed library | Contents of its source archive |
| --- | --- |
| `fast_downward/libdownward.so` | Fast Downward for TextWorld 20.6.4 includes the TextWorld fork’s Python interface, C++ planner, CMake files, and `build.py`. Its README lists contributors and identifies the GPLv3-or-later code. The `ext/` headers carry individual terms. Two other headers contain their Boost Software License notices. Ubuntu supplies the full CC0 text for `optional.hh` at `/usr/share/common-licenses/CC0-1.0`. |
| `jericho/libfrotz.so` | Jericho 3.3.1 includes the Python interface, modified Frotz 2.45pre sources, game handlers, and `frotz/Makefile`. Jericho declares GPLv2 or later. The archive includes Frotz’s COPYING file, author list, and the notice for code derived from the RSA Data Security, Inc. MD5 Message-Digest Algorithm. |

To build both wheels offline inside a writable working directory using the trainer's installed compiler, CMake, Make, Python and setuptools, run the following commands. Jericho’s installer cleans the object files in its upstream archive before it builds the shared library. Fast Downward’s installer invokes `python build.py --library`.

```sh
sources=/usr/share/doc/diyrl-trainer/sources
(cd "$sources" && sha256sum --check SHA256SUMS)
out=$(mktemp -d)
MAKEFLAGS=-l4 PIP_CONSTRAINT= python3 -m pip wheel --no-index --no-deps \
  --no-build-isolation --no-cache-dir --wheel-dir "$out" "$sources"/*.tar.gz
```

TextWorld 1.7.0 also includes a modified Inform 7 6M62 `Actions.i6t` template by Graham Nelson and browser assets from Bootstrap 4.0.0, jQuery 3.5.0 with Sizzle, and D3 5.4.0. Their license texts are under `notices/textworld/`. The trainer uses TextWorld’s PDDL environment and skips the Inform compiler download. TextWorld’s template records its change to action tracing in its first lines. [Original Inform template](https://github.com/ganelson/inform/blob/5c7ba42b74db69b93b1290453c65189fa60cfc67/retrospective/6M62/Internal/I6T/Actions.i6t) · [TextWorld 1.7.0 source](https://pypi.org/project/textworld/1.7.0/#files)

Bootstrap's Reboot styles incorporate Normalize.css 5.0.0, and its custom form controls embed Open Iconic artwork. Their separate MIT notices credit Nicolas Gallagher and Jonathan Neal for Normalize.css and Waybury for the icons. [Bootstrap's Normalize.css update](https://github.com/twbs/bootstrap/commit/0f391965cd30a9ffedc0e9e799508e2f9f1efd9c) · [Bootstrap's Reboot port](https://github.com/twbs/bootstrap/commit/4fa7749442ea7ab609d1c8c25dc4ba750194e542) · [Embedded icon attribution](https://github.com/twbs/bootstrap/blob/8a628b943cf31ca0a002c08af661a95772480225/scss/_custom-forms.scss#L1-L3)

The D3 bundle contains 31 D3 modules with 14 distinct license texts. Each distinct text is included in `notices/textworld/`. The module-specific texts retain credits for Robert Penner, Charles Karney, the ColorBrewer authors, and Raymond Hill. Three groups share byte-identical notices. The remaining modules' filenames give their package name and version. [D3 5.4.0 dependency lock](https://github.com/d3/d3/blob/e28f0f2ce859e4d0960cb193fc3aa6f2a863b3c9/yarn.lock)

| Notice file | D3 modules covered |
| --- | --- |
| `d3-array-1.2.1.txt` | array, axis, brush, chord, color, dispatch, drag, force, hierarchy, interpolate, polygon, quadtree, random, time, timer, zoom |
| `d3-format-1.3.0.txt` | format, scale, shape |
| `d3-5.4.0.txt` | D3 itself and time-format |
