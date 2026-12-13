import hashlib
from importlib.metadata import Distribution
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from release.runtime.inventory import python_package


class RuntimeInventoryTest(unittest.TestCase):
    def test_declared_notices_with_and_without_an_installed_file_list(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            metadata_dir = root / "example-1.0.dist-info"
            nested = metadata_dir / "licenses" / "legal" / "vendor" / "terms.dat"
            nested.parent.mkdir(parents=True)
            nested.write_bytes(b"vendor terms\r\n")
            legacy = metadata_dir / "LICENSES.txt"
            legacy.write_bytes(b"older wheel notice\n")
            (root / "sibling.txt").write_text("belongs to a different package")
            metadata = metadata_dir / "METADATA"
            metadata.write_text("Metadata-Version: 2.4\nName: example\nVersion: 1.0\n"
                                "License-File: LICENSES.txt\nLicense-File: legal/vendor/terms.dat\n"
                                "License-File: missing.txt\nLicense-File: ../sibling.txt\n")
            for with_record in (False, True):
                with self.subTest(with_record=with_record):
                    if with_record:
                        (metadata_dir / "RECORD").write_text(
                            "".join(f"{path.relative_to(root)},,\n" for path in (metadata, nested, legacy)))
                    result = python_package(Distribution.at(metadata_dir))
                    self.assertEqual(result["file_list_available"], with_record)
                    self.assertEqual(result["unresolved_declared_license_files"], ["../sibling.txt", "missing.txt"])
                    self.assertEqual({tuple(n["declared_as"]): n["sha256"] for n in result["notice_files"]},
                                     {("LICENSES.txt",): hashlib.sha256(legacy.read_bytes()).hexdigest(),
                                      ("legal/vendor/terms.dat",): hashlib.sha256(nested.read_bytes()).hexdigest()})
