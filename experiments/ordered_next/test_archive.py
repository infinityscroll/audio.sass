"""The archive is separate from any fresh run. Do not execute GPU code."""
from pathlib import Path
import shutil
import tempfile
import unittest

from experiments.ordered_next import verify


class ArchivedStudy(unittest.TestCase):
    def test_change_or_extra_file(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / 'copy'
            shutil.copytree(verify.ARCHIVE, root)
            verify.inventory(root)
            log = root / 'racecheck.txt'
            old = log.read_bytes()
            log.write_bytes(old.replace(b'0 warnings', b'1 warning'))
            with self.assertRaisesRegex(ValueError, 'different Ordered Next'):
                verify.inventory(root)
            log.write_bytes(old)
            (root / 'incomplete.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'different Ordered Next'):
                verify.inventory(root)

    def test_reject_wrong_fa_sha(self):
        with self.assertRaisesRegex(ValueError, 'external binding'):
            verify.c.validate(verify.ARCHIVE, '0' * 64)


if __name__ == '__main__':
    unittest.main()
