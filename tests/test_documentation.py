import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGES = ["README.md", "docs/estimators.md", "docs/reproduce.md", "docs/paper_map.md", "data/README.md", "omnet/README.md", "omnet/VERSIONS.md"]


class DocumentationTests(unittest.TestCase):
    def test_python_examples_run(self):
        for page in PAGES:
            with open(os.path.join(ROOT, page)) as f:
                blocks = re.findall(r"^```python\n(.*?)^```", f.read(), re.M | re.S)
            names = {"print": lambda *a: None}                  # the blocks of one page build on each other
            for block in blocks:
                with self.subTest(page=page, block=block[:60]):
                    exec(compile(block, page, "exec"), names)

    def test_linked_and_named_files_exist(self):
        for page in PAGES:
            with open(os.path.join(ROOT, page)) as f:
                text = f.read()
            for link in re.findall(r"\]\((?!https?:)([^)#]+)", text):
                self.assertTrue(os.path.exists(os.path.join(ROOT, os.path.dirname(page), link)), "%s: %s" % (page, link))
            for path in re.findall(r"`((?:estimators|pipeline|figures|omnet|tests|docs|idealsim|data)/[\w./]+\.(?:py|md|csv|csv\.gz|cc|ned|sh))`", text):
                self.assertTrue(os.path.exists(os.path.join(ROOT, path)), "%s: %s" % (page, path))


if __name__ == "__main__":
    unittest.main()
