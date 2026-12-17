"""Vi du trong examples/ phai chay duoc va cho dung cac ban ghi nhu mo ta."""
import os
import subprocess
import sys
import unittest

from support import ROOT


class ExamplesTest(unittest.TestCase):
    def keys(self, name):
        """Chay mot vi du; tra ve khoa o dau moi dong ket qua."""
        done = subprocess.run(
            [sys.executable, os.path.join(ROOT, "examples", name)], capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": ROOT}, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)
        return [line.split()[0] for line in done.stdout.splitlines()]

    def test_agent_memory_only_returns_the_users_own_records(self):
        self.assertEqual(self.keys("agent_memory.py"), ["an-1"])

    def test_reasoning_chain_follows_consequences_to_reasons(self):
        found = self.keys("reasoning_chain.py")
        self.assertEqual([key for key in found if key != "heavy-rain"],
                         ["flooded-street", "detour"])

    def test_knowledge_graph_follows_declared_links(self):
        found = self.keys("knowledge_graph.py")
        self.assertEqual([key for key in found if key != "lan"], ["acme", "rocket"])

    def test_declarative_query_finds_colleagues(self):
        self.assertEqual(self.keys("query.py"), ["minh"])


if __name__ == "__main__":
    unittest.main()
