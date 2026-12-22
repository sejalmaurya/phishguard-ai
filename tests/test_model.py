import unittest
from model import train, inspect, evaluate
class Tests(unittest.TestCase):
    def test_risk(self):
        pipe=train()
        p, flag, terms=inspect(pipe,"urgent verify your account password immediately")
        self.assertGreater(p,0.5)
        self.assertTrue(flag)
        self.assertTrue(terms)
    def test_normal(self):
        p, _, _=inspect(train(),"weekly team meeting has moved to Thursday")
        self.assertLess(p,0.5)
    def test_blank(self):
        with self.assertRaises(ValueError): inspect(train()," ")
    def test_evaluation(self):
        self.assertEqual(evaluate()["holdout"],8)
