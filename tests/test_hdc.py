import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from hdc.char_model import HDCLanguageModel
import unittest

class TestHDC(unittest.TestCase):
    def test_basic_sequence(self):
        model = HDCLanguageModel(ngram_size=3)
        # Train on specific sequence "123"
        # Context "12" -> Target "3"
        model.train("123 123 123")
        
        output = model.generate("12", length=1)
        # Because "12" is context, next should be "3"
        print(f"Prompt: '12', Generated: '{output}'")
        self.assertTrue(output.endswith("3"))

    def test_orthogonality(self):
        from hdc.hypervector import Hypervector
        a = Hypervector()
        b = Hypervector()
        sim = a.similarity(b)
        print(f"Random Similarity A vs B: {sim}")
        # Should be close to 0 (e.g. < 0.1)
        self.assertTrue(abs(sim) < 0.1)
        
    def test_binding_orthogonality(self):
        from hdc.hypervector import Hypervector
        a = Hypervector()
        b = Hypervector()
        c = a.bind(b)
        
        # C should be dissimilar to A and B
        sim_a = c.similarity(a)
        sim_b = c.similarity(b)
        
        print(f"Bind Similarity C vs A: {sim_a}")
        print(f"Bind Similarity C vs B: {sim_b}")
        
        self.assertTrue(abs(sim_a) < 0.1)
        self.assertTrue(abs(sim_b) < 0.1)

    def test_reversible_binding(self):
        # A * B * A = B
        # (Assuming involution property of bind if it's XOR/mult)
        # Bipolar element-wise mult: x * x = 1. So A * B * A = 1 * B = B
        from hdc.hypervector import Hypervector
        a = Hypervector()
        b = Hypervector()
        
        c = a.bind(b)
        recovered_b = c.bind(a) # A * A * B = B
        
        sim = recovered_b.similarity(b)
        print(f"Recovered Similarity: {sim}")
        self.assertTrue(sim > 0.99) # Should be identical (1.0) for noiseless

if __name__ == '__main__':
    unittest.main()
