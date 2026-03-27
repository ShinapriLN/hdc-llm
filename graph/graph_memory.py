import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hdc.hypervector import Hypervector
from hdc.memory import ItemMemory

class GraphMemory:
    """
    Stores Knowledge Graph Triples (Subject, Relation, Object) using HDC Role-Binding.
    """
    def __init__(self):
        # Atomic Concept Memory (Strings -> Vectors)
        self.concepts = ItemMemory()
        
        # Superposition of all known facts
        self.knowledge_vector = Hypervector(np.zeros(Hypervector.D, dtype=np.int32))
        
        # Role Vectors (Static Random)
        self.ROLE_SUBJ = Hypervector()
        self.ROLE_REL = Hypervector()
        self.ROLE_OBJ = Hypervector()
        
    def add_fact(self, subj_str, rel_str, obj_str):
        """
        Encodes a triple (Subj, Rel, Obj) and adds to knowledge.
        Fact = (Subj * Role_S) + (Rel * Role_R) + (Obj * Role_O)
        """
        v_s = self.concepts.get_vector(subj_str)
        v_r = self.concepts.get_vector(rel_str)
        v_o = self.concepts.get_vector(obj_str)
        
        # Bind with roles
        b_s = v_s.bind(self.ROLE_SUBJ)
        b_r = v_r.bind(self.ROLE_REL)
        b_o = v_o.bind(self.ROLE_OBJ)
        
        # Bundle into a single "Fact Vector"
        # Since Hypervector.bundle accumulates, we can do:
        fact_vec = b_s.bundle(b_r).bundle(b_o)
        
        # Add fact to global knowledge
        self.knowledge_vector = self.knowledge_vector.bundle(fact_vec)
        
    def query(self, subj=None, rel=None, obj=None):
        """
        Queries the knowledge graph.
        Pass exactly 2 arguments to find the 3rd.
        e.g. query(subj="Computer", rel="causes") -> returns "Revolution"
        """
        # We need to construct the query vector
        # Query = Knowledge * (Known1 * Role1 * Known2 * Role2)^-1
        # Actually, since Fact = A+B+C,
        # Knowledge = Fact1 + Fact2 ...
        # If we want to find Object:
        # We assume Knowledge ~ (Subj * Rs) + (Rel * Rr) + (Obj * Ro) + Noise
        # This is strictly true only if we use Binding for relation.
        # Wait, if Fact is a SUM (Bundle) of components: F = S' + R' + O'
        # Then F - S' - R' = O'.
        # Yes! In symbolic HDC, if we bundle components, we subtract to find missing.
        # BUT standard HDC usually BINDS components of a structure: Structure = S * R * O.
        # Let's stick to the user's plan:
        # Plan said: Memory = (Subject * Computer) + (Verb * Cause) + (Object * Revolution)
        # That implies a sum of role-fillers.
        # If I have F = (S*rS) + (V*rV) + (O*rO).
        # And K = F1 + F2.
        # To find O in F1 given S and V:
        # We can't simple subtract because we don't know if F1 is in K?
        # Actually, the standard "MAP" architecture (Kanerva):
        # Encodes pairs (Key, Value).
        # Here we have triples.
        # A common approach (HRR/MAP):
        # Fact = (Subj * Role_S) + (Rel * Role_R) + (Obj * Role_O)
        # To retrieve Obj:
        # This formulation is hard to query directly from the superposition without cleanup.
        # Better formulation for query:
        # Fact = (Subj * Rel).
        # Then Result = Fact * Subj^-1 = Rel.
        # Triple formulation:
        # Unbind is for Products.
        # If Fact is a Sum, we rely on Similarity.
        # Query Vector = (Subj * Role_S) + (Rel * Role_R)
        # We find the Fact in Memory closest to Query Vector?
        # Close(F, Q) -> High.
        # Then we retrieve F.
        # Then we subtract knowns? F - Q = (Obj * Role_O).
        # Then (Obj * Role_O) * Role_O^-1 = Obj.
        
        # Let's try this Clean-up approach.
        
        # 1. Constuct Query Probe
        query_sum = Hypervector(np.zeros(Hypervector.D, dtype=np.int32))
        
        if subj: query_sum = query_sum.bundle(self.concepts.get_vector(subj).bind(self.ROLE_SUBJ))
        if rel: query_sum = query_sum.bundle(self.concepts.get_vector(rel).bind(self.ROLE_REL))
        
        # THIS IS TRICKY on a single bundled knowledge vector.
        # If K = F1 + F2 + F3...
        # We can't easily isolate F1.
        # Unless K is a ItemMemory storing FACTS separately?
        # The user Plan said: "Memory = ..." implying one vector.
        # But to be practical, let's assume we store Facts in an ItemMemory (like Distributed Memory).
        # So: LSH Distributed Graph Memory?
        
        # Let's Stick to the "HDC Math" idea:
        # If we use Product formulation: Fact = S * V * O.
        # Then O = Fact * S^-1 * V^-1.
        # This works if K = F1 + F2...
        # Query = S^-1 * V^-1.
        # K * Query = O + Noise.
        
        # Let's switch implementation to PRODUCT formulation for easier unbinding.
        # Fact = (Subj * Role_S) * (Rel * Role_R) * (Obj * Role_O)
        
        pass 

class ProductGraphMemory(GraphMemory):
    def add_fact(self, subj_str, rel_str, obj_str):
        v_s = self.concepts.get_vector(subj_str).bind(self.ROLE_SUBJ)
        v_r = self.concepts.get_vector(rel_str).bind(self.ROLE_REL)
        v_o = self.concepts.get_vector(obj_str).bind(self.ROLE_OBJ)
        
        # BIND (Product) instead of Bundle (Sum)
        fact_vec = v_s.bind(v_r).bind(v_o)
        
        self.knowledge_vector = self.knowledge_vector.bundle(fact_vec)
        
    def query(self, subj=None, rel=None, obj=None):
        # We need to unbind the knowns from the knowledge vector
        
        # Result = K
        result = self.knowledge_vector
        
        if subj: result = result.bind(self.concepts.get_vector(subj).bind(self.ROLE_SUBJ)) # Unbind S (Self-Inverse)
        if rel: result = result.bind(self.concepts.get_vector(rel).bind(self.ROLE_REL))    # Unbind R
        if obj: result = result.bind(self.concepts.get_vector(obj).bind(self.ROLE_OBJ))    # Unbind O
        
        # Now result should be (Target * Role_T) + Noise
        # We need to unbind Role_T.
        # What is missing?
        target_role = None
        if not subj: target_role = self.ROLE_SUBJ
        elif not rel: target_role = self.ROLE_REL
        elif not obj: target_role = self.ROLE_OBJ
        
        result = result.bind(target_role) # Unbind Role
        
        # Now result ~ Target Vector.
        # Find closest concept
        return self.concepts.cleanup(result)

