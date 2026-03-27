import spacy
from graph_memory import ProductGraphMemory

def main():
    print("Initializing Graph-Based HDC...")
    
    # 1. Load Spacy (English for clear SVO demo)
    try:
        nlp = spacy.load("en_core_web_sm")
    except:
        print("Please install en_core_web_sm")
        return

    # 2. Initialize Memory
    graph = ProductGraphMemory()
    
    # 3. Add Knowledge
    sentences = [
        "Computers cause revolution",
        "Science helps humanity",
        "Thailand is country",
        "Elephants eat grass",
        "Birds fly sky"
    ]
    
    print("\n--- Encoding Facts ---")
    for sent in sentences:
        doc = nlp(sent)
        # Simple S-V-O extractor
        subj, verb, obj = None, None, None
        
        for token in doc:
            if "subj" in token.dep_: subj = token.lemma_
            if "obj" in token.dep_: obj = token.lemma_
            if "ROOT" in token.dep_: verb = token.lemma_
            
        # Fallback for simple "Is" sentences
        if not obj:
             # Try attribute
             for token in doc:
                 if "attr" in token.dep_: obj = token.lemma_
                 
        if subj and verb and obj:
            print(f"Fact: ({subj}) -[{verb}]-> ({obj})")
            graph.add_fact(subj, verb, obj)
        else:
            print(f"Skipped: {sent} (Could not parse S-V-O)")

    # 4. Query
    print("\n--- Querying Knowledge ---")
    
    queries = [
        ("computer", "cause", None), # -> revolution
        ("elephant", "eat", None),   # -> grass
        ("Thailand", "be", None),     # -> country
        (None, "cause", "revolution"),# -> computer?
        ("bird", None, "sky")        # -> fly?
    ]
    
    for s, v, o in queries:
        prompt = f"({s if s else '?'}) -[{v if v else '?'}]-> ({o if o else '?'})"
        prediction = graph.query(subj=s, rel=v, obj=o)
        print(f"Query: {prompt} => Answer: {prediction}")

if __name__ == "__main__":
    main()
