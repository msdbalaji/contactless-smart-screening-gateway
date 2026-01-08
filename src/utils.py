import json, os
def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
def save_label_map(mapping, path):
    ensure_dir(os.path.dirname(path))
    with open(path,"w") as f:
        json.dump(mapping,f,indent=2)
def load_label_map(path):
    if not os.path.exists(path): return None
    import json
    with open(path) as f: return json.load(f)
