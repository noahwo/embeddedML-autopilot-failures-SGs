import os
import json

base = "data/json"
total = 0
files = 0

for fname in os.listdir(base):
    if fname.endswith(".json"):
        files += 1
        path = os.path.join(base, fname)
        with open(path, "r") as f:
            data = json.load(f)

            if not isinstance(data, list):
                raise ValueError(f"{fname} does not contain a list")

            total += len(data)

print(f"Files processed: {files}")
print(f"Total objects across all files: {total}")
