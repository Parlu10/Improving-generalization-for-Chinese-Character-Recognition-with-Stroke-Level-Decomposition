import pickle
import os

class SupportSample():
    pass

base_path = os.path.dirname(os.path.abspath(__file__))

data_path = os.path.join(base_path, "..", "data")

with open(os.path.join(data_path, "simsun.pkl"), "rb") as f:
    simsun = pickle.load(f)

with open(os.path.join(data_path, "simfang.pkl"), "rb") as f:
    simfang = pickle.load(f)

print(len(simsun))

for i, item in enumerate(simsun):
    print(f"Elemento {i}: type={type(item)}")

for i, item in enumerate(simsun):
    if hasattr(item, "__len__"):
        print(f"Elemento {i} length:", len(item))

data_dict = simsun[0]

print(type(data_dict))
print(list(data_dict.keys())[:5])

sample_key = list(data_dict.keys())[0]
sample_value = data_dict[sample_key]

print("Key type:", type(sample_key))
print("Value type:", type(sample_value))

if hasattr(sample_value, "shape"):
    print("Shape:", sample_value.shape)