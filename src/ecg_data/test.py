from datasets import load_dataset
df = load_dataset("ELM-Research/orah-pretraining-1", split = "train")
print(len(df))

d5 = load_dataset("ELM-Research/orah-pretraining-2", split = "train")
print(len(d5))

df2 = load_dataset("ELM-Research/orah-sft-1", split = "train")
print(len(df2))

df4 = load_dataset("ELM-Research/orah-sft-2", split = "train")
print(len(df4))