#%%
import pandas as pd 
#%%
#Load and Save Swahili Fine Tuning Dataset 

df = pd.read_parquet("hf://datasets/iamshnoo/alpaca-cleaned-swahili/data/train-00000-of-00001-d6ac8a3f95ecf6fb.parquet")
# %%
df.to_parquet("swahili_alpaca.parquet", index=False)

# %%
def load_file(file_path):
    df = pd.read_parquet(file_path)
    return df.to_dict(orient="records")


file_path = "swahili_alpaca.parquet"
data = load_file(file_path)

print("Number of entries:", len(data))
print("Example entry:\n", data[50])

# %%

#Alpaca Style Input Formatting Function 
def format_input(entry):
    instruction_text =  (
                            f"Below is an instruction that describes a task. "
                            f"Write a response that appropriately completes the request."
                            f"\n\n### Instruction:\n{entry['instruction']}"
                        )
    input_text= (
                    f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
                )
    return instruction_text + input_text

model_input = format_input(data[50])
desired_response = f"\n\n### Response:\n{data[50]['output']}"
print(model_input + desired_response)
# %%
train_portion = int(len(data) * 0.85)
test_portion = int(len(data) * 0.1)
val_portion = len(data) - train_portion - test_portion
train_data = data[:train_portion]
test_data = data[train_portion:train_portion + test_portion]
val_data = data[train_portion + test_portion:]
print("Training set length:", len(train_data))
print("Validation set length:", len(val_data))
print("Test set length:", len(test_data))

