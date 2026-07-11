import json

notebook_path = "AAPL_LSTM_Stock_Prediction.ipynb"

with open(notebook_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

for cell in nb["cells"]:
    if cell["cell_type"] == "code":
        source = cell["source"]
        new_source = []
        for line in source:
            # Remove EarlyStopping import
            if "from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau" in line:
                line = line.replace("EarlyStopping, ReduceLROnPlateau", "ReduceLROnPlateau")
            
            # Remove EarlyStopping instantiation
            if "early_stop_reg = EarlyStopping" in line or "early_stop_clf = EarlyStopping" in line:
                continue
                
            # Remove early_stop_reg from callbacks
            if "callbacks=[early_stop_reg, reduce_lr_reg]" in line:
                line = line.replace("early_stop_reg, ", "")
            
            # Remove early_stop_clf from callbacks
            if "callbacks=[early_stop_clf, reduce_lr_clf]" in line:
                line = line.replace("early_stop_clf, ", "")
                
            new_source.append(line)
        cell["source"] = new_source

with open(notebook_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Notebook updated successfully.")
