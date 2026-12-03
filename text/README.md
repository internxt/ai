# Illicit content detector (text)

Classifies a Spanish text as `safe`, `terrorism` (glorification of jihadist terrorism), `drugs` (drug sale or trafficking) or `weapons` (illegal sale of firearms, ammunition or explosives). The model is [SELECTRA small](https://huggingface.co/Recognai/selectra_small) fine-tuned and exported to ONNX, so it runs in the browser and the text is never sent to a server.

## Limitations

- It only works in Spanish. The dataset also has English texts, but the models are trained only on the Spanish ones.
- The datasets have sensitive material and are not in this repository. The models are not in it either.
