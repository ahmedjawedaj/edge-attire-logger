"""Average the changes of several LoRA adapters of the same base model and save the merged model.

    python training/average_adapters.py BASE OUT ADAPTER ADAPTER...

Every adapter is merged with 1/n of its strength. V15 is run H and run L, half and half. Quantise the result as in docs/REPRODUCE.md.
The files are not equal bit for bit on different processors, because 32 bit sums are rounded differently.
"""
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText

if __name__ == "__main__":
    base, out, *adapters = sys.argv[1:]
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.float32)
    for path in adapters:
        model, layers = PeftModel.from_pretrained(model, path), 0
        for module in model.modules():
            if isinstance(getattr(module, "scaling", None), dict):
                module.scaling.update({k: v / len(adapters) for k, v in module.scaling.items()})
                layers += 1
        model = model.merge_and_unload()
        print(path, "layers", layers)
        if hasattr(model, "peft_config"):
            del model.peft_config
    model.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
