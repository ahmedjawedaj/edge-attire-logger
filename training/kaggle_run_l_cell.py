# ruff: noqa
"""Run L. It runs after the cells of run H and before main(). Same data and answer as run H, two changes:
1. LoRA also trains the vision encoder. Runs A to K only trained the language layers, the part that looks at the picture was never adapted.
2. Repainted people get the light of a doorway: the lower body is darker than the upper body, as when somebody walks in from a dark corridor.
"""
import re
import peft

_LoraConfig = peft.LoraConfig


def lora_with_vision(**kw):
    leaf = "|".join(map(re.escape, kw["target_modules"]))
    kw["target_modules"] = (rf".*language_model\.(?:.*\.)?(?:{leaf})"
                            r"|.*visual\.blocks\.\d+\.(?:attn\.(?:qkv|proj)|mlp\.linear_fc[12])|.*visual\.merger\.linear_fc[12]")
    kw["exclude_modules"] = None
    return _LoraConfig(**kw)


peft.LoraConfig = lora_with_vision
_get = peft.get_peft_model


def get_and_count(model, cfg):
    m = _get(model, cfg)
    n = [k for k, _ in m.named_parameters() if "lora_A" in k]
    v = sum("visual" in k for k in n)
    print("lora layers: language", len(n) - v, "vision", v)
    assert v > 40 and len(n) - v > 100
    return m


peft.get_peft_model = get_and_count
_room = room_light


def room_light(img, rng):
    if rng.random() < .6:   # head and shoulders under the lamp, legs in the shade
        h = img.shape[0]; low = .3 + .5 * rng.random(); a = .1 + .4 * rng.random()
        g = np.interp(np.linspace(0, 1, h), [0, a, min(1, a + .25 + .35 * rng.random())], [1, 1, low])[:, None, None]
        img = np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8)
    return _room(img, rng)


print("run L ready")
