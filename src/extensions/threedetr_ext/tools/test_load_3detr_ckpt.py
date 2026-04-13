import argparse
from pathlib import Path

import torch

from src.extensions.threedetr_ext import ThreeDETRExtDetector, ThreeDETRExtModelConfig


def _extract_state_dict(ckpt):
    if isinstance(ckpt, dict):
        for k in ["model", "model_state_dict", "state_dict", "net"]:
            if k in ckpt and isinstance(ckpt[k], dict):
                return ckpt[k], k
    if isinstance(ckpt, dict):
        return ckpt, "root"
    raise RuntimeError(f"Unsupported checkpoint type: {type(ckpt)}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--nqueries", type=int, default=256)
    p.add_argument("--enc_dim", type=int, default=256)
    p.add_argument("--enc_nhead", type=int, default=4)
    p.add_argument("--enc_ffn_dim", type=int, default=128)
    p.add_argument("--dec_dim", type=int, default=256)
    p.add_argument("--dec_nhead", type=int, default=4)
    p.add_argument("--dec_nlayers", type=int, default=8)
    p.add_argument("--dec_ffn_dim", type=int, default=256)
    args = p.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(ckpt_path)

    model = ThreeDETRExtDetector(
        ThreeDETRExtModelConfig(
            nqueries=args.nqueries,
            enc_dim=args.enc_dim,
            enc_nhead=args.enc_nhead,
            enc_ffn_dim=args.enc_ffn_dim,
            dec_dim=args.dec_dim,
            dec_nhead=args.dec_nhead,
            dec_nlayers=args.dec_nlayers,
            dec_ffn_dim=args.dec_ffn_dim,
        )
    )

    ckpt = torch.load(ckpt_path, map_location="cpu")
    state, src_key = _extract_state_dict(ckpt)

    model_sd = model.state_dict()
    filtered = {}
    shape_mismatch = []
    missing_in_model = []

    for k, v in state.items():
        key = k
        if key not in model_sd and key.startswith("module."):
            key = key[len("module."):]
        if key not in model_sd:
            missing_in_model.append(k)
            continue
        if model_sd[key].shape != v.shape:
            shape_mismatch.append((k, tuple(v.shape), tuple(model_sd[key].shape)))
            continue
        filtered[key] = v

    load_res = model.load_state_dict(filtered, strict=False)

    print(f"checkpoint={ckpt_path}")
    print(f"state_source={src_key}")
    print(f"model_tensors={len(model_sd)}")
    print(f"ckpt_tensors={len(state)}")
    print(f"matched_tensors={len(filtered)}")
    print(f"missing_in_model={len(missing_in_model)}")
    print(f"shape_mismatch={len(shape_mismatch)}")
    print(f"load_missing_keys={len(load_res.missing_keys)}")
    print(f"load_unexpected_keys={len(load_res.unexpected_keys)}")

    if missing_in_model:
        print("\nTop missing_in_model keys:")
        for k in missing_in_model[:30]:
            print(" ", k)

    if shape_mismatch:
        print("\nTop shape mismatches:")
        for k, s_ckpt, s_model in shape_mismatch[:30]:
            print(f"  {k}: ckpt={s_ckpt} model={s_model}")

    if load_res.missing_keys:
        print("\nTop model missing keys after partial load:")
        for k in load_res.missing_keys[:30]:
            print(" ", k)


if __name__ == "__main__":
    main()
