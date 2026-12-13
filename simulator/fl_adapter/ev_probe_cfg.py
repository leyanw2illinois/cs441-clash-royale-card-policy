import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
c = ck["contract"]
print("EXTRA", dict(ck["extra"]))
print("VER", c["policy_version"], c["observation_version"], c["action_version"])
mc = c["model_config"]
keys = ["neutralize_pending_ticks_remaining", "delay_aware_legality", "card_runtime_features", "transformer_layers", "lstm_hidden_dim", "spatial_hidden_channels", "decoder_hidden_dim", "delay_bins"]
print("MC", {k: mc.get(k) for k in mc if any(s in k for s in ("pending", "legal", "runtime", "lstm", "hidden", "delay", "layers"))})
print("NPARAM", sum(v.numel() for v in ck["model_state_dict"].values()))
