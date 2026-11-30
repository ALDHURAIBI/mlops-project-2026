# make challenge   dvc repro: train the challenger, compare it with the champion
#                  (models/champion of main), package the champion (also: make)
# make replay      experiments/replay_cicids2018: train each model, then replay
#                  CIC-IDS2018 day by day; only models whose code or settings changed rerun
# Results: dvc metrics show, dvc metrics diff main

.PHONY: challenge replay

challenge:
	dvc repro

replay:
	dvc repro experiments/replay_cicids2018/dvc.yaml
