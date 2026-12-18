# PawBoost

Helping rescuers raise money for the pets most likely to wait.

An entry for the PetFinder.my "AI Fur Good" hackathon on Kaggle. Everything runs in the visitor's browser: there is no server and no paid inference.

- **Listing Coach** (for rescuers): predicts how likely a listing is to wait over 100 days and shows the changes that would help most, such as a longer description or a better cover photo.
- **Photo check:** a small pretrained image encoder (DINOv2-small, quantized ONNX, run with onnxruntime-web) scores the rescuer's own photos and picks the best cover. Photos never leave the device.
- **Sponsor Wall** (for donors): ranks pets by their chance of a long wait and what their care still costs, with a sponsor's 1:1 matching pool.
- **Shelter ledger** and a **bot guard** (honeypot, rate limit and a session-behaviour model).

All payments, the sponsor, the shelters and the pets on the Sponsor Wall are simulated. This is not an official PetFinder.my product and uses only the competition's data, never the live site.

## Models

| Model | Data | Held-out result |
|---|---|---|
| Adoption wait (ordinal logistic regression) | PetFinder.my Adoption Prediction, 14,993 listings, 5-fold by rescuer | QWK 0.408, log loss 1.370 (baseline 1.465), long-wait AUC 0.775 |
| Photo appeal (DINOv2-small + ridge) | Pawpularity, 9,912 photos, 5-fold | RMSE 17.85 (predict the mean 20.59) |
| Bot guard (logistic regression) | Simulated human and bot sessions | ROC AUC 0.991 |

`notebook/` trains and validates all three models and writes the JSON files in `models/`.

## Run locally

Serve the folder with any static file server, for example `python3 -m http.server`, and open http://localhost:8000.

## License

MIT
