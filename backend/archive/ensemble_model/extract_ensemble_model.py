import pickle

with open("models/fixed_ensemble_posture_model.pkl", "rb") as f:
    model_dict = pickle.load(f)

ensemble_model = model_dict['ensemble_model']

with open("ensemble_only.pkl", "wb") as f:
    pickle.dump(ensemble_model, f)

print("Yeni model dosyası 'ensemble_only.pkl' olarak kaydedildi.")
