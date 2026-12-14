from gestion_donnees import *
from modele import ClassificationPoint, accuracy_fn

X_data, y_data, points = recover_data(1)

model = ClassificationPoint(5,32,1)
model.load_state_dict(torch.load("models/model_15_epoque.pth"))

model.eval()
with torch.inference_mode():
    pred = torch.sigmoid(model(X_data)) >= 0.5

print(accuracy_fn(pred, y_data))

save_ply(points, pred, "Donnees/data_1_model_15.ply")
