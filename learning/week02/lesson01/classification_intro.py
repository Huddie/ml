import numpy as np

from lib.plotting import plot, XYPlot
from lib.funcs import sigmoid
from lib.grad import FnModel, MSE, GradientDecent, TrainingLoop, predict_probability


plot(XYPlot(sigmoid, range(-100, 100)))

X = np.array([
    0, 1, 2, 3, 4, 5, 6, 7, 8
], dtype=float)
Y = np.array([
   0, 0, 0, 0, 1, 1, 1, 1, 1
], dtype=float)

X_train = X.reshape(-1, 1)  # (N, 1): one column per feature, even for a single feature

model = FnModel(predict_probability)
loss_fn = MSE()
optimizer = GradientDecent(lr=0.1)

tl = TrainingLoop(model, loss_fn, optimizer)
history = tl.run(iterations=2000, X=X_train, y=Y, m=np.array([0.0]), b=0.0)
out = history[-1]

print("m, b =", out["m"], out["b"])

losses = [s["loss"] for s in history]
ms = [s["m"][0] for s in history]
plot(XYPlot(losses, range(len(losses)), xlabel="iteration", ylabel="loss"))
plot(XYPlot(ms, range(len(ms)), xlabel="iteration", ylabel="m"))

probabilities = model.predict(X=X_train, m=out["m"], b=out["b"])
print("probabilities =", np.asarray(probabilities))

decisions = (probabilities >= 0.5).astype(int)
print("decisions =", np.asarray(decisions))

plot(XYPlot(np.asarray(probabilities), X, xlabel="x", ylabel="probability"))

