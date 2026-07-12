import numpy as np

from lib.plotting import plot, Scatter, XYPlot
from lib.funcs import reLU
from lib.grad import FnModel, MSE, GradientDecent, TrainingLoop, predict_probability

X1 = np.array([0, 0, 1, 1], dtype=float)
X2 = np.array([0, 1, 0, 1], dtype=float)
Y = np.array([0, 1, 1, 0], dtype=float)

plot(Scatter(X1, X2, Y, xlabel="x1", ylabel="x2", title="XOR"))

# Same model, loss, optimizer, and training loop as lesson01 — only the
# dataset changes. m is now a weight per feature: z = m1*x1 + m2*x2 + b.
X = np.column_stack([X1, X2])  # shape (4, 2): one row per sample, one column per feature

model = FnModel(predict_probability)
loss_fn = MSE()
optimizer = GradientDecent(lr=0.5)

tl = TrainingLoop(model, loss_fn, optimizer)
# m=[0, 0] is an exact saddle point for XOR: the dataset is symmetric under
# swapping x1 <-> x2, so starting symmetric weights never break symmetry and
# the gradient stays exactly zero. A small nonzero init escapes it.
history = tl.run(iterations=5000, X=X, y=Y, m=np.array([0.01, -0.01]), b=0.0)
out = history[-1]

print("m, b =", out["m"], out["b"])

losses = [s["loss"] for s in history]
plot(XYPlot(losses, range(len(losses)), xlabel="iteration", ylabel="loss"))

probabilities = model.predict(X=X, m=out["m"], b=out["b"])
print("probabilities =", np.asarray(probabilities))

decisions = (probabilities >= 0.5).astype(int)
print("decisions =", np.asarray(decisions))
print("target     =", Y.astype(int))

plot(XYPlot(reLU, range(-100, 100)))