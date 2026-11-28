from digits_nn import train, save_model

model = train()
save_model(model)
print("Saved model.npz")