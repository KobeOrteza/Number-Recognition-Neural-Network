import numpy as np
import matplotlib.pyplot as plt

"""
w = weights
b = bias
i = input
h = hidden
o = output
"""

def get_mnist():
    with np.load("./mnist.npz") as f:
        images, labels = f["x_train"], f["y_train"]

    images = images.astype("float32") / 255
    images = np.reshape(
        images,
        (images.shape[0], images.shape[1] * images.shape[2])
    )

    labels = np.eye(10)[labels]

    return images, labels


# Load dataset
images, labels = get_mnist()

# Initialize weights
w_i_h = np.random.uniform(-0.5, 0.5, (20, 784))
w_h_o = np.random.uniform(-0.5, 0.5, (10, 20))

# Initialize biases
b_i_h = np.zeros((20, 1))
b_h_o = np.zeros((10, 1))

learn_rate = 0.01
epochs = 3

for epoch in range(epochs):

    nr_correct = 0

    for img, l in zip(images, labels):

        img = img.reshape(784, 1)
        l = l.reshape(10, 1)

        # Forward Propagation
        h_pre = b_i_h + w_i_h @ img
        h = 1 / (1 + np.exp(-h_pre))

        o_pre = b_h_o + w_h_o @ h
        o = 1 / (1 + np.exp(-o_pre))

        # Accuracy
        nr_correct += int(np.argmax(o) == np.argmax(l))

        # Error
        delta_o = o - l

        # Update Hidden -> Output
        w_h_o += -learn_rate * delta_o @ h.T
        b_h_o += -learn_rate * delta_o

        # Hidden Error
        delta_h = w_h_o.T @ delta_o * (h * (1 - h))

        # Update Input -> Hidden
        w_i_h += -learn_rate * delta_h @ img.T
        b_i_h += -learn_rate * delta_h

    accuracy = (nr_correct / images.shape[0]) * 100

    print(
        f"Epoch {epoch + 1}/{epochs} "
        f"Accuracy: {accuracy:.2f}%"
    )


# SAVE MODEL
np.save("w_i_h.npy", w_i_h)
np.save("w_h_o.npy", w_h_o)

np.save("b_i_h.npy", b_i_h)
np.save("b_h_o.npy", b_h_o)

print("\nModel Saved Successfully!")

# TESTING LOOP
while True:

    try:
        index = int(
            input(
                "\nEnter image index (0-59999) or -1 to exit: "
            )
        )

        if index == -1:
            break

        img = images[index]

        plt.imshow(
            img.reshape(28, 28),
            cmap="Greys"
        )

        img = img.reshape(784, 1)

        # Forward Propagation
        h_pre = b_i_h + w_i_h @ img
        h = 1 / (1 + np.exp(-h_pre))

        o_pre = b_h_o + w_h_o @ h
        o = 1 / (1 + np.exp(-o_pre))

        prediction = np.argmax(o)

        print(
            f"Prediction: {prediction}"
        )

        plt.title(
            f"Prediction: {prediction}"
        )

        plt.show()

    except Exception as e:
        print("Error:", e)