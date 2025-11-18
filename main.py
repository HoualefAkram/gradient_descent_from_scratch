# Test for gradient decent algorithm from scratch
from random import randint
import matplotlib.pyplot as plt
import numpy as np


class Data:
    def __init__(self, x: list[float], y: list[float]):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.y)

    @staticmethod
    def generate_linear():
        x = np.linspace(0, 10, 100)
        noise = np.random.randn(100) * 3
        y = 3 * x + 5 + noise
        return Data(x=x, y=y)


class MLModel:
    def __init__(self, w: float = 0, b: float = 0, training_data: Data = None):
        self.w = w
        self.b = b
        self.training_data = training_data

    def update(self, new_w: float, new_b: float):
        self.w = new_w
        self.b = new_b

    def set_training_data(self, training_data: Data):
        self.training_data = training_data

    def calculate_mse(self):
        n = len(self.training_data)
        squared_error = 0
        for i in range(n):
            model_estimation = self.w * self.training_data.x[i] + self.b
            label = self.training_data.y[i]
            squared_error += (label - model_estimation) ** 2
        mse = squared_error / n
        print(f"MSE: {mse}")
        return mse

    def derivative_w(self):
        n = len(self.training_data)
        grad = 0
        for i in range(n):
            fwb = self.w * self.training_data.x[i] + self.b
            y = self.training_data.y[i]
            grad += (fwb - y) * self.training_data.x[i] * 2
        mse = grad / n
        return mse

    def derivative_b(self):
        n = len(self.training_data)
        grad = 0
        for i in range(n):
            fwb = self.w * self.training_data.x[i] + self.b
            y = self.training_data.y[i]
            grad += (fwb - y) * 2
        mse = grad / n
        return mse

    def train(self, iterations: int, learning_rate: float):
        for i in range(iterations):
            w_slope = self.derivative_w()
            b_slope = self.derivative_b()

            w_nudge = w_slope * -1 * learning_rate
            b_nudge = b_slope * -1 * learning_rate

            new_w = self.w + w_nudge
            new_b = self.b + b_nudge

            # print(f"({i}) w: {new_w}, b: {new_b}")

            self.update(new_w=new_w, new_b=new_b)
        print(f"Training completed, w: {self.w}, b: {self.b}")


iterations = 10000
learning_rate = 0.001

data = Data.generate_linear()
plt.scatter(data.x, data.y)


model = MLModel(training_data=data)
model.calculate_mse()
model.train(iterations=iterations, learning_rate=learning_rate)
model.calculate_mse()


plt.plot(data.x, [model.w * x + model.b for x in data.x], "red")
plt.show()
