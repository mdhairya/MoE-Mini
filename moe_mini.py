"""Train a sparse mixture of affine experts with a learned softmax router."""
from math import exp, isfinite
from random import Random
from statistics import mean


def softmax(scores):
    top = max(scores)
    weights = [exp(score - top) for score in scores]
    total = sum(weights)
    return [weight / total for weight in weights]


def routing(scores, k):
    if not scores or not all(map(isfinite, scores)) or type(k) is not int or not 1 <= k <= len(scores):
        raise ValueError("Expected finite router scores and valid top-k")
    chosen = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
    return chosen, softmax([scores[i] for i in chosen])


class Mixture:
    def __init__(self, width, experts=3, top_k=2, seed=11):
        if type(width) is not int or width < 1 or type(experts) is not int or experts < 2:
            raise ValueError("Expected positive width and at least two experts")
        routing([0] * experts, top_k)
        self.width, self.count, self.top_k = width, experts, top_k
        rng = Random(seed)
        self.router = [[rng.uniform(-0.6, 0.6) for _ in range(width + 1)] for _ in range(experts)]
        self.experts = [[rng.uniform(-0.3, 0.3) for _ in range(width + 1)] for _ in range(experts)]

    def forward(self, features):
        if len(features) != self.width or not all(map(isfinite, features)):
            raise ValueError("Unexpected feature width or nonfinite input")
        x = (1, *features)
        scores = [sum(a * b for a, b in zip(row, x)) for row in self.router]
        chosen, gates = routing(scores, self.top_k)
        outputs = [sum(a * b for a, b in zip(self.experts[i], x)) for i in chosen]
        result = sum(y * gate for y, gate in zip(outputs, gates))
        return result, chosen, gates, outputs, softmax(scores)

    def predict(self, rows):
        return [self.forward(row)[0] for row in rows]

    def step(self, samples, rate=0.08, balance=0.04):
        if not samples or not all(map(isfinite, (rate, balance))) or rate <= 0 or balance < 0:
            raise ValueError("Invalid batch or hyperparameters")
        cache = [(x, y, self.forward(x)) for x, y in samples]
        averages = [mean(row[-1][-1][i] for row in cache) for i in range(self.count)]
        utilization = [0] * self.count
        router_grad = [[0.0] * (self.width + 1) for _ in range(self.count)]
        expert_grad = [[0.0] * (self.width + 1) for _ in range(self.count)]
        balance_loss = sum((x - 1 / self.count) ** 2 for x in averages)
        balance_grad = [2 * balance * (value - 1 / self.count) for value in averages]
        errors = []
        for x, target, (result, chosen, gates, outputs, dense) in cache:
            error = result - target
            errors.append(error**2)
            deltas = [0.0] * self.count
            for i, gate, output in zip(chosen, gates, outputs):
                utilization[i] += 1
                deltas[i] = 2 * error * gate * (output - result)
                for j, value in enumerate((1, *x)):
                    expert_grad[i][j] += 2 * error * gate * value
            mixed = sum(weight * g for weight, g in zip(dense, balance_grad))
            for i, weight in enumerate(dense):
                delta = deltas[i] + weight * (balance_grad[i] - mixed)
                for j, value in enumerate((1, *x)):
                    router_grad[i][j] += delta * value
        for layer, gradients in ((self.router, router_grad), (self.experts, expert_grad)):
            for row, gradient in zip(layer, gradients):
                for j, value in enumerate(gradient):
                    row[j] -= rate * value / len(samples)
        return {"mse": mean(errors), "balance_loss": balance_loss, "expert_selections": utilization}


def demo():
    rows = [((i / 30,), abs(i / 30)) for i in range(-30, 31)]
    model = Mixture(1)
    return [model.step(rows) for _ in range(160)]


if __name__ == "__main__":
    history = demo()
    print("Initial:", history[0])
    print("Final:", history[-1])
