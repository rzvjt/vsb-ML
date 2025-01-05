import numpy as np



class NeuralNetworkClassifier:
    
    class _AdamOptimizer:
        def __init__(self, nn_classifier):
            self.t = 0
            self.nnc = nn_classifier
            self.m_weights = [np.zeros_like(mat) for mat in self.nnc.weight_matrices]
            self.v_weights = [np.zeros_like(mat) for mat in self.nnc.weight_matrices]
            self.m_biases = [np.zeros_like(vec) for vec in self.nnc.bias_vectors]
            self.v_biases = [np.zeros_like(vec) for vec in self.nnc.bias_vectors]
        
        def update(self, weight_gradients: list, bias_gradients: list):
            self.t += 1
            for i in range(len(self.nnc.weight_matrices)):
                # m_t = β1 * m_t-1 + (1 - β1) * g_t
                self.m_weights[i] = self.nnc.beta_1 * self.m_weights[i] + (1 - self.nnc.beta_1) * weight_gradients[i]
                self.m_biases[i] = self.nnc.beta_1 * self.m_biases[i] + (1 - self.nnc.beta_1) * bias_gradients[i]
                # v_t = β2 * v_t-1 + (1 - β2) * g_t^2
                self.v_weights[i] = self.nnc.beta_2 * self.v_weights[i] + (1 - self.nnc.beta_2) * (weight_gradients[i] ** 2)
                self.v_biases[i] = self.nnc.beta_2 * self.v_biases[i] + (1 - self.nnc.beta_2) * (bias_gradients[i] ** 2)
                # m^_t = m_t / (1 - β1^t)
                m_hat_w = self.m_weights[i] / (1 - self.nnc.beta_1 ** self.t)
                m_hat_b = self.m_biases[i] / (1 - self.nnc.beta_1 ** self.t)
                # v^_t = v_t / (1 - β2^t)
                v_hat_w = self.v_weights[i] / (1 - self.nnc.beta_2 ** self.t)
                v_hat_b = self.v_biases[i] / (1 - self.nnc.beta_2 ** self.t)
                # θ_t = θ_t-1 - η * m^_t / (sqrt(v^_t) + ε)
                self.nnc.weight_matrices[i] -= self.nnc.learning_rate_init * m_hat_w / (np.sqrt(v_hat_w) + self.nnc.epsilon)
                self.nnc.bias_vectors[i] -= self.nnc.learning_rate_init * m_hat_b / (np.sqrt(v_hat_b) + self.nnc.epsilon)


    @staticmethod
    def _relu(x):
        # ReLU(x) = max(0, x)
        return np.maximum(0, x)


    @staticmethod
    def _tanh(x):
        # tanh(x) = (e^x - e^(-x)) / (e^x + e^(-x))
        return np.tanh(x)


    @staticmethod
    def _sigmoid(x):
        # sigmoid(x) = 1 / (1 + e^(-x))
        return 1 / (1 + np.exp(-x))


    @staticmethod
    def _relu_derivative(x: np.ndarray):
        # ReLU'(x) = 1 if x > 0, else 0
        return (x > 0).astype(float)


    @staticmethod
    def _tanh_derivative(x):
        # tanh'(x) = 1 - tanh(x)^2
        return 1 - np.tanh(x)**2


    @staticmethod
    def _sigmoid_derivative(x):
        # sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x))
        sig = 1 / (1 + np.exp(-x))
        return sig * (1 - sig)


    @staticmethod
    def _softmax(x):
        # softmax(x)_i = e^(x_i - max(x)) / Σ e^(x_j - max(x))
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


    def __init__(self,
            architecture: tuple,
            activation = 'relu',
            alpha = 0.0001,
            batch_size = 200,
            learning_rate_init = 0.001,
            max_iter = 200,
            shuffle = True,
            tol = 1e-4,
            beta_1 = 0.9,
            beta_2 = 0.999,
            epsilon = 1e-8,
            n_iter_no_change = 10,
            random_state = None,
            verbose = True):
        self.verbose = verbose
        self.random_state = random_state
        self.architecture = architecture
        self.activation = {
            'relu': (self._relu, self._relu_derivative),
            'tanh': (self._tanh, self._tanh_derivative),
            'logistic': (self._sigmoid, self._sigmoid_derivative)
        }[activation]
        self.alpha = alpha
        self.batch_size = batch_size
        self.learning_rate_init = learning_rate_init
        self.max_iter = max_iter
        self.shuffle = shuffle
        self.tol = tol
        self.beta_1 = beta_1
        self.beta_2 = beta_2
        self.epsilon = epsilon
        self.n_iter_no_change = n_iter_no_change


    def _forward_pass(self, features: np.ndarray):
        zs, activations = [None], [features]
        for i in range(len(self.weight_matrices)):
            # z^(i) = W^(i) * a^(i-1) + b^(i)
            zs.append(np.dot(activations[-1], self.weight_matrices[i].T) + self.bias_vectors[i])
            activations.append(self.activation[0](zs[-1]) if i < len(self.weight_matrices) - 1 else self._softmax(zs[-1]))
        return zs, activations


    def _backward_pass(self, errors: np.ndarray, zs: np.ndarray, activations: np.ndarray):
        batch_size = errors.shape[0]
        n_active_layers = len(self.weight_matrices)
        bias_gradients, weight_gradients = [None] * n_active_layers, [None] * n_active_layers
        for i in reversed(range(len(self.weight_matrices))):
            # ∂b^(l)/∂Loss = Δ^(l) 
            bias_gradients[i] = np.sum(errors, axis=0) / batch_size
            # ∂W^(l)/∂Loss = Δ^(l) ⋅ (a^(l-1))^T + α ⋅ W^(l)
            weight_gradients[i] = np.dot(errors.T, activations[i]) / batch_size + self.alpha * self.weight_matrices[i]
            if i > 0:
                # Δ^(l-1) = (W^(l))^T ⋅ Δ^(l) ⊙ activation′(z^(l-1))
                errors = np.dot(errors, self.weight_matrices[i]) * self.activation[1](zs[i])
        return bias_gradients, weight_gradients


    def _clear(self):
        np.random.seed(self.random_state)
        self.bias_vectors = [np.zeros(layer) for layer in self.architecture[1:]]
        # W^(l) ~ U[-sqrt(6 / (n^(l-1) + n^(l))), sqrt(6 / (n^(l-1) + n^(l)))]
        self.weight_matrices = [
            np.random.uniform(
                -np.sqrt(6 / (self.architecture[layer_id - 1] + self.architecture[layer_id])),
                np.sqrt(6 / (self.architecture[layer_id - 1] + self.architecture[layer_id])),
                (self.architecture[layer_id], self.architecture[layer_id - 1])
            )
            for layer_id in range(1, len(self.architecture))
        ]


    def fit(self, features: np.ndarray, targets: np.ndarray):
        n_samples = len(targets)
        batch_size = min(self.batch_size, n_samples)
        self._clear()
        adam = self._AdamOptimizer(self)
        last_epoch_loss, no_improve_count = float('inf'), 0
        for epoch in range(self.max_iter):
            if self.shuffle:
                indices = np.arange(n_samples)
                np.random.shuffle(indices)
                features = features[indices]
                targets = targets[indices]
            epoch_loss = 0
            for batch_start in range(0, n_samples, batch_size):
                batch_features = features[batch_start : batch_start + batch_size]
                batch_targets = targets[batch_start : batch_start + batch_size]
                batch_zs, batch_activations = self._forward_pass(batch_features)
                one_hot_bt = np.zeros((batch_targets.shape[0], self.architecture[-1]))
                one_hot_bt[np.arange(batch_targets.shape[0]), batch_targets] = 1
                # Loss = -Σ y_c * log(ŷ_c)
                epoch_loss += -np.sum(one_hot_bt * np.log(batch_activations[-1] + self.epsilon))
                # Δ^(L) = ŷ - y
                errors = batch_activations[-1] - one_hot_bt
                bias_gradients, weight_gradients = self._backward_pass(errors, batch_zs, batch_activations)
                adam.update(weight_gradients, bias_gradients)
            epoch_loss /= n_samples
            if last_epoch_loss - epoch_loss < self.tol:
                no_improve_count += 1
                if no_improve_count >= self.n_iter_no_change:
                    if self.verbose:
                        print("\r" + " " * 80 + "\r", end='', flush=True)
                    return self
            else:
                no_improve_count = 0
            last_epoch_loss = epoch_loss
            if self.verbose:
                print(f"Epoch {epoch + 1} / {self.max_iter}, Loss: {epoch_loss:.6f}     \r", end='', flush=True)
        if self.verbose:
            print("\r" + " " * 80 + "\r", end='', flush=True)
        return self


    def _predict_probability(self, features: np.ndarray):
        activation = features
        for i in range(len(self.weight_matrices)):
            # z^(i) = W^(i) * a^(i-1) + b^(i)
            z = np.dot(activation, self.weight_matrices[i].T) + self.bias_vectors[i]
            activation = self.activation[0](z) if i < len(self.weight_matrices) - 1 else self._softmax(z)
        return activation


    def predict_probability(self, features: np.ndarray):
        is_single_vector = features.ndim == 1
        features = features.reshape(1, -1) if is_single_vector else features
        probabilities = self._predict_probability(features)
        return probabilities[0] if is_single_vector else probabilities


    def predict(self, features: np.ndarray):
        probabilities = self.predict_probability(features)
        return np.argmax(probabilities) if probabilities.ndim == 1 else np.argmax(probabilities, axis=1)
