import numpy, sys


def gini(targetBins: numpy.ndarray, total: int):
    probabilities = targetBins / total
    return 1 - numpy.sum(probabilities ** 2)


def entropy(targetBins: numpy.ndarray, total: int):
    probabilities = targetBins / total
    logProbabilities = numpy.where(probabilities == 0, 1e-9, probabilities)
    return -numpy.sum(logProbabilities * numpy.log2(logProbabilities + 1e-9))


class DecisionTree:
    class _Node:
        def __init__(self, feature: int, value: float, lower, higher):
            self.feature, self.value, self.lower, self.higher = feature, value, lower, higher

    class _Split:
        def __init__(self, feature: int, idx: int, value: float, critValue: float):
            self.feature, self.idx, self.value, self.critValue = feature, idx, value, critValue

    def _weighted(lowerTargetBins: numpy.ndarray, higherTargetBins: numpy.ndarray, indexFunction):
        lowerTotal, higherTotal = lowerTargetBins.sum(), higherTargetBins.sum()
        valueLower = indexFunction(lowerTargetBins, lowerTotal)
        valueHigher = indexFunction(higherTargetBins, higherTotal)
        return (lowerTotal * valueLower + higherTotal * valueHigher) / (lowerTotal + higherTotal)
    
    def _train(self, indexesSoa: list[numpy.ndarray], currentDepth: int):
        size = len(indexesSoa[0])
        currentBins = numpy.bincount(self._targets[indexesSoa[0]])
        if currentDepth == self.maxDepth or size <= self.minLeafSize or currentBins.max() == size:
            return currentBins.argmax()
        bestSplit = DecisionTree._Split(0, 0, 0, self.metric(currentBins, currentBins.sum()))
        for feature in range(len(indexesSoa)):
            idx = self.minLeafSize
            while idx <= size - self.minLeafSize:
                splitValue = numpy.average(self._features[indexesSoa[feature][idx - 1 : idx + 1], feature])
                idx = numpy.sum(self._features[indexesSoa[feature], feature] <= splitValue)
                if idx == size:
                    break
                lowerTargetBins = numpy.bincount(self._targets[indexesSoa[feature][:idx]])
                higherTargetBins = numpy.bincount(self._targets[indexesSoa[feature][idx:]])
                critValue = DecisionTree._weighted(lowerTargetBins, higherTargetBins, self.metric)
                if critValue < bestSplit.critValue:
                    bestSplit = DecisionTree._Split(feature, idx, splitValue, critValue)
                idx += 1
        if bestSplit.idx == 0:
            return currentBins.argmax()
        self._moveFlags[indexesSoa[bestSplit.feature][:bestSplit.idx]] = True
        self._moveFlags[indexesSoa[bestSplit.feature][bestSplit.idx:]] = False
        for f in range(len(indexesSoa)):
            if f == bestSplit.feature:
                continue
            original = indexesSoa[f].copy()
            lowerMask = self._moveFlags[original]
            indexesSoa[f][:bestSplit.idx] = original[lowerMask]
            indexesSoa[f][bestSplit.idx:] = original[~lowerMask]
        lower = self._train([array[:bestSplit.idx] for array in indexesSoa], currentDepth + 1)
        higher = self._train([array[bestSplit.idx:] for array in indexesSoa], currentDepth + 1)
        return DecisionTree._Node(bestSplit.feature, bestSplit.value, lower, higher)

    def __init__(self, features: numpy.ndarray, targets: numpy.ndarray, metric, maxDepth = sys.maxsize, minLeafSize = 1):
        self.metric, self.maxDepth, self.minLeafSize = metric, maxDepth, minLeafSize
        self._features, self._targets, self._moveFlags = features, targets, numpy.zeros(len(targets), dtype=bool)
        self.root = self._train([numpy.argsort(features[:, col]) for col in range(features.shape[1])], 0)
        self._moveFlags, self._features, self._targets = None, None, None

    def predict(self, features: numpy.ndarray):
        current: DecisionTree._Node = self.root
        while isinstance(current, DecisionTree._Node):
            current = current.lower if features[current.feature] <= current.value else current.higher
        return current
