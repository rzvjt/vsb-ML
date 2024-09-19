from collections import defaultdict
from copy import deepcopy



class Data:
    def __init__(self, itemMap, frequencyMap, total, maxNumber):
        self.itemMap = itemMap
        self.frequencyMap = frequencyMap
        self.total = total
        self.maxNumber = maxNumber


def getData(filename: str):
    itemMap, frequencyMap = defaultdict(lambda:set()), defaultdict(lambda:0)
    total, maxNumber = 0, 0
    with open(filename, "rt") as file:
        for line in file:
            items = tuple(map(int, line.strip().split(" ")))
            for item in items:
                maxNumber = max(maxNumber, item)
                itemMap[item].add(items)
            frequencyMap[items] += 1
            total += 1
    return Data(itemMap, frequencyMap, total, maxNumber)


def getSupport(data: Data, tup: tuple):
    currentTakeSet: set = deepcopy(data.itemMap[tup[0]])
    for item in tup:
        currentTakeSet &= data.itemMap[item]
    return sum(map(lambda x: data.frequencyMap[x], currentTakeSet)) / data.total


def iterate(data: Data, current: tuple, nextNumber: int, minSupport: float):
    if nextNumber > data.maxNumber:
        return
    yield from iterate(data, current, nextNumber + 1, minSupport)
    currentTake = current + (nextNumber,)
    if getSupport(data, currentTake) >= minSupport:
        yield currentTake
        yield from iterate(data, currentTake, nextNumber + 1, minSupport)


def reportData(data: Data, minSupport: float, minConfidence: float):
    print(f"(min support: {minSupport}, min confidence {minConfidence}):")
    sizeCounts = [0] * (data.maxNumber + 1)
    tuples = list()
    for tup in iterate(data, (), 1, minSupport):
        tuples.append(tup)
        sizeCounts[len(tup)] += 1
    print("Number of patterns with sufficient support:")
    maxElemCount = 0
    for idx, count in enumerate(sizeCounts):
        if count > 0:
            maxElemCount = idx
            print(f"  {idx} element: {count}")
    print("Patterns with sufficient confidence:")
    tuples = list(filter(lambda x: len(x) == maxElemCount, tuples))
    for tup in tuples:
        for i in range(maxElemCount):
            base = tup[0:i] + tup[i+1:]
            confidence = getSupport(data, tup) / getSupport(data, base)
            if confidence >= minConfidence:
                print(f"  {base} -> {tup[i]} (conf={confidence:.2f})")
    print()



if __name__ == '__main__':
    data: Data = getData("data/ml01/itemsets_test.dat")
    print("Data report for Test", end=" ")
    reportData(data, 0.25, 0.5)
    print("Data report for Test", end=" ")
    reportData(data, 0.15, 0.5)
