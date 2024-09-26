import math, time, os
from copy import deepcopy



class Node:
    def __init__(self, id, x, y):
        self.id = id
        self.x = x
        self.y = y


class Cluster:
    def __init__(self, value, left, right, all):
        self.value = value
        self.left = left
        self.right = right
        self.all = all
        self.prevNearest = None
        self.prevNearestDistance = math.inf


def getDataSet(filename: str):
    data = list()
    with open(filename, "rt") as file:
        for idx, line in enumerate(file):
            x, y = map(float, line.strip().split(";"))
            data.append(Cluster(0, None, None, [Node(idx, x, y)]))
    return data


def normalizeDataset(data: list[Cluster]):
    maxX, minX, maxY, minY = -math.inf, math.inf, -math.inf, math.inf
    for cluster in data:
        maxX = max(maxX, cluster.all[0].x)
        minX = min(minX, cluster.all[0].x)
        maxY = max(maxY, cluster.all[0].y)
        minY = min(minY, cluster.all[0].y)
    for cluster in data:
        cluster.all[0].x = (cluster.all[0].x - minX) / (maxX - minX)
        cluster.all[0].y = (cluster.all[0].y - minY) / (maxY - minY)
    return data


def standardizeDataset(data: list[Cluster]):
    avgX = sum(map(lambda c: c.all[0].x, data)) / len(data)
    avgY = sum(map(lambda c: c.all[0].y, data)) / len(data)
    stdX = math.sqrt(sum(map(lambda c: (c.all[0].x - avgX) ** 2, data)) / len(data))
    stdY = math.sqrt(sum(map(lambda c: (c.all[0].y - avgY) ** 2, data)) / len(data))
    for cluster in data:
        cluster.all[0].x = (cluster.all[0].x - avgX) / stdX
        cluster.all[0].y = (cluster.all[0].y - avgY) / stdY
    return data


def singleLinkage(a: Cluster, b: Cluster, distanceFunc):
    minDistance = math.inf
    for nodeA in a.all:
        for nodeB in b.all:
            distance = distanceFunc(nodeA, nodeB)
            minDistance = min(minDistance, distance)
    return minDistance


def completeLinkage(a: Cluster, b: Cluster, distanceFunc):
    maxDistance = -math.inf
    for nodeA in a.all:
        for nodeB in b.all:
            distance = distanceFunc(nodeA, nodeB)
            maxDistance = max(maxDistance, distance)
    return maxDistance


def manhattanDistance(nodeA: Node, nodeB: Node):
    return abs(nodeA.x - nodeB.x) + abs(nodeA.y - nodeB.y)


def euclideanDistance(nodeA: Node, nodeB: Node):
    return math.sqrt((nodeA.x - nodeB.x) ** 2 + (nodeA.y - nodeB.y) ** 2)


def cosineDistance(nodeA: Node, nodeB: Node):
    dot = nodeA.x * nodeB.x + nodeA.y * nodeB.y
    magA = math.sqrt(nodeA.x ** 2 + nodeA.y ** 2)
    magB = math.sqrt(nodeB.x ** 2 + nodeB.y ** 2)
    return 1 - (dot / (magA * magB))


def clusterize(data: list[Cluster], linkageFunc, distanceFunc, clusterCount: int = 1):
    start, originalClusters = time.time(), len(data)
    while len(data) > clusterCount:
        print(f"Iterations: {originalClusters - len(data)} / {originalClusters}, elapsed ({time.time() - start:.3f}s)", end='\r')
        a, b, minDist = 0, 1, math.inf
        if data[0].prevNearest is None:
            for i in range(len(data)):
                for j in range(i + 1, len(data)):
                    distance = linkageFunc(data[i], data[j], distanceFunc)
                    if distance < minDist:
                        minDist = distance
                        a, b = i, j
                    if distance < data[a].prevNearestDistance:
                        data[a].prevNearestDistance = distance
                        data[a].prevNearest = b
                    if distance < data[b].prevNearestDistance:
                        data[b].prevNearestDistance = distance
                        data[b].prevNearest = a
        else:
            for i in range(len(data)):
                distance = data[i].prevNearestDistance
                if distance < minDist:
                    minDist = distance
                    a, b = i, data[i].prevNearest
        clusterA = data[a]
        clusterB = data[b]
        del data[max(a, b)]
        del data[min(a, b)]
        data.append(Cluster(minDist, clusterA, clusterB, clusterA.all + clusterB.all))
        for i in range(len(data)):
            if data[i].prevNearest == a or data[i].prevNearest == b or data[i].prevNearest is None:
                data[i].prevNearestDistance = math.inf
                for j in range(len(data)):
                    if j == i:
                        continue
                    distance = linkageFunc(data[i], data[j], distanceFunc)
                    if data[i].prevNearestDistance > distance:
                        data[i].prevNearestDistance = distance
                        data[i].prevNearest = j
            else:
                data[i].prevNearest -= int(data[i].prevNearest > a) + int(data[i].prevNearest > b)
    return data



if __name__ == '__main__':
    distances = [
        ('man', manhattanDistance),
        ('euc', euclideanDistance),
        ('cos_norm', cosineDistance, normalizeDataset),
        ('cos_std', cosineDistance, standardizeDataset),
    ]
    linkages = [
        ('single', singleLinkage),
        ('complete', completeLinkage)
    ]
    for something in os.walk("data/ml02/original/"):
        for file in something[2]:
            originalData = getDataSet(f"{something[0]}{file}")
            x_coords = list(map(lambda cl: cl.all[0].x, originalData))
            y_coords = list(map(lambda cl: cl.all[0].y, originalData))
            clusters = [0] * len(originalData)
            for linkage in linkages:
                for distanceOp in distances:
                    print(f"Clustering {file[:-4]}_{distanceOp[0]}_{linkage[0]}")
                    data = deepcopy(originalData)
                    if len(distanceOp) == 3:
                        data = distanceOp[2](data)
                    data = clusterize(data, linkage[1], distanceOp[1])
                    for num in range(2, 6):
                        data = sorted(data, key=lambda x: x.value)
                        if data[-1].left is None:
                            break
                        data = data[:-1] + [data[-1].left, data[-1].right]
                        for idx, cluster in enumerate(data):
                            for node in cluster.all:
                                clusters[node.id] = idx
                        with open(f"data/ml02/clustered/{file[:-4]}_{num}_{distanceOp[0]}_{linkage[0]}.csv", "wt") as out:
                            for i in range(len(x_coords)):
                                out.write(f"{x_coords[i]};{y_coords[i]};{clusters[i]}\n")
                    print(f"Finished clustering {file[:-4]}_{distanceOp[0]}_{linkage[0]}{' ' * 20}")
