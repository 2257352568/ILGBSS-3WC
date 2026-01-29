import heapq
import math
import warnings
from collections import Counter
from typing import List, Optional

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC


class GranularBall:
    """
    data: 第一列索引，最后一列标签
    """

    def __init__(self, data, center=None, purity=None, label=None, radius=None, efficiency_loss=None,
                 information_loss=None, lossF=None, **extra_params):
        self.data = data

        if center is None:
            self.center, self.label, self.purity, self.radius, self.efficiency, self.information, self.lossF = self.get_data(
                extra_params.get("unum"), extra_params.get("theta"))
            return

        self.center = center
        self.label = label
        self.purity = purity
        self.radius = radius
        self.efficiency = efficiency_loss
        self.information = information_loss
        self.lossF = lossF

    def get_data(self, unum, theta):
        count = Counter(self.data[:, -1])
        GB_num = sum(count.values())
        label = max(count, key=count.get)
        purity = count[label] / GB_num

        dataOnly = self.data[:, 1:-1]
        center = np.mean(dataOnly, axis=0)
        radius = np.mean(np.sum((dataOnly - center) ** 2, axis=1) ** 0.5)

        GB_proportion = GB_num / unum
        efficiency_loss = -GB_proportion * math.log(GB_proportion)

        label_ratios = {label: count[label] / GB_num for label in count}
        information_loss = -sum(p * math.log(p) for p in label_ratios.values() if p > 0)
        information_loss = information_loss * GB_proportion

        return center.tolist(), label, purity, radius, efficiency_loss, information_loss, theta * efficiency_loss + (
                1 - theta) * information_loss


class GBCluster:
    def __init__(self, cluster):
        self.cluster = cluster
        self.lossF = None
        self.canSplit = None
        self.delta = None
        self.preSplitGB = None
        self.efficiency = None
        self.information = None

    def __lt__(self, other):
        if not self.canSplit:
            return False
        if not other.canSplit:
            return True
        return self.delta < other.delta


class GBPreList:
    def __init__(self, data, lamda, theta):
        """data: 第一列索引，最后一列为标签"""
        self.data = data
        self.U_num = len(data)
        self.alpha = 0.5 / (1 + lamda)
        self.beta = 1 - self.alpha
        self.theta = theta

    def getGBData(self, cluster):
        count = Counter(self.data[cluster, -1])
        GB_num = sum(count.values())
        label = max(count, key=count.get)
        purity = count[label] / GB_num

        dataOnly = self.data[cluster, 1:-1]
        center = np.mean(dataOnly, axis=0)
        radius = np.mean(np.sum((dataOnly - center) ** 2, axis=1) ** 0.5)

        GB_proportion = GB_num / self.U_num
        efficiency_loss = -GB_proportion * math.log(GB_proportion)

        label_ratios = {label: count[label] / GB_num for label in count}
        information_loss = -sum(p * math.log(p) for p in label_ratios.values() if p > 0)
        information_loss = information_loss * GB_proportion

        return label, purity, center.tolist(), radius, efficiency_loss, information_loss

    def preSplit(self, gb: GBCluster):

        cluster = gb.cluster
        _, purity, _, _, efficiency, information = self.getGBData(cluster)
        gb.efficiency = efficiency
        gb.information = information
        gb.lossF = self.lossFunc(efficiency, information)

        if purity == 1:
            gb.canSplit = False
            return gb

        gb.canSplit = True

        newClusters = kmeans(self.data[cluster, :])
        gb.delta = -gb.lossF
        gb.preSplitGB = []
        for newCluster in newClusters:
            newGB = self.preSplit(GBCluster(newCluster))
            gb.delta += newGB.lossF
            gb.preSplitGB.append(newGB)

        return gb

    def train(self):
        cluster = [i for i in range(self.U_num)]

        gb = GBCluster(cluster)
        gb = self.preSplit(gb)
        curLoss = gb.lossF
        minLoss = curLoss
        resGBList = [gb]

        gbListHeap = []
        heapq.heappush(gbListHeap, gb)

        while gbListHeap[0].canSplit:
            curGB = heapq.heappop(gbListHeap)
            for newGB in curGB.preSplitGB:
                heapq.heappush(gbListHeap, newGB)
            curLoss = sum(gb.lossF for gb in gbListHeap)
            if curLoss <= minLoss:
                minLoss = curLoss
                resGBList = gbListHeap.copy()

        return resGBList

    def trainTest(self):
        cluster = [i for i in range(self.U_num)]
        gb = GBCluster(cluster)
        gb = self.preSplit(gb)
        gbList = [gb]

        level = 0

        breakFlag = True
        while breakFlag:
            breakFlag = False
            level += 1
            sumEfficiency = 0.0
            sumInformation = 0.0
            sumLossF = 0.0
            gbNum = len(gbList)
            newGBList = []
            for i in range(gbNum):
                sumEfficiency += gbList[i].efficiency
                sumInformation += gbList[i].information
                sumLossF += gbList[i].lossF
                if gbList[i].canSplit:
                    newGBList.extend(gbList[i].preSplitGB)
                    breakFlag = True
                else:
                    newGBList.append(gbList[i])
            gbList = newGBList

            print("level:", level, "num:", gbNum, "sumEfficiency:", sumEfficiency, "sumInformation:", sumInformation,
                  "sumLossF:", sumLossF)

    def lossFunc(self, efficiency, information):
        return ((1 - self.theta) * information) + self.theta * efficiency


def calculateCenters(data):
    data_list = data.tolist()
    data = pd.DataFrame(data_list)
    avg_df = data.groupby(list(data.keys())[-1]).mean()
    avg_np = np.array(avg_df)
    return avg_np


def kmeans(data):
    """data: 第一列索引，最后一列为标签"""
    clusterIDList = []
    centers = calculateCenters(data[:, 1:])

    labelNum = len(centers)
    objectNum = len(data)

    distance = np.empty(shape=[labelNum, objectNum])
    for i in range(labelNum):
        distance[i] = np.sum((data[:, 1:-1] - centers[i]) ** 2, axis=1) ** 0.5
    dataClusterList = np.argmin(distance, axis=0).tolist()

    for i in set(dataClusterList):
        get = [index for index, value in enumerate(dataClusterList) if value == i]
        clusterIDList.append(data[get, 0].astype(int).tolist())

    if len(clusterIDList) == 1:
        labels = data[:, -1]
        unique_labels, counts = np.unique(labels, return_counts=True)
        min_label_idx = np.argmin(counts)
        min_label = unique_labels[min_label_idx]
        mask = (data[:, -1] == min_label)
        min_indices = data[mask, 0].astype(int).tolist()
        selected = [min_indices[0]]
        other = data[:, 0].astype(int).tolist()
        other.remove(selected[0])
        clusterIDList2 = [selected, other]
        return clusterIDList2

    return clusterIDList


class GBModel:
    def __init__(self, lamda=1, theta=0.3, testFlag=False):
        self.GBList: Optional[List[GranularBall]] = None
        self.lamda = lamda
        self.theta = theta
        self.testFlag = testFlag
        self.alpha = 0.5 / (1 + self.lamda)
        self.beta = 1 - self.alpha

    def fit(self, attributes, labels):
        dataset = np.column_stack((attributes, labels))

        UNum = len(dataset)
        if UNum == 0:
            return []

        # 加索引
        id_dataset = [i for i in range(len(dataset))]
        dataset = np.insert(dataset, 0, id_dataset, axis=1)

        gb_model = GBPreList(dataset, self.lamda, self.theta)

        if self.testFlag:
            gb_model.trainTest()
            return []

        GBClusterList = gb_model.train()

        GBList = []

        for cluster in (gb.cluster for gb in GBClusterList):
            label, purity, center, radius, efficiency, information = gb_model.getGBData(cluster)
            GBList.append(GranularBall(dataset[cluster, :], center, purity, label, radius, efficiency, information,
                                       self.lossFunc(efficiency, information)))

        self.GBList = GBList

    def predict(self, X):
        if self.GBList is None:
            return [0]
        predictions = []
        X_np = np.array(X)
        centers = np.array([gb.center for gb in self.GBList])
        distances = cdist(X_np, centers, metric='euclidean')
        inf = np.array([gb.information for gb in self.GBList])
        eff = np.array([gb.efficiency for gb in self.GBList])

        hd = distances / eff + inf
        min_indices = np.argmin(hd, axis=1)

        for id in min_indices:
            predictions.append(self.GBList[id].label)

        return predictions

    def incremental_fit(self, attributes, labels):
        if self.GBList is None:
            self.fit(attributes, labels)
            return

        unum = sum(len(gb.data) for gb in self.GBList)

        for i in range(len(attributes)):
            y = labels[i]
            x = np.array(attributes[i])
            centers = np.array([gb.center for gb in self.GBList])
            id = np.argmin(np.linalg.norm(centers - x, axis=1))
            pre_gb = self.GBList[id]
            signal_data = np.append(x, y)
            signal_data = np.insert(signal_data, 0, unum + i)
            new_data = np.vstack([pre_gb.data, signal_data])

            fuse_gb = GranularBall(new_data, unum=unum + i + 1, theta=self.theta)

            if self.alpha < pre_gb.purity < self.beta:
                newClusters = kmeans(new_data)
                split_gb1 = GranularBall(new_data[np.isin(new_data[:, 0], newClusters[0]), :], unum=unum + i + 1, theta=self.theta)
                split_gb2 = GranularBall(new_data[np.isin(new_data[:, 0], newClusters[0]), :], unum=unum + i + 1, theta=self.theta)
                if split_gb1.lossF + split_gb2.lossF > fuse_gb.lossF:
                    self.GBList[id] = fuse_gb
                else:
                    self.GBList[id] = split_gb1
                    self.GBList.append(split_gb2)
            elif pre_gb.label == y:
                self.GBList[id] = fuse_gb
            else:
                signal_gb = GranularBall(signal_data.reshape(1, -1), unum=unum + i + 1, theta=self.theta)
                if signal_gb.lossF + pre_gb.lossF > fuse_gb.lossF:
                    self.GBList[id] = fuse_gb
                else:
                    self.GBList.append(signal_gb)

    def lossFunc(self, efficiency, information):
        return ((1 - self.theta) * information) + self.theta * efficiency


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    df = pd.read_csv('datasets/Website Phishing(1353,9).csv')

    scaler = MinMaxScaler()
    scaledAttributes = scaler.fit_transform(df.iloc[:, :-1].values)
    labels = df.iloc[:, -1].values

    X_train, X_test, y_train, y_test = train_test_split(scaledAttributes, labels, test_size=0.3, random_state=0)

    gb_model = GBModel(theta=0.2)

    X_batches = np.array_split(X_train, 100)
    y_batches = np.array_split(y_train, 100)

    for idx, (X_batch, y_batch) in enumerate(zip(X_batches, y_batches), start=1):
        gb_model.incremental_fit(X_batch, y_batch)

        y_pred = gb_model.predict(X_test)

        print(f"批次:{idx},分类准确率:", accuracy_score(y_test, y_pred))

    svm_classifier = SVC(kernel='linear')
    svm_classifier.fit(X_train, y_train)
    y_pred = svm_classifier.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f'svm分类准确率: {accuracy}')
