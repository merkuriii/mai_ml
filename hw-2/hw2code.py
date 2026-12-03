import numpy as np
from collections import Counter


def find_best_split(feature_vector, target_vector):
    feature_vector = np.asarray(feature_vector, dtype=np.float64)
    target_vector = np.asarray(target_vector)

    order = np.argsort(feature_vector, kind="mergesort")
    x_sorted = feature_vector[order]
    y_sorted = target_vector[order]

    # Границы между различными соседними значениями признака
    diff_mask = x_sorted[1:] != x_sorted[:-1]
    if not np.any(diff_mask):
        return np.array([]), np.array([]), None, None

    thresholds = ((x_sorted[1:] + x_sorted[:-1]) / 2.0)[diff_mask]

    n = len(y_sorted)
    # Кумулятивные суммы единиц в левой части для всех позиций 1..n-1
    cum_ones = np.cumsum(y_sorted)[:-1]
    left_sizes = np.arange(1, n, dtype=np.float64)
    right_sizes = n - left_sizes

    total_ones = cum_ones[-1] if n > 0 else 0
    right_ones = total_ones - cum_ones

    p1_l = cum_ones / left_sizes
    p0_l = 1.0 - p1_l
    h_l = 1.0 - p1_l ** 2 - p0_l ** 2

    p1_r = right_ones / right_sizes
    p0_r = 1.0 - p1_r
    h_r = 1.0 - p1_r ** 2 - p0_r ** 2

    ginis_all = -(left_sizes / n) * h_l - (right_sizes / n) * h_r
    ginis = ginis_all[diff_mask]

    best_idx = int(np.argmax(ginis))
    threshold_best = float(thresholds[best_idx])
    gini_best = float(ginis[best_idx])

    return thresholds, ginis, threshold_best, gini_best


class DecisionTree:
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        n_samples = len(sub_y)
        majority_class = Counter(sub_y).most_common(1)[0][0]

        reach_max_depth = self._max_depth is not None and depth >= self._max_depth
        small_split = self._min_samples_split is not None and n_samples < self._min_samples_split

        if np.all(sub_y == sub_y[0]) or reach_max_depth or small_split:
            node["type"] = "terminal"
            node["class"] = majority_class
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]

            if feature_type == "real":
                feature_vector = sub_X[:, feature]
            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                ratio = {}
                for key, current_count in counts.items():
                    current_click = clicks.get(key, 0)
                    ratio[key] = current_click / current_count
                sorted_categories = [
                    k for k, _ in sorted(ratio.items(), key=lambda item: item[1])
                ]
                categories_map = {
                    cat: idx for idx, cat in enumerate(sorted_categories)
                }
                feature_vector = np.array(
                    [categories_map[x] for x in sub_X[:, feature]]
                )
            else:
                raise ValueError

            _, _, threshold, gini = find_best_split(feature_vector, sub_y)
            if threshold is None or gini is None:
                continue

            candidate_split = feature_vector < threshold
            if self._min_samples_leaf is not None:
                if (
                    np.sum(candidate_split) < self._min_samples_leaf
                    or np.sum(np.logical_not(candidate_split)) < self._min_samples_leaf
                ):
                    continue

            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = candidate_split

                if feature_type == "real":
                    threshold_best = threshold
                elif feature_type == "categorical":
                    threshold_best = [
                        cat for cat, idx in categories_map.items() if idx < threshold
                    ]
                else:
                    raise ValueError

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = majority_class
            return

        node["type"] = "nonterminal"
        node["feature_split"] = feature_best
        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self._feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError

        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(
            sub_X[np.logical_not(split)],
            sub_y[np.logical_not(split)],
            node["right_child"],
            depth + 1,
        )

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]
        if self._feature_types[feature] == "real":
            if x[feature] < node["threshold"]:
                return self._predict_node(x, node["left_child"])
            return self._predict_node(x, node["right_child"])
        elif self._feature_types[feature] == "categorical":
            if x[feature] in node["categories_split"]:
                return self._predict_node(x, node["left_child"])
            return self._predict_node(x, node["right_child"])
        else:
            raise ValueError

    def fit(self, X, y):
        self._tree = {}
        self._fit_node(X, y, self._tree, depth=0)

    def predict(self, X):
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)
