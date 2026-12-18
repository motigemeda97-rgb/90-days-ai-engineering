
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

X = [
    [1, 40], [2, 45], [3, 50], [4, 55],
    [5, 70], [6, 75], [7, 85], [8, 90],
    [2, 42], [3, 48], [6, 78], [7, 88]
]

y = [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

for k in [1, 3, 5, 7]:
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"K={k}, Accuracy={accuracy:.2f}")
