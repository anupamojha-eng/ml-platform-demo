import mlflow
import xgboost as xgb
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=1000, n_features=10, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X,y, test_size=0.2)

mlflow.set_experiment("test-run")
with mlflow.start_run():
	model = xgb.XGBClassifier(n_estimators=100, max_depth=4)
	model.fit(X_train, y_train)
	acc = model.score(X_val, y_val)
	mlflow.log_metric("accuracy", acc)
	mlflow.xgboost.log_model(model, "model")
	print(f"Accuracy: {acc: .4f}")
