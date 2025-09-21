models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(random_state=42, n_jobs=-1),
    "Best SVR": best_svr_model
}

results = {}

for name, model in models.items():
    if name != "Best SVR":
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    else:
        y_pred = model.predict(X_test)
        
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    results[name] = {"MSE": mse, "R2": r2}
