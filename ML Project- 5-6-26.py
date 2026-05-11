import marimo

__generated_with = "0.23.4"
app = marimo.App(width="medium")


@app.cell
def _():
    import glob
    import marimo as mo
    import pandas as pd 
    import os
    import lightgbm as lgb
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_squared_error, r2_score
    import plotly.express as px
    import numpy as np

    return lgb, mean_squared_error, np, pd, px, r2_score, train_test_split


@app.cell
def _(pd):
    Training_WithDO = pd.read_csv("C:/Users/thema/Downloads/ArgoDataSet-NorthEast-3Year/Training-WithDO.csv")
    Prediction_NoDO = pd.read_csv("C:/Users/thema/Downloads/ArgoDataSet-NorthEast-3Year/Prediction-NoDO.csv")
    #print("Total rows:", len(data))
    #print("Unique locations:", data[["LATITUDE (degree_north)", "LONGITUDE (degree_east)"]].drop_duplicates().shape[0])
    return Prediction_NoDO, Training_WithDO


@app.cell
def _(Training_WithDO, lgb, train_test_split):
    # Define your target
    from sklearn.ensemble import RandomForestRegressor

    target = "DOX2_ADJUSTED (micromole/kg)"

    # Define your feature columns (drop target and any non-numeric/irrelevant columns)
    features = [
        "PRES_ADJUSTED (decibar)",
        "TEMP_ADJUSTED (degree_Celsius)",
        "PSAL_ADJUSTED (psu)",
    ]

    X = Training_WithDO[features]
    y = Training_WithDO[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    model = lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        random_state=42
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)]
    )
    return X_test, features, model, y_test


@app.cell
def _(
    Prediction_NoDO,
    X_test,
    features,
    mean_squared_error,
    model,
    np,
    r2_score,
    y_test,
):
    Prediction_NoDO["DOX2_PREDICTED (micromole/kg)"] = model.predict(Prediction_NoDO[features])
    y_pred_test = model.predict(X_test)

    print("R²:", r2_score(y_test, y_pred_test))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_test)))
    return (y_pred_test,)


@app.cell
def _(features, model, pd, px):
    importance = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)

    fig = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Feature Importance for DO Prediction",
        color="Importance",
        color_continuous_scale="Viridis"
    )
    fig.show()
    return


@app.cell
def _(Prediction_NoDO, px):
    sal_bins = {
        "Low Salinity (0-32 PSU)": (0, 32),
        "Medium Salinity (33-37 PSU)": (33, 37),
        "High Salinity (33-37 PSU)": (37, 100)
    }

    for sallayer_name, (min_s, max_s) in sal_bins.items():
        sal_data = Prediction_NoDO[
            (Prediction_NoDO["PSAL_ADJUSTED (psu)"] >= min_s) & 
            (Prediction_NoDO["PSAL_ADJUSTED (psu)"] < max_s)
        ].sample(n=1000, replace = True, random_state=42)

        figsal = px.scatter_geo(
            sal_data,
            lat="LATITUDE (degree_north)",
            lon="LONGITUDE (degree_east)",
            color="DOX2_PREDICTED (micromole/kg)",
            color_continuous_scale="Blues",
            range_color=[100, 300],
            title=f"Predicted DO - {sallayer_name}",
        )

        figsal.update_layout(
                showlegend=False,
                geo=dict(
                    lataxis_range=[15, 60],
                    lonaxis_range=[-100, 0],
                    showland=True,
                    landcolor="lightgray",
                    showocean=True,
                    oceancolor="White",
                    showcoastlines=True,
                    coastlinecolor="white"
                ))
        figsal.show()
    return


@app.cell
def _(Prediction_NoDO, go):
    from plotly.subplots import make_subplots

    depth_bins = {
        "Surface (0-50 dbar)": (0, 50),
        "Mid Water (50-500 dbar)": (50, 500),
        "Deep (500+ dbar)": (500, 9999)
    }

    seasons = ["Winter", "Spring", "Summer", "Fall"]

    # 3 rows (depth) x 4 cols (seasons)
    fig6 = make_subplots(
        rows=3, cols=4,
        subplot_titles=[f"{season} - {layer}" for layer in depth_bins.keys() for season in seasons],
        specs=[[{"type": "geo"}] * 4] * 3
    )

    for row, (layer_name, (min_p, max_p)) in enumerate(depth_bins.items(), start=1):
        for col, season in enumerate(seasons, start=1):
            layer_data = Prediction_NoDO[
                (Prediction_NoDO["PRES_ADJUSTED (decibar)"] >= min_p) &
                (Prediction_NoDO["PRES_ADJUSTED (decibar)"] < max_p) &
                (Prediction_NoDO["SEASON"] == season)
            ]

            if len(layer_data) < 100:
                print(f"Skipping {season} - {layer_name}")
                continue

            sample_size = min(1000, len(layer_data))
            layer_data = layer_data.sample(n=sample_size, random_state=42)

            fig6.add_trace(
                go.Scattergeo(
                    lat=layer_data["LATITUDE (degree_north)"],
                    lon=layer_data["LONGITUDE (degree_east)"],
                    mode="markers",
                    marker=dict(
                        color=layer_data["DOX2_PREDICTED (micromole/kg)"],
                        colorscale="R",
                        cmin=100,
                        cmax=300,
                        size=4,
                        opacity=0.5,
                        showscale=True if (row == 1 and col == 1) else False
                    ),
                    name=f"{season} - {layer_name}"
                ),
                row=row, col=col
            )

            fig6.update_geos(
                lataxis_range=[15, 60],
                lonaxis_range=[-100, 0],
                showland=True,
                landcolor="lightgray",
                showocean=True,
                oceancolor="White",
                showcoastlines=True,
                row=row, col=col
            )

    fig6.update_layout(
        height=900,
        width=1600,
        title="Predicted DO by Depth Layer and Season",
        showlegend=False
    )

    fig6.show()
    return


@app.cell
def _(Prediction_NoDO, Training_WithDO):
    import plotly.graph_objects as go

    # sample both datasets
    noDO_summer = Prediction_NoDO[Prediction_NoDO["SEASON"] == "Spring"].sample(n=1000, random_state=42)
    DO_summer = Training_WithDO [Training_WithDO ["SEASON"] == "Spring"].sample(n=1000, random_state=42)

    fig8 = go.Figure()

    # first layer - predicted (no DO dataset) - circles
    fig8.add_trace(go.Scattergeo(
        lat=noDO_summer["LATITUDE (degree_north)"],
        lon=noDO_summer["LONGITUDE (degree_east)"],
        mode="markers",
        marker=dict(
            symbol="hexagon",
            size=9,
            opacity=0.5,  # see through!
            color=noDO_summer["DOX2_PREDICTED (micromole/kg)"],
            colorscale="Agsunset",
            cmin=100,  
            cmax=300, 
            showscale=True,
            colorbar=dict(title="Predicted DO", x=1.0)
        ),
        #name="Predicted DO"
    ))

    # second layer - actual measured DO - squares
    fig8.add_trace(go.Scattergeo(
        lat=DO_summer["LATITUDE (degree_north)"],
        lon=DO_summer["LONGITUDE (degree_east)"],
        mode="markers",
        marker=dict(
            symbol="hexagon2",
            size=9,
            opacity=0.45,  # see through!
            color=DO_summer["DOX2_ADJUSTED (micromole/kg)"],
            colorscale="Blues",  # different colorscale to distinguish
            cmin=100,  
            cmax=300, 
            showscale=True,
            colorbar=dict(title="Actual DO", x=1.2)
        ),
       # name="Actual DO"
    ))

    fig8.update_layout(
        showlegend=False,
        title="Predicted vs Actual Dissolved Oxygen - Spring",
        geo=dict(
            lataxis_range=[15, 60],
            lonaxis_range=[-100, 0],
            showland=True,
            landcolor="lightgray",
            showocean=True,
            oceancolor="White",
            showcoastlines=True,
            coastlinecolor="white"
        )
    )

    fig8.show()
    return (go,)


@app.cell
def _(X_test, mean_squared_error, np, px, r2_score, y_pred_test, y_test):
    # parity plot - actual vs predicted on TEST SET
    y_true = np.array(y_test).flatten()
    y_pred = np.array(y_pred_test).flatten()


    n = 5000  # choose something manageable
    idx = np.random.choice(len(y_test), size=n, replace=False)

    figP = px.scatter(
        x= y_true[idx],
        y = y_pred[idx],
        labels={
            "x": "Actual DO (micromole/kg)",
            "y": "Predicted DO (micromole/kg)"
        },
        title="Parity Plot - Actual vs Predicted Dissolved Oxygen",
        opacity=0.3
    )

    print("R²:", r2_score(y_test, y_pred_test))      # compares actual vs predicted
    print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_test)))

    # add the perfect fit line (1:1 line)
    figP.add_scatter(
        x=[y_test.min(), y_test.max()],
        y=[y_test.min(), y_test.max()],
        mode="lines",
        line=dict(color="red", dash="dash"),
        name="Perfect Fit"
    )


    figP.update_layout(
        width=600,
        height=600,
        xaxis=dict(scaleanchor="y"),
        yaxis=dict(scaleratio=1)
    )

    figP.update_xaxes(scaleanchor="y", scaleratio=1)

    figP.show()

    residuals = y_true - y_pred

    figR = px.scatter(
        x=X_test["TEMP_ADJUSTED (degree_Celsius)"],
        y=residuals,
        opacity=0.3,
        labels={
            "x": "Temperature",
            "y": "Residual"
        },
        title="Residuals vs Temperature"
    )

    figR.update_layout(
        width=600,
        height=600,
        xaxis=dict(scaleanchor="y"),
        yaxis=dict(scaleratio=1)
    )

    figR.show()

    figR1 = px.scatter(
        x=X_test["PRES_ADJUSTED (decibar)"],
        y=residuals,
        opacity=0.3,
        labels={
            "x": "Pressure",
            "y": "Residual"
        },
        title="Residuals vs Pressure"
    )

    figR1.update_layout(
        width=600,
        height=600,
        xaxis=dict(scaleanchor="y"),
        yaxis=dict(scaleratio=1)
    )

    figR1.show()

    figR2 = px.scatter(
        x=X_test["PSAL_ADJUSTED (psu)"],
        y=residuals,
        opacity=0.3,
        labels={
            "x": "Salinity",
            "y": "Residual"
        },
        title="Residuals vs PSal"
    )

    figR2.update_layout(
        width=600,
        height=600,
        xaxis=dict(scaleanchor="y"),
        yaxis=dict(scaleratio=1)
    )

    figR2.show()
    return


if __name__ == "__main__":
    app.run()
