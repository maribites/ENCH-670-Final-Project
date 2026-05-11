import marimo

__generated_with = "0.23.4"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ##Machine Learning Project: Predicting Dissolved Oxygen using Argo Float Data
    Firstly, you'll want to import the following packages below. Package Uses: Pandas, Lightgbm, Sklearn, NumPy} Running and Evaluating the machine learning model. marimo, os, global (glob) } Importing data, general running, and accessing folders. Plotly } Interactive plots and subplots.
    """)
    return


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
    from plotly.subplots import make_subplots
    import numpy as np

    return (
        lgb,
        make_subplots,
        mean_squared_error,
        mo,
        np,
        pd,
        px,
        r2_score,
        train_test_split,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Before you begin, you'll want to open the DataHygiene file that comes in tandem with this file. In the datahygiene file, you can create two datasets- one with dissolved oxygen, for training and testing your model, and one without dissolved oxygen for having your model make predictions.

    The comments are to help make sure that your data is parsing into the software. Feel free to run them if your PC is getting stuck.
    """)
    return


@app.cell
def _(pd):
    Training_WithDO = pd.read_csv("C:/Users/thema/Downloads/ArgoDataSet-NorthEast-3Year/Training-WithDO.csv")
    Prediction_NoDO = pd.read_csv("C:/Users/thema/Downloads/ArgoDataSet-NorthEast-3Year/Prediction-NoDO.csv")
    #print("Total rows:", len(data))
    #print("Unique locations:", data[["LATITUDE (degree_north)", "LONGITUDE (degree_east)"]].drop_duplicates().shape[0])
    return Prediction_NoDO, Training_WithDO


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Here, we also tried to use RandomForest for our model, but we found that it was too labor intensive for our laptops, and took a great deal of memory, so we stuck with LightGBM.

    In the cell below, we defined our target label, and our subsequent features, and told the model to train on the dataset containing dissolved oxygen data. At the end, we had the model predict values based on the DO-containing dataset. This was for parity and residual plots to evaluate bias and error.
    """)
    return


@app.cell
def _(Training_WithDO, lgb, train_test_split):
    #Define your target
    #from sklearn.ensemble import RandomForestRegressor

    target = "DOX2_ADJUSTED (micromole/kg)"

    # Defining Features
    features = [
        "PRES_ADJUSTED (decibar)",
        "TEMP_ADJUSTED (degree_Celsius)",
        "PSAL_ADJUSTED (psu)",
    ]

    #Allocating Features and Labels
    X = Training_WithDO[features]
    y = Training_WithDO[target]

    #Test-train-split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    #Calling and running LightGBM
    model = lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        random_state=42
    )

    #Fitting the model
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)]
    )
    return X_test, features, model, y_test


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Below, we have our model predict dissolved oxygen based on the non-DO containing dataset with respect to the features we outlined earlier. We also had it generate a R^2 and RMSE to evaluate the fit between the predicted and the actual data.
    """)
    return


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
    #Predictions on No-DO datasets
    Prediction_NoDO["DOX2_PREDICTED (micromole/kg)"] = model.predict(Prediction_NoDO[features])
    y_pred_test = model.predict(X_test)

    #Error Metrics
    print("R²:", r2_score(y_test, y_pred_test))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_test)))
    return (y_pred_test,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We wanted to know which features were affecting the model most, so we created a feature importance graph, which shows how many times the model uses a specific variable to split across all decision trees. Since our features consisted of pressure, salinity and temperature, we wanted to know which one was the most impactful in this case.
    """)
    return


@app.cell
def _(features, model, pd, px):
    #Importance Plot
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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    For Salinity and Depth Viusalizations, we wanted to seperate them into Low-Medium-High to get an idea of how dissolved oxygen played a role in both of those relationships.

    For depth, we saw that it took an inverse approach to what we had expected- where dissolved oxygen actually became more concentrated at higher depths. This may be due to a nonlinear relationship between depth, salinity and temperature that the model was not able to fully capture.

    Further, we made subplots for each season, varying with depth, as these two factors are known to be large contributors to dissolved oxygen retention.

    Parity plots, residuals, comparison between predictions by season: These plots were generated to evaluate the models ability to predict accurately. We see that with residuals, the salinity (Psal) and the temperature (Temp) were very biased, more than the pressure. Pressure, on the other hand, had the least amount of bias, due to the points circulating around the zero mark. We believe that this lack of bias towards pressure may have stemmed from it being the most important feature, thus having the most amount of splitting. Another idea might be that there were not enough features for the model to capture nonlinearity with, since we only trained on 3, and most scientific literature is training on 5-8 or more.
    """)
    return


@app.cell
def _(Prediction_NoDO, px):
    #Seperate points by High, Medium, Low Salinity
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

        #Plotting by Longitude/Latitude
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
def _(Prediction_NoDO, go, make_subplots):
    #Seperate points by High, Medium, Low Depth
    depth_bins = {
        "Surface (0-50 dbar)": (0, 50),
        "Mid Water (50-500 dbar)": (50, 500),
        "Deep (500+ dbar)": (500, 9999)
    }

    #Binned again by seasons
    seasons = ["Winter", "Spring", "Summer", "Fall"]

    #Subplots-- 3 rows (depth) x 4 cols (seasons)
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

    #Sample both datasets-- Comparison between predicted and data, only pulling 1000 points
    noDO_summer = Prediction_NoDO[Prediction_NoDO["SEASON"] == "Spring"].sample(n=1000, random_state=42)
    DO_summer = Training_WithDO [Training_WithDO ["SEASON"] == "Spring"].sample(n=1000, random_state=42)

    fig8 = go.Figure()

    #First layer - predicted (no DO dataset) - circles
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
    ))

    #Second layer - actual measured DO - squares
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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Note: The residual plots will take a minute! The dataset is a bit large, so those ones took my computer (7 year old Lenovo Yoga) about 3-5 min.

    I used about 5000 points for the parity plot to make it more clear. We noticed a flat trend on the parity plot, signalling the model getting stuck on a few points. This may be the result of large amount of bias towards salinity or temperature, or possibly there is a part of the northeastern region that has similar values, and the model decided to average them out.
    """)
    return


@app.cell
def _(X_test, mean_squared_error, np, px, r2_score, y_pred_test, y_test):
    #Parity plot -  5000 points, actual vs predicted on TEST SET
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

    #Model Evalulation -- Error Metrics
    print("R²:", r2_score(y_test, y_pred_test))      # compares actual vs predicted
    print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_test)))

    #Perfect fit line (1:1 line)
    figP.add_scatter(
        x=[y_test.min(), y_test.max()],
        y=[y_test.min(), y_test.max()],
        mode="lines",
        line=dict(color="red", dash="dash"),
        name="Perfect Fit"
    )

    #Make it Square
    figP.update_layout(
        width=600,
        height=600,
        xaxis=dict(scaleanchor="y"),
        yaxis=dict(scaleratio=1)
    )

    figP.update_xaxes(scaleanchor="y", scaleratio=1)

    figP.show()


    #Residual Plots
    residuals = y_true - y_pred

    #Temperature Residuals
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

    #Pressure Residuals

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

    #Salinity Residuals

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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Thank you for taking the time to look through this! Please shoot me a message if you encounter any errors or would like to test the dataset. -Mari
    """)
    return


if __name__ == "__main__":
    app.run()
