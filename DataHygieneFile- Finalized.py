import marimo

__generated_with = "0.23.4"
app = marimo.App(width="medium")


@app.cell
def _(mo):
    mo.md(r"""
    ##Important Notes on the Dataset:

    Data was pulled from Argo Float Dataset: https://dataselection.euro-argo.eu/
    - This was done by directly selecting the area, setting year range for 2023-2026, exporting the data using the API.Only ADJUSTED data was used for the dataset refinement, as this accounts for bias and corrects using calibration information.
    ###Variable Explanations:
    - DOX2: Dissolved Oxygen (micromole/kg)
    - ADJUSTED: Quality controlled and bias-corrected version
    - QC: Data Quality Indicator, 1-9} where 9 is the worst quality, 1 is the best
    - CPHL : Chlorophyll-A concentration [Chlorophyll Pigment in the Water] // more chlorophyll more bioplankton
    - PSAL: Salinity [PSU (Practical Salinity Units)]
    - Press: Pressure [decibar (dbar)] // Depth Proxy
    - Temp: Temperature [°C (degrees Celsius)]
    - PHPH_ADJUSTED: PH
    - N-TAW: Nitrate Concentration (micromole/kg)
    - BBP700: Particulate Backscattering Coefficient at 700nm  (proxy for biomass in water)
    """)
    return


@app.cell
def _():
    import glob
    #import datetime
    import marimo as mo
    import pandas as pd 
    import os

    return glob, mo, pd


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    To pull data, you'll want to adjust this call to wherever you have put your dataset, and what you have decided to call your dataset. Here, I used CSV files as opposed to Excel, to help with memory and lagging when I would run the code.
    """)
    return


@app.cell
def _(glob):
    files = glob.glob("C:/Users/thema/Downloads/ArgoDataSet-NorthEast-3Year/*.csv")
    return (files,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In the cell below, we split the dataset by month using the "get_season" function. Subsequently, we also create two seperate datasets- one with and one without DO.

    You may notice that the dataset *without* DO is much larger, this is due to their being only a small amount of Argo Floats with dissolved oxygen sensors on them, while most floats only have temperature, pressure and salinity sensors.

    Here, I also decided to drop NaN values and empty cells, as this will jog the model and cause errors. Further, to make sure the dissolved oxygen data is quality, the Argo Float system comes with a Quality Control (QC) metric. This QC metric ranges from 1-9, where 9 is the most unreliable. As a result, we kept any values less than 2 for reliability.

    Last, because Argo Float Datasets come in sets of CSV or Excel files, I had the code bring them all into one CSV/Excel file to run the model on. The last four lines are to save the datasets, which you can edit the names of and location if you want it to save elsewhere. The comments at the bottom are to check that the code is running new everytime and not outputting previous runs.

    If you see any erros, have any questions, or would like my specific dataset, feel free to reach out to me. - Mari
    """)
    return


@app.cell
def _(files, pd):
    def get_season(month):
        if month in [12, 1, 2]:
            return "Winter"
        elif month in [3, 4, 5]:
            return "Spring"
        elif month in [6, 7, 8]:
            return "Summer"
        else:
            return "Fall"

    dfs_with_do = []  # training dataset - HAS DO
    dfs_without_do = []  # prediction dataset - NO DO

    for f in files:
        df = pd.read_csv(f)

        # date conversion
        df['DATE (YYYY-MM-DDTHH:MI:SSZ)'] = pd.to_datetime(df['DATE (YYYY-MM-DDTHH:MI:SSZ)'], utc=True)
        df['DATE (YYYY-MM-DDTHH:MI:SSZ)'] = df['DATE (YYYY-MM-DDTHH:MI:SSZ)'].dt.tz_localize(None)

        # season
        df["MONTH"] = df["DATE (YYYY-MM-DDTHH:MI:SSZ)"].dt.month
        df["SEASON"] = df["MONTH"].apply(get_season)

        # drop unwanted columns
        df = df.drop(columns=[
            "PLATFORM_CODE",
            "POSITION_QC",
            "PRES (decibar)",
            "PRES_QC",
            "BBP700_ADJUSTED (m-1)",
            "BBP700_ADJUSTED_QC",
            "CPHL_ADJUSTED (milligram/m3)",
            "CPHL_ADJUSTED_QC",
            "NTAW_ADJUSTED (micromole/kg)",
            "NTAW_ADJUSTED_QC"
        ], errors="ignore")

        # clean missing values
        df = df.replace("", pd.NA)
        df = df.replace(r'^\s*$', pd.NA, regex=True)

        # HERE is where we separate them
        if "DOX2_ADJUSTED (micromole/kg)" in df.columns:
            # QC filter only for DO files
            df = df[df["DOX2_ADJUSTED_QC"].isin([1, 2])]
            df = df.dropna()
            dfs_with_do.append(df)  # keep DO column for training
        else:
            df = df.dropna()
            dfs_without_do.append(df)  # no DO column for prediction

    # combine each separately
    training_data = pd.concat(dfs_with_do, ignore_index=True)
    prediction_data = pd.concat(dfs_without_do, ignore_index=True)

    # save both
    training_data.to_csv("C:/Users/thema/Downloads/ArgoDataSet-NorthEast-3Year/Training-WithDO.csv", index=False)
    prediction_data.to_csv("C:/Users/thema/Downloads/ArgoDataSet-NorthEast-3Year/Prediction-NoDO.csv", index=False)

    #print(f"Training data (with DO): {len(training_data)} rows")
    #print(f"Prediction data (no DO): {len(prediction_data)} rows")
    return


if __name__ == "__main__":
    app.run()
