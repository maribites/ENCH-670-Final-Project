import marimo

__generated_with = "0.23.4"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ##Important Notes on the Dataset:
    ###Variable Explanations:
    - DOX2: Dissolved Oxygen
    - ADJUSTED: Quality controlled and bias-corrected version
    - QC: Data Quality Indicator, 1-9} where 9 is the worst quality, 1 is the best
    - CPHL : Chlorophyll-A concentration [Chlorophyll Pigment in the Water] // more chlorophyll more bioplankton
    - PSAL: Salinity [PSU (Practical Salinity Units)]
    - Press: Pressure [decibar (dbar)] // Depth Proxy
    - Temp: Temperature [°C (degrees Celsius)]
    - PHPH_ADJUSTED: PH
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


@app.cell
def _(glob):
    files = glob.glob("C:/Users/thema/Downloads/ArgoDataSet-NorthEast-3Year/*.csv")
    return (files,)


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

    print(f"Training data (with DO): {len(training_data)} rows")
    print(f"Prediction data (no DO): {len(prediction_data)} rows")
    return


if __name__ == "__main__":
    app.run()
