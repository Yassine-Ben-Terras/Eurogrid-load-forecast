# Publish EuroGrid Load Forecast on GitHub

**Repository name** `eurogrid-load-forecast`

**GitHub description** One-hour-ahead electricity load forecasting across European bidding zones with LightGBM, GRU, and Transformer benchmarks.

**Suggested topics** `load-forecasting`, `electricity-demand`, `time-series`, `lightgbm`, `pytorch`, `entso-e`

Create an empty repository in your GitHub account. Leave the initialization options for a README, `.gitignore` and license unchecked when importing the existing local history. You choose the repository visibility and any software license. Provider data terms are documented separately. [GitHub import instructions](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github) · [Data attribution and reuse](DATA_SOURCES.md)

From the project directory, replace `YOUR-GITHUB-USERNAME` with your account name and run:

```powershell
git remote add origin https://github.com/YOUR-GITHUB-USERNAME/eurogrid-load-forecast.git
git push -u origin main
```

Git tracks the research code, configuration, aggregate results and experiment records. Credentials, source payloads, processed data, checkpoint weights and hourly prediction files stay local. The [reproduction guide](REPRODUCING.md) explains how a reader can regenerate them. The GitHub Actions workflow checks the repository without downloading study data or using an ENTSO-E credential.
