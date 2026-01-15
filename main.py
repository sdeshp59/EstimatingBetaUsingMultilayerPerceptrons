from data_processor import DataConfig, DataProcessor
from mlp import *
from fine_tune import FineTune
from analyzer import Analyzer

import pandas as pd
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)

def main(with_ff: bool = False):
    # Get sample data from CRSP and FF (if with_ff is true) and process it
    data_config = DataConfig()
    processor = DataProcessor(config=data_config)  # type: ignore
    sample = processor.run(with_ff=with_ff)

    # Initialize FineTune class and fine-tune neural network, storing best results
    fine_tuner = FineTune()
    results, best = fine_tuner.grid_search_mlp(sample, with_ff=with_ff)

    print(f"Best validation loss: {best['val']:.6f}")
    print(f"Best hyperparameters: {best['combo']}")
    
    in_dim = best["in_dim"] 
    combo = best["combo"]
    
    # Train model on best parameters
    best_model = NeuralBetaMLP(in_dim=in_dim,
                            hidden_dim=combo["hidden"],
                            activation=combo["activation"]).to(DEVICE)
    best_model.load_state_dict(best["state"])
    best_model.eval()
    
    # Analyze performance of neural network with optimal parameters using test data
    sample_with_lag, feat_cols = processor.make_lagged_features(
        sample, w=combo["w"], ret_col="RETX", mkt_col="vwretd", id_col="PERMNO", date_col="date", with_ff=with_ff
    )
    test_df = sample_with_lag.loc[sample_with_lag["split"] == "test"].reset_index(drop=True)

    # Store test data using architecture defined in mlp
    ds_test = NeuralBetaDataset(test_df[feat_cols].values, test_df["r_next"].values, test_df["mkt_next"].values)
    test_loader = DataLoader(ds_test, batch_size=1024, shuffle=False, num_workers=0,
                            pin_memory=(DEVICE.type=="cuda"))
    trainer = NeuralBetaTrainer(best_model)
    test_loss = trainer.evaluate(test_loader)
    all_beta_preds = []
    with torch.no_grad():
        for batch in test_loader:
            x = batch["x"].to(DEVICE)
            beta_hat = best_model(x)
            all_beta_preds.append(beta_hat.cpu().numpy())

    # Find all predictions made by neural network
    beta_predictions = np.concatenate(all_beta_preds)
    test_df['beta_hat'] = beta_predictions
    test_df = test_df.merge(
        sample[['PERMNO', 'date', 'industry']].drop_duplicates(),
        on=['PERMNO', 'date'],
        how='left'
    )
    test_df['year'] = pd.to_datetime(test_df['date']).dt.year
    test_df['year_month'] = pd.to_datetime(test_df['date']).dt.to_period("M")
    
    # Find descriptive statistics by industry and year
    industry_year_stats = test_df.groupby(['industry', 'year'])['beta_hat'].agg([
        ('Mean', 'mean'),
        ('Std Dev', 'std'),
        ('N', 'count')
    ]).reset_index() # type: ignore
    industry_year_stats.columns = ['Industry', 'Year', 'Mean Beta', 'Std Dev Beta', 'N']
    
    # Use analyzer to get visualizations and quantile portfolios
    analyzer = Analyzer(best['history'], with_ff)
    if 'ME' not in sample.columns:
        sample['ME'] = sample['PRC'].abs() * sample['SHROUT'] / 1000

    if 'year_month' not in sample.columns:
        sample['year_month'] = pd.to_datetime(sample['date']).dt.to_period("M")

    if 'RF' not in test_df.columns and 'rf_lag0' in test_df.columns:
        test_df['RF'] = test_df['rf_lag0']
    
    if with_ff:
        analyzer.plot_training(title="Training vs Validation RMSE for Best Configuration (with FF)")
    else:
        analyzer.plot_training(title="Training vs Validation RMSE for Best Configuration")        
    analyzer.compute_descriptive_stats(test_df)
    analyzer.plot_beta_evolution(industry_year_stats)
    analyzer.quantile_portfolios(test_df)

    return results, best


if __name__ == "__main__":
    results_no_ff, best_no_ff = main(with_ff=False)

    results_with_ff, best_with_ff = main(with_ff=True)

    print(f"Without FF factors - Best val loss: {best_no_ff['val']:.6f}")
    print(f"With FF factors    - Best val loss: {best_with_ff['val']:.6f}")