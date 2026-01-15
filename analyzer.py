import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class Analyzer:
    def __init__(self, history, with_ff):
        self.history = history
        self.with_ff = with_ff
    
    def plot_training(self, title="Training Curves (RMSE)"):
        train = self.history.get("train", [])
        val = self.history.get("val", [])

        plt.figure(figsize=(6,4))
        if len(train):
            plt.plot(range(1, len(train)+1), train, label="Train")
        if len(val):
            plt.plot(range(1, len(val)+1), val, label="Validation")

        plt.xlabel("Epoch")
        plt.ylabel("RMSE")
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'outputs/{title}.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    def compute_descriptive_stats(self, df, group_col='industry', value_col='beta_hat'):
        stats_list = []
        
        for industry, group_data in df.groupby(group_col):
            values = group_data[value_col].dropna()
            
            if len(values) > 0:
                stats = {
                    'Industry (SIC)': industry,
                    'N': len(values),
                    'Mean': values.mean(),
                    'Std Dev': values.std(),
                    'Skewness': values.skew(),
                    'Kurtosis': values.kurtosis(),
                    'Min': values.min(),
                    'P1': values.quantile(0.01),
                    'P5': values.quantile(0.05),
                    'P25': values.quantile(0.25),
                    'P50 (Median)': values.quantile(0.50),
                    'P75': values.quantile(0.75),
                    'P95': values.quantile(0.95),
                    'P99': values.quantile(0.99),
                    'Max': values.max()
                }
                stats_list.append(stats)
        desc_stats = pd.DataFrame(stats_list)
        if self.with_ff:
            desc_stats.to_csv('outputs/descriptive_statistics_with_ff.csv')
        else:
            desc_stats.to_csv('outputs/descriptive_statistics.csv')
        return desc_stats
    
    def plot_beta_evolution(self, df):
        industries = sorted(df['Industry'].unique())
        n_industries = len(industries)

        n_cols = 3
        n_rows = int(np.ceil(n_industries / n_cols))

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
        axes = axes.flatten() if n_industries > 1 else [axes]

        for idx, industry in enumerate(industries):
            industry_data = df[df['Industry'] == industry]
            
            ax = axes[idx]
            ax.plot(industry_data['Year'], industry_data['Mean Beta'], 
                    marker='o', color='blue', linewidth=2.5, markersize=7, label='Mean Beta')
            ax.fill_between(industry_data['Year'], 
                            industry_data['Mean Beta'] - industry_data['Std Dev Beta'],
                            industry_data['Mean Beta'] + industry_data['Std Dev Beta'],
                            alpha=0.3, color='blue', label='±1 Std Dev')
            ax.axhline(y=1.0, color='red', linestyle='--', alpha=0.5, linewidth=1)
            
            ax.set_xlabel('Year', fontsize=10)
            ax.set_ylabel('Beta', fontsize=10)
            ax.set_title(f'{industry}', fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8, loc='best')
            ax.set_xticks(industry_data['Year'].unique())

        for idx in range(n_industries, len(axes)):
            axes[idx].axis('off')
            
        title = 'Beta Evolution by Industry with FF (2018-2023)' if self.with_ff else 'Beta Evolution by Industry (2018-2023)'
        file = 'beta_by_industry_subplots_ff.png' if self.with_ff else 'beta_by_industry_subplots.png'
        plt.suptitle(title, fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()
        plt.savefig(f'outputs/{file}', dpi=300, bbox_inches='tight')
        plt.close()
        
    def quantile_portfolios(self, df, n_portfolios=5, weight_col='ME', ret_col='r_next'):
        df = df.copy()

        df['portfolio'] = df.groupby('year_month')['beta_hat'].transform(
            lambda x: pd.qcut(x, q=n_portfolios, labels=False, duplicates='drop') + 1
        )

        if 'RF' in df.columns:
            df['excess_ret'] = df[ret_col] - df['RF']
        else:
            df['excess_ret'] = df[ret_col]

        portfolio_monthly = df.groupby(['portfolio', 'year_month']).apply(
            lambda x: pd.Series({
                'mean_beta': x['beta_hat'].mean(),
                'n_stocks': len(x),
                'ew_excess_ret': x['excess_ret'].mean(),
                'vw_excess_ret': np.average(x['excess_ret'], weights=x[weight_col]) if weight_col in x.columns and x[weight_col].notna().all() else np.nan,
            }), include_groups=False
        ).reset_index()

        portfolio_stats = portfolio_monthly.groupby('portfolio').agg({
            'mean_beta': 'mean',
            'n_stocks': 'mean',
            'ew_excess_ret': 'mean',
            'vw_excess_ret': 'mean'
        }).reset_index()

        min_portfolio = portfolio_stats['portfolio'].min()
        max_portfolio = portfolio_stats['portfolio'].max()

        hml_stats = pd.DataFrame({
            'portfolio': [f'{max_portfolio}-{min_portfolio}'],
            'mean_beta': [portfolio_stats.loc[portfolio_stats['portfolio'] == max_portfolio, 'mean_beta'].values[0] -
                        portfolio_stats.loc[portfolio_stats['portfolio'] == min_portfolio, 'mean_beta'].values[0]],
            'n_stocks': [np.nan],
            'ew_excess_ret': [portfolio_stats.loc[portfolio_stats['portfolio'] == max_portfolio, 'ew_excess_ret'].values[0] -
                            portfolio_stats.loc[portfolio_stats['portfolio'] == min_portfolio, 'ew_excess_ret'].values[0]],
            'vw_excess_ret': [portfolio_stats.loc[portfolio_stats['portfolio'] == max_portfolio, 'vw_excess_ret'].values[0] -
                            portfolio_stats.loc[portfolio_stats['portfolio'] == min_portfolio, 'vw_excess_ret'].values[0]]
        })
        
        portfolio_stats = pd.concat([portfolio_stats, hml_stats], ignore_index=True)
        portfolio_stats.columns = ['Portfolio', 'Mean Beta', 'Avg N Stocks', 
                                    'EW Excess Return (%)', 'VW Excess Return (%)']
        
        portfolio_stats['EW Excess Return (%)'] = portfolio_stats['EW Excess Return (%)'] * 100
        portfolio_stats['VW Excess Return (%)'] = portfolio_stats['VW Excess Return (%)'] * 100
        file = 'outputs/quantile_portfolios_ff.csv' if self.with_ff else 'outputs/quantile_portfolios.csv'
        portfolio_stats.to_csv(file)
        return portfolio_stats, portfolio_monthly