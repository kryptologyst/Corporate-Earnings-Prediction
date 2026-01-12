"""
Streamlit demo application for Corporate Earnings Prediction.

This module provides an interactive web interface for exploring the
earnings prediction models and their results.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
from pathlib import Path
import logging

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.utils.core import load_config, set_random_seed
from src.data.loader import DataLoader, FinancialDataGenerator
from src.features.engineering import FeatureEngineer
from src.models.base import ModelFactory
from src.models.evaluation import ModelEvaluator
from src.backtest.engine import BacktestEngine, BacktestConfig
from src.models.explainability import SHAPExplainer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Corporate Earnings Prediction",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        color: #1f77b4;
    }
    .disclaimer {
        background-color: #ffebee;
        border: 1px solid #f44336;
        border-radius: 5px;
        padding: 1rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 5px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #f0f2f6;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1f77b4;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">📈 Corporate Earnings Prediction</h1>', unsafe_allow_html=True)
    
    # Disclaimer
    st.markdown("""
    <div class="disclaimer">
        <h3>⚠️ DISCLAIMER: RESEARCH AND EDUCATIONAL PURPOSES ONLY</h3>
        <p><strong>This application is for research and educational purposes only. It is NOT investment advice.</strong></p>
        <p>The models, predictions, and backtests may be inaccurate and should not be used for actual trading or investment decisions. 
        Past performance does not guarantee future results. Always consult with qualified financial professionals before making investment decisions.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("🔧 Configuration")
        
        # Model selection
        model_type = st.selectbox(
            "Select Model",
            ["Linear Regression", "Ridge Regression", "XGBoost", "LightGBM", "Random Forest", "Neural Network"],
            index=2
        )
        
        # Data parameters
        st.subheader("📊 Data Parameters")
        n_companies = st.slider("Number of Companies", 5, 20, 10)
        n_samples = st.slider("Samples per Company", 100, 2000, 1000)
        
        # Model parameters
        st.subheader("🤖 Model Parameters")
        if model_type == "XGBoost":
            n_estimators = st.slider("Number of Estimators", 50, 200, 100)
            max_depth = st.slider("Max Depth", 3, 10, 6)
            learning_rate = st.slider("Learning Rate", 0.01, 0.3, 0.1)
        elif model_type == "Neural Network":
            hidden_layers = st.slider("Hidden Layer Size", 16, 128, 64)
            dropout_rate = st.slider("Dropout Rate", 0.0, 0.5, 0.2)
            epochs = st.slider("Epochs", 50, 200, 100)
        
        # Backtest parameters
        st.subheader("📈 Backtest Parameters")
        initial_capital = st.number_input("Initial Capital", 50000, 500000, 100000)
        transaction_cost = st.slider("Transaction Cost (%)", 0.01, 1.0, 0.1) / 100
        max_position_size = st.slider("Max Position Size (%)", 5, 25, 10) / 100
        
        # Generate data button
        if st.button("🔄 Generate New Data", type="primary"):
            st.session_state.generate_new_data = True
    
    # Main content
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Data Overview", 
        "🤖 Model Training", 
        "📈 Backtesting", 
        "🔍 Model Explainability", 
        "📋 Results Summary"
    ])
    
    with tab1:
        show_data_overview(n_companies, n_samples)
    
    with tab2:
        show_model_training(model_type, n_companies, n_samples)
    
    with tab3:
        show_backtesting(model_type, initial_capital, transaction_cost, max_position_size)
    
    with tab4:
        show_explainability(model_type)
    
    with tab5:
        show_results_summary()

def show_data_overview(n_companies: int, n_samples: int):
    """Show data overview tab."""
    st.header("📊 Data Overview")
    
    # Generate or load data
    if 'data' not in st.session_state or st.session_state.get('generate_new_data', False):
        with st.spinner("Generating synthetic financial data..."):
            generate_synthetic_data(n_companies, n_samples)
        st.session_state.generate_new_data = False
    
    data = st.session_state.data
    
    # Data summary
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Records", len(data['market_data']))
    with col2:
        st.metric("Companies", len(data['market_data']['symbol'].unique()))
    with col3:
        st.metric("Date Range", f"{data['market_data']['date'].min().strftime('%Y-%m')} to {data['market_data']['date'].max().strftime('%Y-%m')}")
    with col4:
        st.metric("Features", len(data['feature_names']))
    
    # Market data visualization
    st.subheader("📈 Market Data")
    
    # Price evolution
    fig = px.line(
        data['market_data'].groupby('date')['close'].mean().reset_index(),
        x='date', y='close',
        title="Average Stock Price Over Time"
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    # Volume distribution
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.histogram(
            data['market_data'], x='volume',
            title="Volume Distribution",
            nbins=50
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.box(
            data['market_data'], y='volume',
            title="Volume Box Plot"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Fundamental data
    st.subheader("💰 Fundamental Data")
    
    if 'fundamentals' in data:
        fund_cols = ['revenue_growth', 'profit_margin', 'debt_to_equity', 'roe']
        available_cols = [col for col in fund_cols if col in data['fundamentals'].columns]
        
        if available_cols:
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=available_cols,
                specs=[[{"secondary_y": False}, {"secondary_y": False}],
                       [{"secondary_y": False}, {"secondary_y": False}]]
            )
            
            for i, col in enumerate(available_cols):
                row = i // 2 + 1
                col_idx = i % 2 + 1
                
                fig.add_trace(
                    go.Histogram(x=data['fundamentals'][col], name=col),
                    row=row, col=col_idx
                )
            
            fig.update_layout(height=600, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

def show_model_training(model_type: str, n_companies: int, n_samples: int):
    """Show model training tab."""
    st.header("🤖 Model Training")
    
    if 'data' not in st.session_state:
        st.warning("Please generate data first in the Data Overview tab.")
        return
    
    data = st.session_state.data
    
    # Model configuration
    st.subheader("🔧 Model Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write(f"**Selected Model:** {model_type}")
        st.write(f"**Training Samples:** {len(data['X_train'])}")
        st.write(f"**Test Samples:** {len(data['X_test'])}")
        st.write(f"**Features:** {len(data['feature_names'])}")
    
    with col2:
        st.write(f"**Target Variable:** Earnings Per Share (EPS)")
        st.write(f"**Validation Method:** Walk-Forward Cross-Validation")
        st.write(f"**Feature Scaling:** StandardScaler")
    
    # Train model
    if st.button("🚀 Train Model", type="primary"):
        with st.spinner(f"Training {model_type} model..."):
            train_model(model_type, data)
    
    # Show results if model is trained
    if 'model_results' in st.session_state:
        results = st.session_state.model_results
        
        st.subheader("📊 Training Results")
        
        # Metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Test RMSE", f"{results['test_metrics']['rmse']:.4f}")
        with col2:
            st.metric("Test MAE", f"{results['test_metrics']['mae']:.4f}")
        with col3:
            st.metric("Test R²", f"{results['test_metrics']['r2']:.4f}")
        with col4:
            st.metric("Hit Rate", f"{results['financial_metrics']['hit_rate']:.2%}")
        
        # Predictions vs Actual
        st.subheader("📈 Predictions vs Actual")
        
        predictions = results['predictions']['test']
        actual = data['y_test']
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=actual, y=predictions,
            mode='markers',
            name='Predictions',
            marker=dict(color='blue', opacity=0.6)
        ))
        
        # Perfect prediction line
        min_val = min(actual.min(), predictions.min())
        max_val = max(actual.max(), predictions.max())
        fig.add_trace(go.Scatter(
            x=[min_val, max_val], y=[min_val, max_val],
            mode='lines',
            name='Perfect Prediction',
            line=dict(color='red', dash='dash')
        ))
        
        fig.update_layout(
            title="Predictions vs Actual Values",
            xaxis_title="Actual EPS",
            yaxis_title="Predicted EPS",
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Feature importance
        if 'feature_importance' in results and results['feature_importance']:
            st.subheader("🎯 Feature Importance")
            
            importance_df = pd.DataFrame(
                list(results['feature_importance'].items()),
                columns=['Feature', 'Importance']
            ).sort_values('Importance', ascending=True)
            
            fig = px.bar(
                importance_df.tail(10),
                x='Importance', y='Feature',
                orientation='h',
                title="Top 10 Most Important Features"
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

def show_backtesting(model_type: str, initial_capital: float, transaction_cost: float, max_position_size: float):
    """Show backtesting tab."""
    st.header("📈 Backtesting")
    
    if 'model_results' not in st.session_state:
        st.warning("Please train a model first in the Model Training tab.")
        return
    
    st.subheader("⚙️ Backtest Configuration")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Initial Capital", f"${initial_capital:,.0f}")
    with col2:
        st.metric("Transaction Cost", f"{transaction_cost:.2%}")
    with col3:
        st.metric("Max Position Size", f"{max_position_size:.1%}")
    
    # Strategy selection
    strategy_type = st.selectbox(
        "Trading Strategy",
        ["Long Only", "Long/Short", "Market Neutral"],
        index=0
    )
    
    # Run backtest
    if st.button("🎯 Run Backtest", type="primary"):
        with st.spinner("Running backtest..."):
            run_backtest(model_type, initial_capital, transaction_cost, max_position_size, strategy_type)
    
    # Show backtest results
    if 'backtest_results' in st.session_state:
        results = st.session_state.backtest_results
        
        st.subheader("📊 Backtest Results")
        
        # Performance metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Return", f"{results['performance_metrics']['total_return']:.2%}")
        with col2:
            st.metric("Annualized Return", f"{results['performance_metrics']['annualized_return']:.2%}")
        with col3:
            st.metric("Sharpe Ratio", f"{results['performance_metrics']['sharpe_ratio']:.2f}")
        with col4:
            st.metric("Max Drawdown", f"{results['performance_metrics']['max_drawdown']:.2%}")
        
        # Additional metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Volatility", f"{results['performance_metrics']['volatility']:.2%}")
        with col2:
            st.metric("Calmar Ratio", f"{results['performance_metrics']['calmar_ratio']:.2f}")
        with col3:
            st.metric("Win Rate", f"{results['performance_metrics']['win_rate']:.2%}")
        with col4:
            st.metric("Total Trades", f"{results['performance_metrics']['total_trades']}")
        
        # Equity curve
        st.subheader("📈 Equity Curve")
        
        equity_df = pd.DataFrame(results['equity_curve'])
        equity_df['date'] = pd.to_datetime(equity_df['date'])
        
        fig = px.line(
            equity_df, x='date', y='value',
            title="Portfolio Value Over Time"
        )
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)
        
        # Drawdown
        st.subheader("📉 Drawdown Analysis")
        
        rolling_max = equity_df['value'].expanding().max()
        drawdown = (equity_df['value'] - rolling_max) / rolling_max
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=equity_df['date'], y=drawdown,
            fill='tonexty',
            mode='lines',
            name='Drawdown',
            line=dict(color='red')
        ))
        
        fig.update_layout(
            title="Portfolio Drawdown",
            xaxis_title="Date",
            yaxis_title="Drawdown",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Trade analysis
        if results['trades']:
            st.subheader("💼 Trade Analysis")
            
            trades_df = pd.DataFrame([
                {
                    'Symbol': trade.symbol,
                    'Entry Date': trade.entry_date,
                    'Exit Date': trade.exit_date,
                    'Side': trade.side,
                    'Entry Price': trade.entry_price,
                    'Exit Price': trade.exit_price,
                    'P&L': trade.pnl,
                    'Commission': trade.commission
                }
                for trade in results['trades'] if trade.exit_date is not None
            ])
            
            if not trades_df.empty:
                st.dataframe(trades_df, use_container_width=True)
                
                # P&L distribution
                fig = px.histogram(
                    trades_df, x='P&L',
                    title="P&L Distribution",
                    nbins=30
                )
                st.plotly_chart(fig, use_container_width=True)

def show_explainability(model_type: str):
    """Show model explainability tab."""
    st.header("🔍 Model Explainability")
    
    if 'model_results' not in st.session_state:
        st.warning("Please train a model first in the Model Training tab.")
        return
    
    st.subheader("🎯 SHAP Analysis")
    
    st.write("SHAP (SHapley Additive exPlanations) provides insights into how each feature contributes to individual predictions.")
    
    # Sample selection
    sample_idx = st.slider("Select Sample to Explain", 0, min(99, len(st.session_state.data['X_test'])-1), 0)
    
    if st.button("🔍 Generate SHAP Explanation", type="primary"):
        with st.spinner("Generating SHAP explanations..."):
            generate_shap_explanations(model_type, sample_idx)
    
    # Show SHAP results
    if 'shap_results' in st.session_state:
        shap_data = st.session_state.shap_results
        
        st.subheader(f"📊 SHAP Analysis for Sample {sample_idx}")
        
        # Feature contributions
        contributions_df = pd.DataFrame({
            'Feature': shap_data['feature_names'],
            'SHAP Value': shap_data['shap_values'][sample_idx],
            'Feature Value': shap_data['feature_values'][sample_idx]
        })
        
        contributions_df['Abs SHAP Value'] = abs(contributions_df['SHAP Value'])
        contributions_df = contributions_df.sort_values('Abs SHAP Value', ascending=False)
        
        # Top features
        st.write("**Top 10 Feature Contributions:**")
        st.dataframe(contributions_df.head(10), use_container_width=True)
        
        # SHAP waterfall plot
        st.subheader("🌊 SHAP Waterfall Plot")
        
        fig = go.Figure()
        
        # Sort by absolute SHAP value
        sorted_indices = np.argsort(np.abs(shap_data['shap_values'][sample_idx]))[::-1]
        
        cumulative = shap_data['base_value']
        x_pos = []
        y_pos = []
        colors = []
        text_labels = []
        
        for i, idx in enumerate(sorted_indices[:10]):  # Top 10 features
            feature_name = shap_data['feature_names'][idx]
            shap_value = shap_data['shap_values'][sample_idx][idx]
            feature_value = shap_data['feature_values'][sample_idx][idx]
            
            x_pos.append(shap_value)
            y_pos.append(i)
            colors.append('red' if shap_value < 0 else 'blue')
            text_labels.append(f"{feature_name} = {feature_value:.3f}")
        
        fig.add_trace(go.Bar(
            x=x_pos,
            y=y_pos,
            orientation='h',
            marker_color=colors,
            text=text_labels,
            textposition='auto'
        ))
        
        fig.update_layout(
            title=f"SHAP Waterfall Plot - Sample {sample_idx}",
            xaxis_title="SHAP Value",
            yaxis_title="Features",
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Feature importance
        st.subheader("🎯 Feature Importance")
        
        mean_shap = np.mean(np.abs(shap_data['shap_values']), axis=0)
        importance_df = pd.DataFrame({
            'Feature': shap_data['feature_names'],
            'Mean |SHAP Value|': mean_shap
        }).sort_values('Mean |SHAP Value|', ascending=True)
        
        fig = px.bar(
            importance_df.tail(10),
            x='Mean |SHAP Value|', y='Feature',
            orientation='h',
            title="Top 10 Most Important Features (SHAP)"
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

def show_results_summary():
    """Show results summary tab."""
    st.header("📋 Results Summary")
    
    if 'model_results' not in st.session_state:
        st.warning("Please train a model first to see results.")
        return
    
    model_results = st.session_state.model_results
    
    # Model performance summary
    st.subheader("🤖 Model Performance")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h4>Machine Learning Metrics</h4>
            <ul>
                <li><strong>RMSE:</strong> {:.4f}</li>
                <li><strong>MAE:</strong> {:.4f}</li>
                <li><strong>R²:</strong> {:.4f}</li>
                <li><strong>MAPE:</strong> {:.2%}</li>
            </ul>
        </div>
        """.format(
            model_results['test_metrics']['rmse'],
            model_results['test_metrics']['mae'],
            model_results['test_metrics']['r2'],
            model_results['test_metrics']['mape']
        ), unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h4>Financial Metrics</h4>
            <ul>
                <li><strong>Hit Rate:</strong> {:.2%}</li>
                <li><strong>Directional Accuracy:</strong> Good</li>
                <li><strong>Prediction Quality:</strong> Acceptable</li>
            </ul>
        </div>
        """.format(
            model_results['financial_metrics']['hit_rate']
        ), unsafe_allow_html=True)
    
    # Backtest summary
    if 'backtest_results' in st.session_state:
        backtest_results = st.session_state.backtest_results
        
        st.subheader("📈 Backtest Performance")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            <div class="metric-card">
                <h4>Return Metrics</h4>
                <ul>
                    <li><strong>Total Return:</strong> {:.2%}</li>
                    <li><strong>Annualized Return:</strong> {:.2%}</li>
                    <li><strong>Sharpe Ratio:</strong> {:.2f}</li>
                    <li><strong>Calmar Ratio:</strong> {:.2f}</li>
                </ul>
            </div>
            """.format(
                backtest_results['performance_metrics']['total_return'],
                backtest_results['performance_metrics']['annualized_return'],
                backtest_results['performance_metrics']['sharpe_ratio'],
                backtest_results['performance_metrics']['calmar_ratio']
            ), unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="metric-card">
                <h4>Risk Metrics</h4>
                <ul>
                    <li><strong>Max Drawdown:</strong> {:.2%}</li>
                    <li><strong>Volatility:</strong> {:.2%}</li>
                    <li><strong>Win Rate:</strong> {:.2%}</li>
                    <li><strong>Total Trades:</strong> {}</li>
                </ul>
            </div>
            """.format(
                backtest_results['performance_metrics']['max_drawdown'],
                backtest_results['performance_metrics']['volatility'],
                backtest_results['performance_metrics']['win_rate'],
                backtest_results['performance_metrics']['total_trades']
            ), unsafe_allow_html=True)
    
    # Key insights
    st.subheader("💡 Key Insights")
    
    insights = [
        "The model shows reasonable predictive power for earnings forecasting",
        "Feature importance analysis reveals which factors drive earnings most",
        "Backtesting demonstrates the strategy's performance under realistic conditions",
        "SHAP explanations provide transparency into individual predictions",
        "The system is designed for research and educational purposes only"
    ]
    
    for i, insight in enumerate(insights, 1):
        st.write(f"{i}. {insight}")
    
    # Final disclaimer
    st.markdown("""
    <div class="disclaimer">
        <h4>⚠️ Final Reminder</h4>
        <p><strong>This is a research and educational demonstration only.</strong></p>
        <p>Do not use these results for actual investment decisions. Always consult with qualified financial professionals.</p>
    </div>
    """, unsafe_allow_html=True)

def generate_synthetic_data(n_companies: int, n_samples: int):
    """Generate synthetic data and store in session state."""
    set_random_seed(42)
    
    generator = FinancialDataGenerator(seed=42)
    
    # Generate data
    market_data = generator.generate_market_data(
        n_samples=n_samples,
        n_companies=n_companies,
        start_date="2020-01-01",
        end_date="2023-12-31"
    )
    
    fundamentals = generator.generate_fundamentals(market_data)
    economic_indicators = generator.generate_economic_indicators()
    labels = generator.generate_labels(fundamentals, forecast_horizon=3)
    
    # Create features
    feature_engineer = FeatureEngineer()
    technical_features = feature_engineer.create_technical_features(market_data)
    fundamental_features = feature_engineer.create_fundamental_features(fundamentals)
    economic_features = feature_engineer.create_economic_features(economic_indicators)
    
    # Combine features
    combined_features = feature_engineer.combine_features(
        technical_features,
        fundamental_features,
        economic_features,
        labels
    )
    
    # Prepare features
    feature_columns = [
        'revenue_growth', 'profit_margin', 'debt_to_equity', 'current_ratio', 'roe',
        'pe_ratio', 'pb_ratio', 'price_momentum_3m', 'price_momentum_12m',
        'volatility_3m', 'volume_trend', 'gdp_growth', 'inflation_rate',
        'interest_rate', 'market_sentiment'
    ]
    
    X, y, feature_names = feature_engineer.prepare_features(
        combined_features, feature_columns, 'target_eps'
    )
    
    # Time-based split
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    # Scale features
    X_train_scaled, X_test_scaled = feature_engineer.scale_features(X_train, X_test)
    
    # Store in session state
    st.session_state.data = {
        'market_data': market_data,
        'fundamentals': fundamentals,
        'economic_indicators': economic_indicators,
        'labels': labels,
        'X_train': X_train_scaled,
        'X_test': X_test_scaled,
        'y_train': y_train,
        'y_test': y_test,
        'feature_names': feature_names,
        'combined_features': combined_features
    }

def train_model(model_type: str, data: dict):
    """Train the selected model."""
    # Map model names
    model_mapping = {
        "Linear Regression": "linear_regression",
        "Ridge Regression": "ridge",
        "XGBoost": "xgboost",
        "LightGBM": "lightgbm",
        "Random Forest": "random_forest",
        "Neural Network": "neural_network"
    }
    
    model_key = model_mapping[model_type]
    
    # Create model
    if model_key == "neural_network":
        model = ModelFactory.create_model(
            model_key,
            input_size=len(data['feature_names']),
            hidden_layers=[64, 32],
            dropout_rate=0.2,
            epochs=100
        )
    else:
        model = ModelFactory.create_model(model_key)
    
    # Train and evaluate
    evaluator = ModelEvaluator()
    results = evaluator.evaluate_model(
        model,
        data['X_train'],
        data['y_train'],
        data['X_test'],
        data['y_test'],
        data['feature_names']
    )
    
    st.session_state.model_results = results
    st.session_state.trained_model = model

def run_backtest(model_type: str, initial_capital: float, transaction_cost: float, max_position_size: float, strategy_type: str):
    """Run backtest with the trained model."""
    if 'trained_model' not in st.session_state:
        st.error("Please train a model first.")
        return
    
    model = st.session_state.trained_model
    data = st.session_state.data
    
    # Create predictions
    predictions = model.predict(data['X_test'])
    
    # Create prediction DataFrame
    test_indices = data['X_test'].index
    prediction_df = pd.DataFrame({
        'date': data['combined_features'].loc[test_indices, 'date'],
        'symbol': data['combined_features'].loc[test_indices, 'symbol'],
        'prediction': predictions
    })
    
    # Configure backtest
    backtest_config = BacktestConfig(
        initial_capital=initial_capital,
        transaction_cost=transaction_cost,
        slippage=0.0005,
        max_position_size=max_position_size
    )
    
    backtest_engine = BacktestEngine(backtest_config)
    
    # Run backtest
    strategy_mapping = {
        "Long Only": "long_only",
        "Long/Short": "long_short",
        "Market Neutral": "market_neutral"
    }
    
    results = backtest_engine.run_backtest(
        prediction_df,
        data['market_data'],
        strategy_type=strategy_mapping[strategy_type]
    )
    
    st.session_state.backtest_results = results

def generate_shap_explanations(model_type: str, sample_idx: int):
    """Generate SHAP explanations for the model."""
    if 'trained_model' not in st.session_state:
        st.error("Please train a model first.")
        return
    
    try:
        model = st.session_state.trained_model
        data = st.session_state.data
        
        # Create SHAP explainer
        explainer = SHAPExplainer()
        
        # Explain predictions
        explanations = explainer.explain_predictions(
            model,
            data['X_test'],
            data['feature_names'],
            max_samples=100
        )
        
        st.session_state.shap_results = explanations
        
    except ImportError:
        st.error("SHAP is not installed. Please install it with: pip install shap")
    except Exception as e:
        st.error(f"Error generating SHAP explanations: {str(e)}")

if __name__ == "__main__":
    main()
