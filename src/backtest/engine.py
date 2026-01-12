"""
Backtesting framework for Corporate Earnings Prediction.

This module provides realistic backtesting capabilities with transaction costs,
slippage, and risk management for earnings-based trading strategies.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
import logging
from dataclasses import dataclass
import matplotlib.pyplot as plt

from ..utils.core import Timer, format_currency, format_percentage


@dataclass
class BacktestConfig:
    """Configuration for backtesting."""
    initial_capital: float = 100000.0
    transaction_cost: float = 0.001  # 0.1% per trade
    slippage: float = 0.0005  # 0.05% slippage
    max_position_size: float = 0.1  # 10% max position
    stop_loss: float = 0.05  # 5% stop loss
    take_profit: float = 0.15  # 15% take profit
    rebalance_frequency: str = "monthly"  # monthly, weekly, daily


@dataclass
class Trade:
    """Individual trade record."""
    symbol: str
    entry_date: pd.Timestamp
    exit_date: Optional[pd.Timestamp]
    entry_price: float
    exit_price: Optional[float]
    quantity: float
    side: str  # 'long' or 'short'
    pnl: Optional[float] = None
    commission: Optional[float] = None
    slippage_cost: Optional[float] = None


class BacktestEngine:
    """Backtesting engine for earnings prediction strategies."""
    
    def __init__(self, config: BacktestConfig):
        """Initialize the backtesting engine.
        
        Args:
            config: Backtesting configuration
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Portfolio state
        self.cash = config.initial_capital
        self.positions = {}  # symbol -> quantity
        self.trades = []
        self.equity_curve = []
        self.daily_returns = []
        
        # Performance tracking
        self.total_trades = 0
        self.winning_trades = 0
        self.total_commission = 0
        self.total_slippage = 0
    
    def run_backtest(
        self,
        predictions: pd.DataFrame,
        market_data: pd.DataFrame,
        strategy_type: str = "long_only"
    ) -> Dict[str, Union[float, List[float], List[Trade]]]:
        """Run the backtest.
        
        Args:
            predictions: DataFrame with predictions and dates
            market_data: Market data with prices
            strategy_type: Type of strategy ("long_only", "long_short", "market_neutral")
            
        Returns:
            Dictionary with backtest results
        """
        with Timer("Running backtest"):
            self.logger.info(f"Starting backtest with {strategy_type} strategy")
            
            # Initialize portfolio
            self._reset_portfolio()
            
            # Merge predictions with market data
            merged_data = self._merge_data(predictions, market_data)
            
            # Generate signals
            signals = self._generate_signals(merged_data, strategy_type)
            
            # Execute trades
            self._execute_trades(signals, merged_data)
            
            # Calculate performance metrics
            performance_metrics = self._calculate_performance_metrics()
            
            results = {
                'equity_curve': self.equity_curve,
                'daily_returns': self.daily_returns,
                'trades': self.trades,
                'performance_metrics': performance_metrics,
                'total_trades': self.total_trades,
                'winning_trades': self.winning_trades,
                'total_commission': self.total_commission,
                'total_slippage': self.total_slippage
            }
            
            self.logger.info(f"Backtest completed: {self.total_trades} trades executed")
            return results
    
    def _reset_portfolio(self) -> None:
        """Reset portfolio to initial state."""
        self.cash = self.config.initial_capital
        self.positions = {}
        self.trades = []
        self.equity_curve = []
        self.daily_returns = []
        self.total_trades = 0
        self.winning_trades = 0
        self.total_commission = 0
        self.total_slippage = 0
    
    def _merge_data(
        self,
        predictions: pd.DataFrame,
        market_data: pd.DataFrame
    ) -> pd.DataFrame:
        """Merge predictions with market data."""
        merged = predictions.merge(
            market_data[['date', 'symbol', 'close', 'volume']],
            on=['date', 'symbol'],
            how='inner'
        )
        return merged.sort_values(['symbol', 'date']).reset_index(drop=True)
    
    def _generate_signals(
        self,
        data: pd.DataFrame,
        strategy_type: str
    ) -> pd.DataFrame:
        """Generate trading signals based on predictions."""
        signals = data.copy()
        
        if strategy_type == "long_only":
            # Buy when prediction is positive
            signals['signal'] = np.where(signals['prediction'] > 0, 1, 0)
        elif strategy_type == "long_short":
            # Buy when prediction > threshold, sell when < -threshold
            threshold = np.std(signals['prediction']) * 0.5
            signals['signal'] = np.where(
                signals['prediction'] > threshold, 1,
                np.where(signals['prediction'] < -threshold, -1, 0)
            )
        elif strategy_type == "market_neutral":
            # Rank-based signals
            signals['signal'] = signals.groupby('date')['prediction'].rank(pct=True) - 0.5
            signals['signal'] = np.where(signals['signal'] > 0.1, 1,
                                       np.where(signals['signal'] < -0.1, -1, 0))
        
        return signals
    
    def _execute_trades(
        self,
        signals: pd.DataFrame,
        market_data: pd.DataFrame
    ) -> None:
        """Execute trades based on signals."""
        current_date = None
        
        for _, row in signals.iterrows():
            if current_date != row['date']:
                # Update portfolio value
                self._update_portfolio_value(row['date'], market_data)
                current_date = row['date']
            
            symbol = row['symbol']
            signal = row['signal']
            price = row['close']
            
            # Check if we need to rebalance
            if self._should_rebalance(symbol, signal):
                self._execute_trade(symbol, signal, price, row['date'])
    
    def _should_rebalance(self, symbol: str, signal: float) -> bool:
        """Check if we should rebalance position for a symbol."""
        current_position = self.positions.get(symbol, 0)
        
        if signal > 0 and current_position <= 0:
            return True  # Buy signal
        elif signal < 0 and current_position >= 0:
            return True  # Sell signal
        elif signal == 0 and current_position != 0:
            return True  # Close position
        
        return False
    
    def _execute_trade(
        self,
        symbol: str,
        signal: float,
        price: float,
        date: pd.Timestamp
    ) -> None:
        """Execute a single trade."""
        current_position = self.positions.get(symbol, 0)
        
        if signal > 0:  # Buy
            if current_position < 0:  # Close short position
                self._close_position(symbol, price, date)
            
            # Calculate position size
            portfolio_value = self._get_portfolio_value(date)
            max_position_value = portfolio_value * self.config.max_position_size
            target_position_value = min(max_position_value, portfolio_value * abs(signal))
            
            if target_position_value > 0:
                quantity = target_position_value / price
                self._open_position(symbol, quantity, price, date, 'long')
        
        elif signal < 0:  # Sell/Short
            if current_position > 0:  # Close long position
                self._close_position(symbol, price, date)
            
            # Calculate short position size
            portfolio_value = self._get_portfolio_value(date)
            max_position_value = portfolio_value * self.config.max_position_size
            target_position_value = min(max_position_value, portfolio_value * abs(signal))
            
            if target_position_value > 0:
                quantity = target_position_value / price
                self._open_position(symbol, -quantity, price, date, 'short')
        
        else:  # signal == 0, close position
            if current_position != 0:
                self._close_position(symbol, price, date)
    
    def _open_position(
        self,
        symbol: str,
        quantity: float,
        price: float,
        date: pd.Timestamp,
        side: str
    ) -> None:
        """Open a new position."""
        # Calculate costs
        trade_value = abs(quantity * price)
        commission = trade_value * self.config.transaction_cost
        slippage_cost = trade_value * self.config.slippage
        
        # Adjust price for slippage
        if side == 'long':
            adjusted_price = price * (1 + self.config.slippage)
        else:
            adjusted_price = price * (1 - self.config.slippage)
        
        # Update positions
        self.positions[symbol] = quantity
        
        # Update cash
        if side == 'long':
            self.cash -= (quantity * adjusted_price + commission + slippage_cost)
        else:
            self.cash += (abs(quantity) * adjusted_price - commission - slippage_cost)
        
        # Record trade
        trade = Trade(
            symbol=symbol,
            entry_date=date,
            exit_date=None,
            entry_price=adjusted_price,
            exit_price=None,
            quantity=quantity,
            side=side,
            commission=commission,
            slippage_cost=slippage_cost
        )
        
        self.trades.append(trade)
        self.total_trades += 1
        self.total_commission += commission
        self.total_slippage += slippage_cost
        
        self.logger.debug(f"Opened {side} position: {symbol} {quantity} @ {adjusted_price:.2f}")
    
    def _close_position(
        self,
        symbol: str,
        price: float,
        date: pd.Timestamp
    ) -> None:
        """Close an existing position."""
        current_position = self.positions.get(symbol, 0)
        if current_position == 0:
            return
        
        # Calculate costs
        trade_value = abs(current_position * price)
        commission = trade_value * self.config.transaction_cost
        slippage_cost = trade_value * self.config.slippage
        
        # Adjust price for slippage
        if current_position > 0:  # Closing long position
            adjusted_price = price * (1 - self.config.slippage)
        else:  # Closing short position
            adjusted_price = price * (1 + self.config.slippage)
        
        # Calculate P&L
        if current_position > 0:  # Long position
            pnl = current_position * (adjusted_price - self.trades[-1].entry_price)
            self.cash += (current_position * adjusted_price - commission - slippage_cost)
        else:  # Short position
            pnl = abs(current_position) * (self.trades[-1].entry_price - adjusted_price)
            self.cash += (abs(current_position) * adjusted_price - commission - slippage_cost)
        
        # Update trade record
        if self.trades:
            last_trade = self.trades[-1]
            last_trade.exit_date = date
            last_trade.exit_price = adjusted_price
            last_trade.pnl = pnl
            last_trade.commission += commission
            last_trade.slippage_cost += slippage_cost
        
        # Update tracking
        self.total_commission += commission
        self.total_slippage += slippage_cost
        
        if pnl > 0:
            self.winning_trades += 1
        
        # Clear position
        self.positions[symbol] = 0
        
        self.logger.debug(f"Closed position: {symbol} P&L: {pnl:.2f}")
    
    def _update_portfolio_value(self, date: pd.Timestamp, market_data: pd.DataFrame) -> None:
        """Update portfolio value for a given date."""
        portfolio_value = self.cash
        
        # Add value of open positions
        for symbol, quantity in self.positions.items():
            if quantity != 0:
                # Get current price
                symbol_data = market_data[
                    (market_data['symbol'] == symbol) & 
                    (market_data['date'] <= date)
                ]
                if not symbol_data.empty:
                    current_price = symbol_data.iloc[-1]['close']
                    portfolio_value += quantity * current_price
        
        self.equity_curve.append({
            'date': date,
            'value': portfolio_value,
            'cash': self.cash,
            'positions_value': portfolio_value - self.cash
        })
    
    def _get_portfolio_value(self, date: pd.Timestamp) -> float:
        """Get current portfolio value."""
        if self.equity_curve:
            return self.equity_curve[-1]['value']
        return self.config.initial_capital
    
    def _calculate_performance_metrics(self) -> Dict[str, float]:
        """Calculate performance metrics."""
        if not self.equity_curve:
            return {}
        
        # Convert to DataFrame for easier calculation
        equity_df = pd.DataFrame(self.equity_curve)
        equity_df['date'] = pd.to_datetime(equity_df['date'])
        equity_df = equity_df.set_index('date')
        
        # Calculate returns
        equity_df['returns'] = equity_df['value'].pct_change().fillna(0)
        self.daily_returns = equity_df['returns'].values
        
        # Performance metrics
        total_return = (equity_df['value'].iloc[-1] / equity_df['value'].iloc[0]) - 1
        annualized_return = (1 + total_return) ** (252 / len(equity_df)) - 1
        
        volatility = equity_df['returns'].std() * np.sqrt(252)
        
        if volatility > 0:
            sharpe_ratio = annualized_return / volatility
        else:
            sharpe_ratio = 0
        
        # Drawdown
        rolling_max = equity_df['value'].expanding().max()
        drawdown = (equity_df['value'] - rolling_max) / rolling_max
        max_drawdown = drawdown.min()
        
        # Win rate
        win_rate = self.winning_trades / self.total_trades if self.total_trades > 0 else 0
        
        # Calmar ratio
        calmar_ratio = annualized_return / abs(max_drawdown) if max_drawdown != 0 else 0
        
        metrics = {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'calmar_ratio': calmar_ratio,
            'win_rate': win_rate,
            'total_trades': self.total_trades,
            'winning_trades': self.winning_trades,
            'total_commission': self.total_commission,
            'total_slippage': self.total_slippage
        }
        
        return metrics
    
    def plot_results(
        self,
        results: Dict[str, Union[float, List[float], List[Trade]]],
        save_path: Optional[str] = None
    ) -> None:
        """Plot backtest results."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle("Backtest Results", fontsize=16)
        
        # Equity curve
        equity_curve = results['equity_curve']
        if equity_curve:
            equity_df = pd.DataFrame(equity_curve)
            equity_df['date'] = pd.to_datetime(equity_df['date'])
            
            axes[0, 0].plot(equity_df['date'], equity_df['value'])
            axes[0, 0].set_title("Equity Curve")
            axes[0, 0].set_ylabel("Portfolio Value")
            axes[0, 0].grid(True)
        
        # Drawdown
        if equity_curve:
            rolling_max = equity_df['value'].expanding().max()
            drawdown = (equity_df['value'] - rolling_max) / rolling_max
            
            axes[0, 1].fill_between(equity_df['date'], drawdown, 0, alpha=0.3, color='red')
            axes[0, 1].set_title("Drawdown")
            axes[0, 1].set_ylabel("Drawdown %")
            axes[0, 1].grid(True)
        
        # Daily returns distribution
        daily_returns = results['daily_returns']
        if daily_returns:
            axes[1, 0].hist(daily_returns, bins=50, alpha=0.7)
            axes[1, 0].set_title("Daily Returns Distribution")
            axes[1, 0].set_xlabel("Daily Return")
            axes[1, 0].set_ylabel("Frequency")
            axes[1, 0].grid(True)
        
        # Performance metrics
        metrics = results['performance_metrics']
        if metrics:
            metric_names = ['Total Return', 'Sharpe Ratio', 'Max Drawdown', 'Win Rate']
            metric_values = [
                metrics['total_return'],
                metrics['sharpe_ratio'],
                metrics['max_drawdown'],
                metrics['win_rate']
            ]
            
            axes[1, 1].bar(metric_names, metric_values)
            axes[1, 1].set_title("Performance Metrics")
            axes[1, 1].set_ylabel("Value")
            axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
