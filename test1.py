import akshare as ak
import pandas as pd
import math
from typing import Dict, List, Tuple
from dataclasses import dataclass
import warnings

warnings.filterwarnings('ignore')


# ====== 用户配置参数 ======
@dataclass
class PortfolioConfig:
    """投资组合配置类"""
    tickers_raw: List[str] = None
    weights_raw: Dict[str, float] = None
    date_start: str = '2024-07-03'
    date_end: str = '2025-07-03'  # 改为更合理的日期
    initial_amount: float = 200000
    weight_tolerance: float = 0.02  # 权重偏离容忍度2%

    def __post_init__(self):
        if self.tickers_raw is None:
            self.tickers_raw = ['LLY', 'COST', 'CDNS', 'AVGO', 'MSFT', 'TDG',
                                'NVDA', 'AAPL', 'PGR', 'AMZN', 'RSG', 'TSLA',
                                'AJG', 'ORLY']
        if self.weights_raw is None:
            self.weights_raw = {
                'LLY': 0.12, 'COST': 0.10, 'CDNS': 0.09, 'AVGO': 0.06,
                'MSFT': 0.07, 'TDG': 0.09, 'NVDA': 0.07, 'AAPL': 0.06,
                'PGR': 0.07, 'AMZN': 0.05, 'RSG': 0.05, 'TSLA': 0.05,
                'AJG': 0.07, 'ORLY': 0.05
            }


# ====== 数据获取模块 ======
class DataFetcher:
    """数据获取类"""

    @staticmethod
    def fetch_stock_data(symbol: str) -> pd.DataFrame:
        """获取单只股票数据"""
        try:
            df = ak.stock_us_daily(symbol=symbol, adjust="qfq")
            if 'date' not in df.columns or 'close' not in df.columns:
                print(f"{symbol} 数据格式异常，跳过")
                return None
            tmp = df[['date', 'close']].rename(columns={'close': symbol})
            tmp['date'] = pd.to_datetime(tmp['date'])
            tmp = tmp.set_index('date')
            return tmp
        except Exception as e:
            print(f"获取 {symbol} 数据失败: {e}")
            return None

    @staticmethod
    def fetch_all_stocks(tickers: List[str], date_start: str, date_end: str) -> pd.DataFrame:
        """批量获取股票数据并处理"""
        df_list = []
        for sym in tickers:
            df = DataFetcher.fetch_stock_data(sym)
            if df is not None:
                df_list.append(df)

        if not df_list:
            raise ValueError("未获取到任何数据")

        # 合并并截取日期范围
        prices = pd.concat(df_list, axis=1).sort_index()
        prices = prices.loc[date_start:date_end].ffill().dropna(axis=1, how='all')

        return prices

    @staticmethod
    def fetch_spy_data(date_start: str, date_end: str) -> pd.DataFrame:
        """获取SPY基准数据"""
        try:
            df = DataFetcher.fetch_stock_data('SPY')
            if df is not None:
                df = df.loc[date_start:date_end]
                return df
            return None
        except Exception as e:
            print(f"获取SPY基准数据失败: {e}")
            return None


# ====== 资产配置优化模块 ======
class PortfolioAllocator:
    """投资组合配置类"""

    def __init__(self, initial_amount: float, weight_tolerance: float = 0.02):
        self.initial_amount = initial_amount
        self.weight_tolerance = weight_tolerance

    def calculate_initial_shares(self, prices: pd.Series, weights: Dict[str, float]) -> Dict[str, int]:
        """计算初始股票数量（向下取整）"""
        shares = {}
        for ticker in prices.index:
            if ticker in weights:
                allocation = self.initial_amount * weights[ticker]
                shares[ticker] = math.floor(allocation / prices[ticker])
        return shares

    def optimize_residual_cash(self, shares: Dict[str, int], prices: pd.Series,
                               weights: Dict[str, float], leftover_cash: float) -> Tuple[Dict[str, int], float]:
        """
        优化剩余资金分配 - 使用改进的分配算法
        目标：最小化权重偏离，同时考虑容忍度
        """
        tickers = list(shares.keys())
        n = len(tickers)

        # 计算当前权重和目标权重偏离
        def calculate_deviations():
            deviations = {}
            total_value = sum(shares[t] * prices[t] for t in tickers) + leftover_cash
            for t in tickers:
                current_weight = (shares[t] * prices[t]) / total_value
                target_weight = weights[t]
                deviations[t] = current_weight - target_weight
            return deviations

        # 优化循环：优先购买偏离最大且在容忍度外的股票
        max_iterations = 1000  # 防止无限循环
        iteration = 0

        while leftover_cash > min(prices[tickers].values) and iteration < max_iterations:
            iteration += 1
            deviations = calculate_deviations()

            # 找出可购买的股票
            affordable = [t for t in tickers if prices[t] <= leftover_cash]
            if not affordable:
                break

            # 计算每只股票的优先级分数
            scores = {}
            for t in affordable:
                current_dev = deviations[t]
                # 如果买入一股后的偏离
                new_value = shares[t] * prices[t] + prices[t]
                total_value = sum(shares[tt] * prices[tt] for tt in tickers) + leftover_cash
                new_weight = new_value / total_value
                new_dev = new_weight - weights[t]

                # 评分策略：
                # 1. 如果当前偏离在容忍度外，优先级最高
                # 2. 偏离改善越大，分数越高
                # 3. 考虑偏离的绝对值减少
                if abs(current_dev) > self.weight_tolerance:
                    priority_bonus = 1000
                else:
                    priority_bonus = 0

                improvement = abs(current_dev) - abs(new_dev)
                scores[t] = priority_bonus + improvement * 100

            # 选择得分最高的股票
            if scores:
                best_ticker = max(scores, key=scores.get)
                shares[best_ticker] += 1
                leftover_cash -= prices[best_ticker]
            else:
                break

        return shares, leftover_cash

    def allocate(self, prices: pd.Series, weights: Dict[str, float]) -> Tuple[Dict[str, int], float]:
        """完整的资产配置流程"""
        # 初始分配
        shares = self.calculate_initial_shares(prices, weights)

        # 计算剩余现金
        used_cash = sum(shares[t] * prices[t] for t in shares)
        leftover_cash = self.initial_amount - used_cash

        # 优化剩余资金
        shares, leftover_cash = self.optimize_residual_cash(shares, prices, weights, leftover_cash)

        return shares, leftover_cash


# ====== 绩效分析模块 ======
class PerformanceAnalyzer:
    """绩效分析类"""

    @staticmethod
    def calculate_cagr(initial_value: float, final_value: float, years: float) -> float:
        """
        计算复合年增长率(CAGR)
        CAGR = (期末价值/期初价值)^(1/年数) - 1
        """
        if years <= 0 or initial_value <= 0:
            return 0.0
        return (final_value / initial_value) ** (1 / years) - 1

    @staticmethod
    def calculate_portfolio_metrics(shares: Dict[str, int], start_prices: pd.Series,
                                    end_prices: pd.Series, leftover_cash: float,
                                    initial_amount: float, weights: Dict[str, float],
                                    start_date: pd.Timestamp, end_date: pd.Timestamp,
                                    spy_data: pd.DataFrame = None) -> Dict:
        """计算投资组合的各项指标"""
        metrics = {}

        # 计算期末市值
        end_values = {t: shares[t] * end_prices[t] for t in shares}
        total_end = sum(end_values.values()) + leftover_cash

        # 总收益率
        metrics['total_return'] = (total_end - initial_amount) / initial_amount

        # 计算投资天数和年数
        days = (end_date - start_date).days
        years = days / 365.25  # 考虑闰年
        metrics['investment_days'] = days
        metrics['investment_years'] = years

        # 计算CAGR
        metrics['cagr'] = PerformanceAnalyzer.calculate_cagr(
            initial_amount, total_end, years
        )

        # 计算SPY基准表现
        if spy_data is not None and len(spy_data) > 1:
            spy_start = spy_data.iloc[0]['SPY']
            spy_end = spy_data.iloc[-1]['SPY']
            spy_return = (spy_end - spy_start) / spy_start
            spy_cagr = PerformanceAnalyzer.calculate_cagr(spy_start, spy_end, years)

            metrics['spy_return'] = spy_return
            metrics['spy_cagr'] = spy_cagr
            metrics['excess_return'] = metrics['total_return'] - spy_return
            metrics['excess_cagr'] = metrics['cagr'] - spy_cagr
        else:
            metrics['spy_return'] = None
            metrics['spy_cagr'] = None
            metrics['excess_return'] = None
            metrics['excess_cagr'] = None

        # 实际权重 vs 目标权重
        actual_weights = {}
        weight_deviations = {}
        for t in shares:
            actual_weights[t] = (shares[t] * start_prices[t]) / initial_amount
            weight_deviations[t] = actual_weights[t] - weights[t]

        # 个股收益和贡献度
        stock_returns = {}
        stock_contributions = {}
        stock_cagr = {}  # 新增个股CAGR
        for t in shares:
            if shares[t] > 0:
                stock_returns[t] = (end_prices[t] - start_prices[t]) / start_prices[t]
                stock_contributions[t] = actual_weights[t] * stock_returns[t]
                # 计算个股CAGR
                stock_cagr[t] = PerformanceAnalyzer.calculate_cagr(
                    start_prices[t], end_prices[t], years
                )

        metrics['end_values'] = end_values
        metrics['total_end'] = total_end
        metrics['actual_weights'] = actual_weights
        metrics['weight_deviations'] = weight_deviations
        metrics['stock_returns'] = stock_returns
        metrics['stock_contributions'] = stock_contributions
        metrics['stock_cagr'] = stock_cagr  # 添加到返回值

        return metrics


# ====== 报告生成模块 ======
class ReportGenerator:
    """报告生成类"""

    @staticmethod
    def print_separator(char='=', length=80):
        """打印分隔线"""
        print(char * length)

    @staticmethod
    def print_header(title: str, char='=', length=80):
        """打印标题"""
        print(f"\n{char * length}")
        print(f"{title:^{length}}")
        print(char * length)

    @staticmethod
    def print_allocation_report(shares: Dict[str, int], prices: pd.Series,
                                weights: Dict[str, float], leftover_cash: float,
                                initial_amount: float):
        """打印配置报告"""
        ReportGenerator.print_header("资产配置报告")

        total_value = sum(shares[t] * prices[t] for t in shares)

        # 资金概况
        print(f"\n{'【资金概况】':<20}")
        print(f"{'─' * 50}")
        print(f"{'初始资金:':<15} ${initial_amount:>15,.2f}")
        print(f"{'已使用资金:':<15} ${total_value:>15,.2f}")
        print(f"{'剩余现金:':<15} ${leftover_cash:>15,.2f}")
        print(f"{'资金使用率:':<15} {(total_value / initial_amount) * 100:>14.2f}%")

        # 股票配置明细
        print(f"\n{'【股票配置明细】':<20}")
        print(f"{'─' * 80}")
        print(f"{'股票':<8} {'股数':>8} {'成本':>14} {'目标权重':>12} {'实际权重':>12} {'偏离':>10}")
        print(f"{'─' * 80}")

        # 按实际权重降序排列
        sorted_tickers = sorted(shares.keys(),
                                key=lambda t: shares[t] * prices[t] / initial_amount,
                                reverse=True)

        for t in sorted_tickers:
            cost = shares[t] * prices[t]
            actual_weight = cost / initial_amount
            target_weight = weights[t]
            deviation = actual_weight - target_weight

            # 标记偏离较大的项目
            flag = " *" if abs(deviation) > 0.02 else "  "

            print(f"{t:<8} {shares[t]:>8} ${cost:>13,.2f} {target_weight:>11.2%} "
                  f"{actual_weight:>11.2%} {deviation:>+9.2%}{flag}")

        print(f"{'─' * 80}")
        print(f"{'合计':<8} {' ':>8} ${total_value:>13,.2f} "
              f"{sum(weights.values()):>11.2%} "
              f"{(total_value / initial_amount):>11.2%}")

        if any(abs((shares[t] * prices[t] / initial_amount) - weights[t]) > 0.02 for t in shares):
            print(f"\n* 标记表示权重偏离超过2%")

    @staticmethod
    def print_performance_report(metrics: Dict, actual_dates: Tuple):
        """打印绩效报告"""
        ReportGenerator.print_header("绩效分析报告")

        # 基本信息
        print(f"\n{'【回测信息】':<20}")
        print(f"{'─' * 50}")
        print(f"{'回测期间:':<15} {actual_dates[0]} 至 {actual_dates[1]}")
        print(f"{'投资天数:':<15} {metrics['investment_days']:>10} 天")
        print(f"{'投资年数:':<15} {metrics['investment_years']:>13.2f} 年")

        # 收益概况
        print(f"\n{'【收益概况】':<20}")
        print(f"{'─' * 80}")
        print(f"{'指标':<20} {'投资组合':>15} {'SPY基准':>15} {'超额':>15}")
        print(f"{'─' * 80}")

        # 组合表现
        print(f"{'期末总资产':<20} ${metrics['total_end']:>14,.2f} {'-':>15} {'-':>15}")
        print(f"{'总收益率':<20} {metrics['total_return']:>14.2%}", end='')
        if metrics['spy_return'] is not None:
            print(f" {metrics['spy_return']:>14.2%} {metrics['excess_return']:>+14.2%}")
        else:
            print(f" {'N/A':>15} {'N/A':>15}")

        print(f"{'年化收益率(CAGR)':<20} {metrics['cagr']:>14.2%}", end='')
        if metrics['spy_cagr'] is not None:
            print(f" {metrics['spy_cagr']:>14.2%} {metrics['excess_cagr']:>+14.2%}")
        else:
            print(f" {'N/A':>15} {'N/A':>15}")

        print(f"{'─' * 80}")

        # 简单年化对比
        if metrics['investment_years'] > 0:
            simple_annualized = metrics['total_return'] / metrics['investment_years']
            print(f"{'简单年化收益率':<20} {simple_annualized:>14.2%} {'-':>15} {'-':>15}")

        # 超额收益评价
        if metrics['excess_return'] is not None:
            print(f"\n{'【超额收益评价】':<20}")
            print(f"{'─' * 50}")
            if metrics['excess_return'] > 0:
                print(f"✓ 投资组合跑赢SPY基准 {metrics['excess_return']:.2%}")
                print(f"✓ 年化超额收益 {metrics['excess_cagr']:.2%}")
            else:
                print(f"✗ 投资组合跑输SPY基准 {metrics['excess_return']:.2%}")
                print(f"✗ 年化超额收益 {metrics['excess_cagr']:.2%}")

        # 个股表现
        print(f"\n{'【个股表现明细】':<20}")
        print(f"{'─' * 80}")
        print(f"{'股票':<8} {'期末市值':>14} {'收益率':>12} {'CAGR':>12} {'贡献度':>12}")
        print(f"{'─' * 80}")

        sorted_tickers = sorted(metrics['stock_returns'].keys(),
                                key=lambda x: metrics['stock_contributions'][x],
                                reverse=True)

        # 正收益和负收益分组
        positive_stocks = [t for t in sorted_tickers if metrics['stock_returns'][t] > 0]
        negative_stocks = [t for t in sorted_tickers if metrics['stock_returns'][t] <= 0]

        for t in positive_stocks:
            print(f"{t:<8} ${metrics['end_values'][t]:>13,.2f} "
                  f"{metrics['stock_returns'][t]:>11.2%} "
                  f"{metrics['stock_cagr'][t]:>11.2%} "
                  f"{metrics['stock_contributions'][t]:>+11.2%}")

        if negative_stocks:
            print(f"{'─' * 80}")
            for t in negative_stocks:
                print(f"{t:<8} ${metrics['end_values'][t]:>13,.2f} "
                      f"{metrics['stock_returns'][t]:>11.2%} "
                      f"{metrics['stock_cagr'][t]:>11.2%} "
                      f"{metrics['stock_contributions'][t]:>+11.2%}")

        print(f"{'─' * 80}")

        # 最佳和最差表现
        if sorted_tickers:
            best = sorted_tickers[0]
            worst = sorted_tickers[-1]
            print(f"\n{'【极值统计】':<20}")
            print(f"{'─' * 50}")
            print(f"{'最佳贡献:':<15} {best:<8} (收益率: {metrics['stock_returns'][best]:>8.2%}, "
                  f"贡献: {metrics['stock_contributions'][best]:>+7.2%})")
            print(f"{'最差贡献:':<15} {worst:<8} (收益率: {metrics['stock_returns'][worst]:>8.2%}, "
                  f"贡献: {metrics['stock_contributions'][worst]:>+7.2%})")

        ReportGenerator.print_separator('─')


# ====== 主程序 ======
def main():
    """主函数 - 协调各模块完成回测"""

    # 初始化配置
    config = PortfolioConfig()

    # 数据预处理
    tickers = [t.replace('/', '-') for t in config.tickers_raw]

    print("正在获取股票数据...")

    # 获取数据
    fetcher = DataFetcher()
    try:
        prices = fetcher.fetch_all_stocks(tickers, config.date_start, config.date_end)
    except ValueError as e:
        print(f"错误: {e}")
        return

    # 获取SPY基准数据
    print("正在获取SPY基准数据...")
    spy_data = fetcher.fetch_spy_data(config.date_start, config.date_end)
    if spy_data is None:
        print("警告: 无法获取SPY数据，将不显示基准对比")

    # 处理有效股票
    valid_tickers = list(prices.columns)
    removed = [t for t in tickers if t not in valid_tickers]
    if removed:
        print(f"以下股票无数据被剔除: {', '.join(removed)}")

    # 重新映射权重
    weights = {t: config.weights_raw[orig]
               for t, orig in zip(tickers, config.tickers_raw)
               if t in valid_tickers}

    # 获取起止价格
    start_prices = prices.iloc[0]
    end_prices = prices.iloc[-1]
    actual_dates = (prices.index[0].date(), prices.index[-1].date())

    # 资产配置
    allocator = PortfolioAllocator(config.initial_amount, config.weight_tolerance)
    shares, leftover_cash = allocator.allocate(start_prices, weights)

    # 绩效分析
    analyzer = PerformanceAnalyzer()
    metrics = analyzer.calculate_portfolio_metrics(
        shares, start_prices, end_prices, leftover_cash,
        config.initial_amount, weights,
        prices.index[0], prices.index[-1],
        spy_data  # 传递SPY数据
    )

    # 生成报告
    reporter = ReportGenerator()
    reporter.print_allocation_report(shares, start_prices, weights,
                                     leftover_cash, config.initial_amount)
    reporter.print_performance_report(metrics, actual_dates)


if __name__ == "__main__":
    main()