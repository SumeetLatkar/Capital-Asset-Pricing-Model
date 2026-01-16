import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from matplotlib.pyplot import figure
from scipy.stats import norm

class distribution_plot:

    def __init__(self, stock, start_date, end_date):
        self.stock = stock
        self.start_date = start_date
        self.end_date = end_date
        self.data = None

    def download_data(self):

        data = yf.download(tickers=self.stock, start=self.start_date, end=self.end_date)['Close']

        return(data)

    def intialize(self):

        stock_data = self.download_data()

        self.data = pd.DataFrame(stock_data)
        mapping = {self.data.columns[0]: "IBM_prices"}
        self.data.rename(columns=mapping, inplace=True)
        self.data.sort_values(by = ['Date'], inplace = True, ascending = False)
        self.data['IBM_returns'] = np.log(self.data['IBM_prices']/self.data['IBM_prices'].shift(1))
        self.data.dropna(inplace = True)

        print(self.data)

    def plot_distribution(self):

        figure(figsize = (15,8))
        plt.hist(self.data['IBM_returns'],bins = 700)

        stock_variance = self.data['IBM_returns'].var()
        print("Stock Variance: %.6f" %stock_variance)

        stock_mean = self.data['IBM_returns'].mean()
        print('Stock Mean: %.6f' % stock_mean)

        sigma = np.sqrt(stock_variance)
        print('sigma: %.4f' % sigma)

        x = np.linspace(stock_mean - 3 * sigma, stock_mean + 3 * sigma, 100)
        plt.plot(x, norm.pdf(x, stock_mean, sigma))
        plt.title('Distribution of IBM Returns', fontsize = 25)
        plt.xlabel('IBM Returns', fontsize = 20)
        plt.grid(True)
        plt.show()


if __name__ == '__main__':

    plot = distribution_plot('IBM', '2010-01-01', '2020-01-01')
    plot.intialize()
    plot.plot_distribution()
