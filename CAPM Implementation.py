
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

risk_free_rate = 0.05
month_in_year = 12

class CAPM:

    def __init__(self, stocks, start_date, end_date):

        self.stocks = stocks
        self.start_date = start_date
        self.end_date = end_date
        self.data = None

    def download_data(self):

        data = yf.download(tickers=self.stocks, start=self.start_date, end=self.end_date)['Close']
        return(data)

    def initialize(self):

        stock_data = self.download_data()
        #we use monthly returns instead of daily returns
        stock_data = stock_data.resample('ME').last()
        # print(stock_data)
        self.data = pd.DataFrame(stock_data)

        mapping = {self.data.columns[0]: 'Stock_price', self.data.columns[-1]: 'Market_price'}
        self.data.rename(columns=mapping, inplace=True)

        self.data[['Stock_return','Market_return']] = np.log(self.data[['Stock_price','Market_price']]/ self.data[['Stock_price','Market_price']].shift(1))
        self.data.dropna(inplace=True)
        self.data.sort_values(by=['Date'], ascending = False, inplace=True)

        print(self.data)

    def calculate_beta(self):
        #Calculate the covariance matrix : the diagonal items are the variances
        #off diagonals are the covariances
        #the matrix is symmetric

        covariance_matrix = np.cov(self.data['Stock_return'], self.data['Market_return'])

        beta = covariance_matrix[0, 1] / covariance_matrix[1, 1]
        print("Beta of the Covariance formula: %.3f" %beta)

    def regression(self):
        # using linear regression to fit a line to the data
        # slope is the beta
        beta, alpha = np.polyfit(self.data['Market_return'], self.data['Stock_return'], 1)
        print('Beta from regression: %.3f' %beta)
        # Calculate the expected return acc to CAPM
        # we are after annual return( Multiply by 12)

        expected_return = risk_free_rate + beta * (self.data['Market_return'].mean() * month_in_year - risk_free_rate)
        print("Expected Return: %.3f" %expected_return)
        print('Alpha (Intercept): %.5f' % alpha)
        self.plot_regression(alpha, beta)

    def plot_regression(self, alpha, beta):
        fig, axis = plt.subplots(1, figsize=(12, 10))
        axis.scatter(self.data['Market_return'], self.data['Stock_return'], label = 'Data Points')
        axis.plot(self.data['Market_return'], beta * self.data['Market_return'] + alpha,
                  color = 'r', label = 'CAPM line' )
        plt.title('CAPM, finding the alpha and beta')
        plt.xlabel('Market Return $R_m$', fontsize = 18)
        plt.ylabel('Stock Return')
        plt.text(0.05, -0.2, r'$R_a = \beta *R_m + \alpha$', fontsize = 18)
        plt.legend()
        plt.grid(True)
        plt.show()

if __name__ == '__main__':

    capm = CAPM(['IBM', '^GSPC'], '2010-01-01', '2020-01-01')
    capm.initialize()
    capm.calculate_beta()
    capm.regression()

