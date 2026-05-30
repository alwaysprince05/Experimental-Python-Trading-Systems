import numpy as np
import pandas as pd

def get_synthetic_orderbook(levels=20, length=100):
    # Generate synthetic order book data
    np.random.seed(42)
    prices = np.linspace(100, 101, levels)
    book = np.abs(np.random.randn(levels, length))
    return book
