"""Datasets and reusable examples for the MLPA course."""
from importlib.resources import files
import pandas as pd


def _read(name):
    with files(__package__).joinpath(name).open("rb") as stream:
        return pd.read_csv(stream)


def cafe():
    """Return the original ticket lines without calculated answers."""
    return _read("cafe.csv")[["order", "item", "qty", "price", "cost", "minutes"]]


def retail():
    """Return one row per simulated invoice, including returned purchases."""
    return _read("retail.csv")


def digits():
    """Return scaled pixel features and labels for the digit lab."""
    from sklearn.datasets import load_digits
    x, y = load_digits(return_X_y=True)
    return x / 16, y


def rfm(invoices=None, snapshot=365):
    """Summarise purchases retained before the snapshot day."""
    if invoices is None:
        invoices = retail()
    kept = invoices.loc[(invoices.day < snapshot) & ~invoices.returned]
    return kept.groupby("id").agg(
        days=("day", lambda x: snapshot - x.max()),
        orders=("invoice", "nunique"),
        spend=("inr", "sum"),
    )


def load(name):
    """Load one packaged CSV by catalogue name, for example load("bookings")."""
    if name not in ['bids', 'bikes', 'bookings', 'cafe', 'couriers', 'delivery', 'demand', 'digits', 'ledger', 'queues', 'retail', 'reviews', 'service', 'tracks']:
        raise ValueError("Choose a dataset from the MLPA data catalogue")
    return _read(name + ".csv")
