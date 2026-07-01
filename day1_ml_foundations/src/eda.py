"""
eda.py
------
Exploratory Data Analysis helpers for Day 1 (ML Foundations).
Generates distribution plots, category counts, and correlation heatmap
used in the Day 1 deliverable: "Complete ML Pipeline Notebook + Model
Evaluation Report".
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def plot_price_distribution(products: pd.DataFrame, save_fn, name="01_price_distribution.png"):
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(products["price"], bins=30, kde=True, ax=ax, color="#4C72B0")
    ax.set_title("Product Price Distribution")
    ax.set_xlabel("Price")
    save_fn(fig, name)
    plt.close(fig)


def plot_category_countplot(transactions: pd.DataFrame, save_fn, name="02_category_countplot.png"):
    fig, ax = plt.subplots(figsize=(7, 4))
    order = transactions["category"].value_counts().index
    sns.countplot(data=transactions, x="category", order=order, ax=ax, color="#55A868")
    ax.set_title("Transaction Volume by Category")
    ax.tick_params(axis="x", rotation=30)
    save_fn(fig, name)
    plt.close(fig)


def plot_age_distribution(customers: pd.DataFrame, save_fn, name="03_age_distribution.png"):
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(customers["age"], bins=25, kde=True, ax=ax, color="#C44E52")
    ax.set_title("Customer Age Distribution")
    save_fn(fig, name)
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, cols, save_fn, name="04_correlation_heatmap.png"):
    fig, ax = plt.subplots(figsize=(6, 5))
    corr = df[cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    save_fn(fig, name)
    plt.close(fig)
