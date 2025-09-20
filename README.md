# Stock Price Movement Prediction Based on News Articles

This project applies **Natural Language Processing (NLP)** and
**Transformers** to predict stock market movements (up or down) based on
daily news headlines. It uses financial news data and fine-tunes a
**DistilBERT** model for binary classification.

------------------------------------------------------------------------

##  Project Overview

The stock market is heavily influenced by news sentiment. This
project: - Combines multiple daily news headlines into a single text
input. - Labels them with stock movement (up = 1, down = 0). -
Fine-tunes a Transformer model (`distilbert-base-uncased`) to classify
market movement. - Evaluates performance using accuracy, precision,
recall, and F1-score.

------------------------------------------------------------------------

##  Dataset

-   **Source**: `Combined_News_DJIA.csv` (Kaggle dataset).
-   **Columns**:
    -   `Top1` ... `Top25`: Daily news headlines.
    -   `Label`: 1 if the Dow Jones Industrial Average (DJIA) increased,
        0 otherwise.
-   **Preprocessing**:
    -   Missing values filled with empty strings.
    -   All 25 headlines concatenated into one `news` field.
    -   Final dataset: `Label` (target) and `news` (input text).

------------------------------------------------------------------------

##  Tech Stack

-   **Python** (Pandas, NumPy, Scikit-learn)
-   **Transformers (Hugging Face)**: Model training
-   **Datasets (Hugging Face)**: Data preparation
-   **PyTorch**: Backend for model training

------------------------------------------------------------------------

## Implementation Steps

1.  **Install dependencies**

    ``` python
    %pip install transformers datasets
    ```

2.  **Load & preprocess data**

    -   Read CSV.
    -   Concatenate top 25 headlines.
    -   Create `news` column.

3.  **Prepare datasets**

    -   Split into train (first 1899 rows) and test (remaining).
    -   Convert to Hugging Face `Dataset` format.
    -   Tokenize using `AutoTokenizer`.

4.  **Model setup**

    -   Model: `distilbert-base-uncased` (pretrained).
    -   Add classification head for binary classification.

5.  **Training**

    -   Batch size: 16
    -   Epochs: 10
    -   Learning rate: 2e-5
    -   Weight decay: 0.01
    -   Evaluation at each epoch.

6.  **Metrics**

    -   Accuracy
    -   Precision
    -   Recall
    -   F1-score

7.  **Saving model**

    ``` python
    model.save_pretrained("content/my_model")
    tokenizer.save_pretrained("content/my_model")
    ```

------------------------------------------------------------------------

## Evaluation

-   Metrics computed on the test dataset.
-   Performance tracked during training via Hugging Face's `Trainer`.
