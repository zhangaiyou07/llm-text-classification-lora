# News Topic Classification: RNNs from Scratch vs Fine-Tuned Transformers (LoRA)

How much does a pretrained transformer add over a recurrent network trained from scratch, and how cheaply can we
get it? This project classifies **AG News** headlines into 4 topics (World, Sports, Business, Sci/Tech) with
LSTM, BiLSTM and GRU models built in PyTorch, then fine-tunes **DistilBERT** three ways: frozen encoder,
**LoRA**, and full fine-tuning.

**10 controlled experiments · 108K training / 12K validation / 7.6K test articles · PyTorch + Hugging Face**

## Results

| Model | Trainable parameters | Test accuracy |
|---|---|---|
| LSTM, last-state pooling (R1) | 5.3M | 91.39% |
| GRU (R5) | 5.1M | 91.49% |
| DistilBERT, frozen encoder (T1) | 0.59M | 89.62% |
| **DistilBERT + LoRA (T2)** | **0.74M (1.1% of 67M)** | **91.42%** |
| **DistilBERT, full fine-tuning (T3)** | 67M | **94.47%** |

- **Full fine-tuning is best:** about 3 points above every RNN.
- **LoRA matches the from-scratch RNNs** while training about 1.1% of DistilBERT's parameters, and beats the
  frozen encoder by ~1.8 points with only ~150K more trainable parameters.
- **Longer inputs don't help:** raising the max length from 128 to 256 tokens (T5) increased time per epoch
  from 449s to 714s (+59%) for a ~0.2-point gain.
- **Errors cluster in overlapping topics:** Sci/Tech vs Business and World vs Sports. RNNs over-react to
  keywords such as "Olympics" or "Intel"; the fine-tuned transformer tends to over-predict Business.

All ten experiments:

![Comparison of the ten experiments](figures/experiments_table.png)

Learning curves for the full fine-tuned DistilBERT: validation accuracy keeps rising while validation loss starts
to climb after epoch 1, a sign of mild overfitting.

![DistilBERT learning curves](figures/learning_curves_distilbert_full.png)

## What's in the notebook

`text_classification_rnn_vs_transformer.ipynb`

1. **Data:** AG News from Hugging Face, with a seeded 90/10 train/validation split.
2. **RNN pipeline built from scratch:** word-level tokenizer, vocabulary (34,293 words, frequency > 2),
   truncation to 128 tokens, padding and packed sequences.
3. **Models:** `LSTMTextClassifier` and `GRUTextClassifier` with configurable layers, direction and dropout;
   trained with Adam, gradient clipping and best-checkpoint saving.
4. **Transformer:** DistilBERT subword tokenizer and attention masks; switch `TUNE_STRATEGY` between
   `"frozen"`, `"lora"` (rank 8 on `q_lin` and `v_lin`) and `"full"`.
5. **Evaluation:** test accuracy plus misclassified examples for error analysis.

## How to run

Runs on a GPU (we used a Colab T4; one full fine-tuning epoch takes about 7.5 minutes there).

```bash
pip install -r requirements.txt
jupyter notebook text_classification_rnn_vs_transformer.ipynb
```

Or open the notebook in Google Colab and choose a GPU runtime.

## Team and my role

Assignment 4 for COMP 551 (Applied Machine Learning), McGill University, Winter 2026.
Team: Zijia Zhang, Ernest Li, Xiaoyi Xu. The whole team ran and compared the experiments.

**My part:** implementation of both tasks (RNN pipeline and transformer fine-tuning), and the Methods and
Discussion sections of the report.

Author: Zijia Zhang · [LinkedIn](https://www.linkedin.com/in/zijia-zhang04/) · [Portfolio](https://zhangaiyou07.github.io)
