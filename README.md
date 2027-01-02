# erben-gpt

A hands-on study of **LLM scaling laws**: how to choose the model size and training-token budget for a given amount of compute, and how loss improves as compute increases.

The project also explores GPT architecture by implementing and training language models from scratch.

Every line of the model and training code is hand-written by me as part of the learning process. The report and deployment tooling were created with AI assistance.

## Interactive reports

- [Scaling law study](https://erbenmo.github.io/erben-gpt/) explores how to split a fixed compute budget between model size and training tokens.
- [AdamW, Muon and SGD](https://erbenmo.github.io/erben-gpt/reports/optimizer-study.html) compares validation loss, training time and estimated model compute across 143 optimizer configurations.
