# Neural Networks and Deep Learning Coursework

Four Python notebooks from CS7357 at Kennesaw State University. I started by fitting a line by hand. Then I compared networks on handwritten digits and color images, and used a recurrent network to estimate the next closing price from past prices. Each notebook includes the code, saved outputs, and plots, so you can see the results without retraining anything.

## Notebooks

| Assignment | What I tried | What I found in the saved run |
| --- | --- | --- |
| [Salary regression](01_Regression%20Analysis%20using%20Linear%20Regression/s%E2%80%8Balary_prediction_linear_regression.ipynb) | Fit a line to years of experience and salary, first by hand and then with scikit-learn. | Both methods gave the same fit. R² was **0.957 on the 30 rows used to fit the model**, not on a separate test set. |
| [Handwritten digits](02_MNIST%20Classification%20using%20MLP/mnist_classification_mlp.ipynb) | Train three fully connected networks on a 999-image MNIST subset. | The simplest model scored **89.5%** on the 200-image comparison split. The deepest fit the training set perfectly but scored **83%** on that split. |
| [Color image classification](03_CIFAR-10%20Classification%20using%20CNN/cifar10_classification_cnn.ipynb) | Compare a convolutional network with three fully connected networks that read each image as a flat list of pixels. | The CNN reached **77.76%** on the CIFAR-10 test set, versus **48.38%** for the best of those three dense models. |
| [Apple closing prices](04_Stock%20Price%20Prediction%20using%20RNN/apple_stock_prediction_rnn.ipynb) | Use 60 past trading sessions to estimate the next closing price with a simple recurrent network. | This shows how to build a time-series pipeline. It doesn't establish whether the model beats using the previous day's close as the prediction. [Evaluation caveat](04_Stock%20Price%20Prediction%20using%20RNN/README.md#model-analysis). |

## Two plots worth a look

### Where the image classifier made mistakes

![Saved CIFAR-10 confusion matrix. Actual classes are rows and predicted classes are columns.](docs/images/cifar10-confusion-matrix.png)

The diagonal shows correct predictions. Look at the cat row: the CNN correctly labeled 550 cats and called 257 of them dogs. The overall accuracy hides that distinction.

### When the deeper network did worse

![Saved MNIST error curves for three networks. The deepest model reaches zero training error but ends with the highest error on the comparison split.](docs/images/mnist-error-curves.png)

The deepest network ended at zero training error but had the highest error on the comparison split. I tracked the error on that split after each epoch and used it to compare the designs. I didn't keep a separate final test set.

## View or run

- **Just browsing?** Open a notebook above in GitHub to read its saved results.
- **Rerunning in Colab?** Open the notebook in Google Colab and run it from the top. For salary regression and MNIST, upload the CSV from the assignment folder when prompted: [salary data](01_Regression%20Analysis%20using%20Linear%20Regression/Assignment1_SalaryData.csv) or [MNIST subset](02_MNIST%20Classification%20using%20MLP/Assignment2_MNIST.csv).
- **CIFAR-10 and Apple prices** fetch their data when run. CIFAR-10 downloads through Keras and may take longer to train. The stock notebook fetches prices with yfinance without a fixed end date, so a fresh run may use a different date range.

The notebooks retain the original coursework runs. See [LICENSE](LICENSE) for the repository's code license.
