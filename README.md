# KNN-NCA-Pruning

## Dataset 
Data is from the [Predicting Employee Attrition](https://www.kaggle.com/competitions/playground-series-s6e12) competition. File `train.csv` contains approximately 700k rows with a mix of categorical and numerical features, the last of which is `attrition` which is the value to predict. 

The value of `attrition` is 0 or 1. For this project, the task is to predict a value in `[0, 1]`, and the performance of the model will be scored using Area Under the ROC Curve (AUC). 

## Notebooks 

*  **KNN_NCA_Pruning.ipynb**: training loops for Neighborhood Component Analysis + K Nearest Neighbors at different levels of pruning
*  **MLP_Pruning.ipynb**: training loops for MLP at different levels of pruning
*  **MLP_skip_Pruning.ipynb**: training loops for MLP with skip connections at different levels of pruning
*  **Plotter.ipynb**: used to plot results over training for each level of pruning, and the final comparison between methods at each level of pruning. 

## Breakdown of Each Method 

**MLP**: 
The following input data embedding scheme was inspired by [^1]: 
For numerical inputs, PBLD Embedding is used to create embedding vectors of length 4. 
For categorical inputs with fewer than or equal to 8 categories, one-hot encoding is used. 
For categorical inputs with greater than 8 categories, an embedding layer with 8 dimensions is used. 

**MLP + Skip**: 

**NCA + KNN**: 




## Training Performance 



**NCA + KNN**: 


**MLP**: 

**MLP + Skip**: 

## Final Results 


## Citations
[^1] David Holzmüller, Léo Grinsztajn, & Ingo Steinwart. (2025). Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data.


