# KNN-NCA-Pruning

$\sqrt{x + 1}$

## Dataset 
Data is from the [Predicting Employee Attrition](https://www.kaggle.com/competitions/playground-series-s6e12) competition. File `train.csv` contains approximately 700k rows with a mix of categorical and numerical features, the last of which is `attrition` which is the value to predict. 

The value of `attrition` is 0 or 1. For this project, the task is to predict a value in `[0, 1]`, and the performance of the model will be scored using Area Under the ROC Curve (AUC). 

## Notebooks 

*  **KNN_NCA_Pruning.ipynb**: training loops for Neighborhood Component Analysis + K Nearest Neighbors at different levels of pruning
*  **MLP_Pruning.ipynb**: training loops for MLP at different levels of pruning
*  **MLP_skip_Pruning.ipynb**: training loops for MLP with skip connections at different levels of pruning
*  **Plotter.ipynb**: used to plot results over training for each level of pruning, and the final comparison between methods at each level of pruning. 

## Breakdown of Each Method 

**NCA + KNN**: 


**MLP**: 

**MLP + Skip**: 


## Training Performance 



**NCA + KNN**: 


**MLP**: 

**MLP + Skip**: 

## Final Results 
